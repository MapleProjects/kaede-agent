//! Markdown -> Telegram HTML.
//!
//! Por que HTML y no MarkdownV2: MarkdownV2 exige escapar con barra invertida
//! cada caracter literal de `_ * [ ] ( ) ~ ` > # + - = | { } . !` y que cada
//! delimitador quede correctamente emparejado. Un solo `*` sin cerrar en una
//! respuesta de 4 KB hace que la Bot API rechace el mensaje entero con 400
//! "can't parse entities", asi que el conversor necesita un motor completo de
//! emparejamiento CommonMark (eso es exactamente `telegram_markdown.py` de
//! Hermes: ~800 lineas de `_StarPairing`, `_SpanEdges`, regla de tres...).
//!
//! HTML tiene un solo modo de fallo en vez de dos: escapar `& < >` y cerrar
//! cada etiqueta. El resultado visual es el mismo y la superficie es una
//! fraccion. El adaptador ademas reintenta con `parse_mode=None` cuando la Bot
//! API rechaza las entidades, asi que un fallo del conversor degrada a texto
//! plano en lugar de perder la respuesta.
//!
//! Lecciones de Hermes que si se conservan:
//! - Las regiones de codigo se protegen antes que nada (un `**` dentro de un
//!   fence no es negrita).
//! - Las tablas se convierten a vinetas: Telegram no tiene tablas.
//! - Los frames de streaming cierran el fence abierto (`ensure_closed_code_fences`)
//!   para que un bloque a medias no rompa el mensaje.
//! - El cursor de streaming se quita ANTES de cerrar el fence, o queda dentro
//!   del bloque de codigo.

use std::fmt::Write as _;

/// Tope de la Bot API son 4096 unidades UTF-16; 4000 deja margen para las
/// etiquetas que puede anadir un corte de chunk.
pub const CHUNK_CHARS: usize = 4000;

/// Profundidad maxima de anidamiento inline. Evita desbordar la pila con una
/// entrada patologica tipo `**a **b **c ...`.
const MAX_INLINE_DEPTH: usize = 8;

// ── API publica ───────────────────────────────────────────────────────────

/// Convierte Markdown estandar al subconjunto HTML que acepta Telegram.
pub fn to_telegram_html(md: &str) -> String {
    let normalized = md.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();

    let mut out = String::with_capacity(normalized.len() + normalized.len() / 8);
    let mut i = 0usize;
    let mut fence: Option<Fence> = None;
    let mut fence_body = String::new();
    let mut quote: Vec<String> = Vec::new();

    while i < lines.len() {
        let line = lines[i];

        // Dentro de un bloque de codigo: se acumula crudo hasta el cierre.
        if let Some(f) = &fence {
            if is_fence_close(line, f.ch, f.n) {
                flush_fence(&mut out, &fence_body, &f.lang);
                fence_body.clear();
                fence = None;
            } else {
                fence_body.push_str(line);
                fence_body.push('\n');
            }
            i += 1;
            continue;
        }

        // Apertura de bloque de codigo.
        if let Some(f) = fence_open(line) {
            flush_quote(&mut out, &mut quote);
            fence = Some(f);
            fence_body.clear();
            i += 1;
            continue;
        }

        // Tabla: se convierte a vinetas.
        if line.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1]) {
            flush_quote(&mut out, &mut quote);
            i = render_table(&mut out, &lines, i);
            continue;
        }

        // Cita: las lineas consecutivas forman un solo bloque.
        if let Some(rest) = strip_quote(line) {
            quote.push(render_inline(rest, 0));
            i += 1;
            continue;
        }
        flush_quote(&mut out, &mut quote);

        // Regla horizontal.
        if is_hr(line) {
            out.push_str("──────────\n");
            i += 1;
            continue;
        }

        // Encabezado.
        if let Some((_level, rest)) = split_heading(line) {
            let _ = writeln!(out, "<b>{}</b>", render_inline(rest, 0));
            i += 1;
            continue;
        }

        // Vacio.
        if line.trim().is_empty() {
            out.push('\n');
            i += 1;
            continue;
        }

        // Vineta o elemento de lista numerada.
        if let Some((indent, marker, rest)) = split_list_item(line) {
            let pad = " ".repeat(indent);
            let _ = writeln!(out, "{pad}{marker} {}", render_inline(rest, 0));
            i += 1;
            continue;
        }

        // Parrafo.
        let _ = writeln!(out, "{}", render_inline(line, 0));
        i += 1;
    }

    // Un fence sin cerrar (frame de streaming) se cierra al final.
    if let Some(f) = &fence {
        flush_fence(&mut out, &fence_body, &f.lang);
    }
    flush_quote(&mut out, &mut quote);

    collapse_blank_lines(&out)
}

/// Cierra el fence que un frame de streaming deja abierto.
///
/// Sin esto, cada frame intermedio con un bloque de codigo a medias llega a
/// Telegram con un `<pre>` sin cerrar y la Bot API rechaza el mensaje.
pub fn ensure_closed_code_fences(md: &str) -> String {
    let mut fence: Option<Fence> = None;
    for line in md.lines() {
        match &fence {
            Some(f) if is_fence_close(line, f.ch, f.n) => fence = None,
            Some(_) => {}
            None => {
                if let Some(f) = fence_open(line) {
                    fence = Some(f);
                }
            }
        }
    }
    match fence {
        Some(f) => {
            let mut out = md.to_string();
            if !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&f.ch.to_string().repeat(f.n));
            out
        }
        None => md.to_string(),
    }
}

/// Parte Markdown en trozos que nunca rompen un bloque de codigo.
///
/// Se corta por lineas y, si el corte cae dentro de un fence, se cierra antes
/// del corte y se reabre en el siguiente trozo con el mismo lenguaje.
pub fn split_markdown_chunks(md: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(256);
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut fence: Option<Fence> = None;

    for line in md.lines() {
        let closing = fence
            .as_ref()
            .map(|f| is_fence_close(line, f.ch, f.n))
            .unwrap_or(false);
        let opening = fence.is_none() && fence_open(line).is_some();

        let projected = cur.chars().count() + line.chars().count() + 1;
        if !cur.is_empty() && projected > max_chars {
            match &fence {
                Some(f) => {
                    let _ = writeln!(cur, "{}", f.ch.to_string().repeat(f.n));
                    chunks.push(std::mem::take(&mut cur));
                    let _ = writeln!(cur, "{}{}", f.ch.to_string().repeat(f.n), f.lang);
                }
                None => chunks.push(std::mem::take(&mut cur)),
            }
        }

        cur.push_str(line);
        cur.push('\n');

        if closing {
            fence = None;
        } else if opening {
            fence = fence_open(line);
        }
    }

    if !cur.trim().is_empty() {
        chunks.push(cur);
    }
    if chunks.is_empty() {
        chunks.push(String::new());
    }
    chunks
}

// ── Bloques ────────────────────────────────────��──────────────────────────

struct Fence {
    ch: char,
    n: usize,
    lang: String,
}

fn fence_open(line: &str) -> Option<Fence> {
    let t = line.trim_start();
    let ch = t.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let n = t.chars().take_while(|&c| c == ch).count();
    if n < 3 {
        return None;
    }
    let info = t[n..].trim();
    // El info string de un fence de backticks no puede contener backticks.
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some(Fence {
        ch,
        n,
        lang: info.split_whitespace().next().unwrap_or("").to_string(),
    })
}

fn is_fence_close(line: &str, ch: char, n: usize) -> bool {
    let t = line.trim();
    let m = t.chars().take_while(|&c| c == ch).count();
    m >= n && t.chars().skip(m).all(|c| c.is_whitespace())
}

fn flush_fence(out: &mut String, body: &str, lang: &str) {
    let body = body.strip_suffix('\n').unwrap_or(body);
    if body.is_empty() {
        return;
    }
    if lang.is_empty() {
        out.push_str("<pre>");
        push_escaped_str(out, body);
        out.push_str("</pre>\n");
    } else {
        out.push_str("<pre><code class=\"language-");
        push_escaped_str(out, lang);
        out.push_str("\">");
        push_escaped_str(out, body);
        out.push_str("</code></pre>\n");
    }
}

fn flush_quote(out: &mut String, quote: &mut Vec<String>) {
    if quote.is_empty() {
        return;
    }
    out.push_str("<blockquote>");
    out.push_str(&quote.join("\n"));
    out.push_str("</blockquote>\n");
    quote.clear();
}

fn strip_quote(line: &str) -> Option<&str> {
    let t = line.trim_start();
    let rest = t.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

fn is_hr(line: &str) -> bool {
    let t: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    if t.chars().count() < 3 {
        return false;
    }
    let first = t.chars().next().unwrap();
    matches!(first, '-' | '*' | '_') && t.chars().all(|c| c == first)
}

fn split_heading(line: &str) -> Option<(usize, &str)> {
    let t = line.trim_start();
    let level = t.chars().take_while(|&c| c == '#').count();
    if level == 0 || level > 6 {
        return None;
    }
    let rest = &t[level..];
    if !rest.is_empty() && !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    Some((level, rest.trim()))
}

fn split_list_item(line: &str) -> Option<(usize, String, &str)> {
    let indent = line.chars().take_while(|c| *c == ' ').count();
    let t = &line[indent..];
    let first = t.chars().next()?;

    // Vineta: -, *, +
    if matches!(first, '-' | '*' | '+') {
        let rest = &t[1..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            return Some((indent, "•".to_string(), rest.trim_start()));
        }
        return None;
    }

    // Lista numerada: 1. o 1)
    let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() || digits.len() > 9 {
        return None;
    }
    let after = &t[digits.len()..];
    let marker_ch = after.chars().next()?;
    if marker_ch != '.' && marker_ch != ')' {
        return None;
    }
    let rest = &after[1..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    Some((indent, format!("{digits}{marker_ch}"), rest.trim_start()))
}

fn is_table_separator(line: &str) -> bool {
    let t = line.trim();
    if !t.contains('-') {
        return false;
    }
    t.chars()
        .all(|c| matches!(c, '-' | ':' | '|' | ' ' | '\t'))
}

/// Convierte una tabla Markdown en vinetas `cabecera: valor`.
///
/// Telegram no tiene tablas: una tabla pegada como texto plano con pipes es
/// ilegible en movil. Devuelve el indice de la primera linea no consumida.
fn render_table(out: &mut String, lines: &[&str], start: usize) -> usize {
    let header = split_row(lines[start]);
    let mut i = start + 2; // salta cabecera y separador
    let mut rows: Vec<Vec<String>> = Vec::new();
    while i < lines.len() && lines[i].contains('|') && !lines[i].trim().is_empty() {
        rows.push(split_row(lines[i]));
        i += 1;
    }

    for row in &rows {
        let mut parts: Vec<String> = Vec::new();
        for (idx, cell) in row.iter().enumerate() {
            let cell = cell.trim();
            if cell.is_empty() {
                continue;
            }
            match header.get(idx).map(|h| h.trim()).filter(|h| !h.is_empty()) {
                Some(h) => parts.push(format!(
                    "<b>{}</b>: {}",
                    render_inline(h, 0),
                    render_inline(cell, 0)
                )),
                None => parts.push(render_inline(cell, 0)),
            }
        }
        if !parts.is_empty() {
            let _ = writeln!(out, "• {}", parts.join(" · "));
        }
    }
    if !rows.is_empty() {
        out.push('\n');
    }
    i
}

fn split_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.to_string()).collect()
}

fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blanks = 0usize;
    for line in text.split('\n') {
        if line.trim().is_empty() {
            blanks += 1;
            if blanks > 1 {
                continue;
            }
        } else {
            blanks = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

// ── Inline ────────────────────────────────────────────────────────────────

/// Renderiza el Markdown inline de una linea a HTML de Telegram.
///
/// Soporta `**b**`, `__b__`, `*i*`, `_i_`, `~~s~~`, `` `code` ``, `[txt](url)`
/// y autolinks `<url>`. Todo lo demas se emite escapado.
fn render_inline(text: &str, depth: usize) -> String {
    if depth > MAX_INLINE_DEPTH {
        return escape_html(text);
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];

        // Escape: el siguiente caracter es literal.
        if c == '\\' && i + 1 < chars.len() {
            push_escaped_char(&mut out, chars[i + 1]);
            i += 2;
            continue;
        }

        // Codigo inline: se emite crudo, sin interpretar nada dentro.
        if c == '`' {
            let n = run_len(&chars, i, '`');
            if let Some(close) = find_run(&chars, i + n, '`', n) {
                let body: String = chars[i + n..close].iter().collect();
                out.push_str("<code>");
                push_escaped_str(&mut out, &body);
                out.push_str("</code>");
                i = close + n;
                continue;
            }
            // Sin cierre: backticks literales.
            for _ in 0..n {
                out.push('`');
            }
            i += n;
            continue;
        }

        // Enlace [texto](url)
        if c == '[' {
            if let Some((label, url, next)) = parse_link(&chars, i) {
                let inner = render_inline(&label, depth + 1);
                out.push_str("<a href=\"");
                push_escaped_attr(&mut out, &url);
                out.push_str("\">");
                out.push_str(&inner);
                out.push_str("</a>");
                i = next;
                continue;
            }
            out.push('[');
            i += 1;
            continue;
        }

        // Autolink <https://...>
        if c == '<' {
            if let Some((url, next)) = parse_autolink(&chars, i) {
                out.push_str("<a href=\"");
                push_escaped_attr(&mut out, &url);
                out.push_str("\">");
                push_escaped_str(&mut out, &url);
                out.push_str("</a>");
                i = next;
                continue;
            }
            out.push_str("&lt;");
            i += 1;
            continue;
        }

        // Negrita ** o __
        if c == '*' || c == '_' {
            let n = run_len(&chars, i, c);
            if n >= 2 {
                let mark = if c == '*' { '*' } else { '_' };
                if let Some(close) = find_run(&chars, i + n, mark, 2) {
                    let body: String = chars[i + n..close].iter().collect();
                    if !body.trim().is_empty() {
                        out.push_str("<b>");
                        out.push_str(&render_inline(&body, depth + 1));
                        out.push_str("</b>");
                        i = close + 2;
                        continue;
                    }
                }
            }
            // Cursiva * o _
            if let Some(close) = find_run(&chars, i + 1, c, 1) {
                let body: String = chars[i + 1..close].iter().collect();
                if !body.trim().is_empty() && !body.starts_with(' ') {
                    out.push_str("<i>");
                    out.push_str(&render_inline(&body, depth + 1));
                    out.push_str("</i>");
                    i = close + 1;
                    continue;
                }
            }
            push_escaped_char(&mut out, c);
            i += 1;
            continue;
        }

        // Tachado ~~
        if c == '~' {
            let n = run_len(&chars, i, '~');
            if n >= 2
                && let Some(close) = find_run(&chars, i + n, '~', 2)
            {
                let body: String = chars[i + n..close].iter().collect();
                if !body.trim().is_empty() {
                    out.push_str("<s>");
                    out.push_str(&render_inline(&body, depth + 1));
                    out.push_str("</s>");
                    i = close + 2;
                    continue;
                }
            }
            for _ in 0..n {
                out.push('~');
            }
            i += n;
            continue;
        }

        push_escaped_char(&mut out, c);
        i += 1;
    }

    out
}

fn run_len(chars: &[char], start: usize, ch: char) -> usize {
    chars[start..].iter().take_while(|&&c| c == ch).count()
}

/// Busca una secuencia de exactamente `n` repeticiones de `ch` desde `from`.
///
/// Exigir exactamente `n` evita que `**a*` cierre la negrita con un solo
/// asterisco y deje el resto desbalanceado.
fn find_run(chars: &[char], from: usize, ch: char, n: usize) -> Option<usize> {
    let mut i = from;
    while i < chars.len() {
        if chars[i] == ch {
            let run = run_len(chars, i, ch);
            if run >= n {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

fn parse_link(chars: &[char], start: usize) -> Option<(String, String, usize)> {
    // start apunta al '['.
    let mut depth = 0usize;
    let mut i = start;
    let mut close_bracket = None;
    while i < chars.len() {
        match chars[i] {
            '\\' => i += 1,
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    close_bracket = Some(i);
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let close_bracket = close_bracket?;
    if chars.get(close_bracket + 1) != Some(&'(') {
        return None;
    }
    let mut j = close_bracket + 2;
    let mut parens = 1usize;
    let mut url = String::new();
    while j < chars.len() {
        match chars[j] {
            '(' => {
                parens += 1;
                url.push('(');
            }
            ')' => {
                parens -= 1;
                if parens == 0 {
                    let label: String = chars[start + 1..close_bracket].iter().collect();
                    return Some((label, url.trim().to_string(), j + 1));
                }
                url.push(')');
            }
            c => url.push(c),
        }
        j += 1;
    }
    None
}

fn parse_autolink(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut i = start + 1;
    let mut url = String::new();
    while i < chars.len() {
        match chars[i] {
            '>' => {
                let u = url.trim();
                if u.starts_with("http://") || u.starts_with("https://") {
                    return Some((u.to_string(), i + 1));
                }
                return None;
            }
            '<' | ' ' | '\n' => return None,
            c => url.push(c),
        }
        i += 1;
    }
    None
}

// ── Escapado ──────────────────────────────────────────────────────────────

fn push_escaped_char(out: &mut String, c: char) {
    match c {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        c => out.push(c),
    }
}

fn push_escaped_str(out: &mut String, s: &str) {
    for c in s.chars() {
        push_escaped_char(out, c);
    }
}

/// Atributo: ademas de `& < >` hay que escapar las comillas.
fn push_escaped_attr(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("&quot;"),
            c => push_escaped_char(out, c),
        }
    }
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_escaped_str(&mut out, s);
    out
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_html_metachars() {
        assert_eq!(to_telegram_html("a < b & c > d"), "a &lt; b &amp; c &gt; d\n");
    }

    #[test]
    fn bold_and_italic() {
        assert_eq!(to_telegram_html("**hola**"), "<b>hola</b>\n");
        assert_eq!(to_telegram_html("*hola*"), "<i>hola</i>\n");
        assert_eq!(to_telegram_html("_hola_"), "<i>hola</i>\n");
    }

    #[test]
    fn nested_bold_italic() {
        assert_eq!(to_telegram_html("**a *b* c**"), "<b>a <i>b</i> c</b>\n");
    }

    #[test]
    fn unmatched_star_is_literal() {
        // El caso que rompe MarkdownV2: un asterisco suelto no debe tumbar el
        // mensaje entero.
        assert_eq!(to_telegram_html("2 * 3 = 6"), "2 * 3 = 6\n");
    }

    #[test]
    fn code_span_is_not_parsed() {
        assert_eq!(
            to_telegram_html("`**no** <b>`"),
            "<code>**no** &lt;b&gt;</code>\n"
        );
    }

    #[test]
    fn fenced_block_with_language() {
        let md = "```rust\nlet x = 1 < 2;\n```";
        assert_eq!(
            to_telegram_html(md),
            "<pre><code class=\"language-rust\">let x = 1 &lt; 2;</code></pre>\n"
        );
    }

    #[test]
    fn unclosed_fence_is_closed() {
        let md = "```\nabc";
        assert_eq!(to_telegram_html(md), "<pre>abc</pre>\n");
    }

    #[test]
    fn link_renders_anchor() {
        assert_eq!(
            to_telegram_html("[txt](https://a.b/c?d=1&e=2)"),
            "<a href=\"https://a.b/c?d=1&amp;e=2\">txt</a>\n"
        );
    }

    #[test]
    fn heading_becomes_bold() {
        assert_eq!(to_telegram_html("## Titulo"), "<b>Titulo</b>\n");
    }

    #[test]
    fn bullet_list() {
        assert_eq!(to_telegram_html("- uno\n- dos"), "• uno\n• dos\n");
    }

    #[test]
    fn table_becomes_bullets() {
        let md = "| A | B |\n|---|---|\n| 1 | 2 |";
        assert_eq!(to_telegram_html(md), "• <b>A</b>: 1 · <b>B</b>: 2\n");
    }

    #[test]
    fn blockquote_groups_lines() {
        assert_eq!(
            to_telegram_html("> uno\n> dos"),
            "<blockquote>uno\ndos</blockquote>\n"
        );
    }

    #[test]
    fn ensure_closed_fences_appends() {
        assert_eq!(ensure_closed_code_fences("```\nabc"), "```\nabc\n```");
        assert_eq!(ensure_closed_code_fences("```\nabc\n```"), "```\nabc\n```");
    }

    #[test]
    fn chunks_reopen_fence() {
        let md = "```rust\nlinea1\nlinea2\nlinea3\n```";
        let chunks = split_markdown_chunks(md, 256);
        assert_eq!(chunks.len(), 1);
        // Con un tope minimo forzado, el fence se cierra y reabre.
        let md2 = format!("```rust\n{}\n```", "x".repeat(600));
        let chunks2 = split_markdown_chunks(&md2, 256);
        assert!(chunks2.len() > 1);
        for c in &chunks2 {
            let opens = c.matches("```").count();
            assert_eq!(opens % 2, 0, "chunk con fence desbalanceado: {c:?}");
        }
    }

    #[test]
    fn deep_nesting_does_not_overflow() {
        let md = "*".repeat(200) + "x" + &"*".repeat(200);
        let _ = to_telegram_html(&md);
    }
}
