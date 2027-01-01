//! Deterministic, byte-preserving RFC 8259 Section 2 JSON minification.
//!
//! Reference: <https://www.rfc-editor.org/info/rfc8259/#section-2>
//!
//! RFC 8259 defines insignificant whitespace strictly as:
//!
//! ```abnf
//! ws = *( %x20 / %x09 / %x0A / %x0D )
//! ```
//!
//! allowed before or after the six structural characters (`[`, `]`, `{`, `}`,
//! `:`, `,`) and around the root JSON text.
//!
//! Why a direct RFC 8259 grammar scanner instead of `serde_json::Value`
//! round-tripping:
//! - Preserves exact object key order and duplicate keys.
//! - Preserves exact number lexemes (`1.00`, `1e5`, arbitrary-precision ints).
//! - Preserves exact string escape sequences (`\/`, `\u0041`, surrogate pairs).
//! - Performs zero heap allocation when input is invalid or already minified.
//! - Strictly deterministic and idempotent, keeping provider KV prefix caches
//!   byte-identical across turns.

use std::borrow::Cow;

/// Nesting ceiling so pathological inputs (`[[[[...`) cannot overflow the stack.
const MAX_JSON_DEPTH: usize = 512;

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn first_non_ws(bytes: &[u8]) -> Option<u8> {
    bytes.iter().copied().find(|&b| !is_ws(b))
}

struct Minifier<'a> {
    bytes: &'a [u8],
    pos: usize,
    copy_from: usize,
    out: Option<Vec<u8>>,
}

impl<'a> Minifier<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            copy_from: 0,
            out: None,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        let start = self.pos;
        while self.pos < self.bytes.len() && is_ws(self.bytes[self.pos]) {
            self.pos += 1;
        }
        if self.pos > start {
            let removed = self.pos - start;
            let buf = self
                .out
                .get_or_insert_with(|| Vec::with_capacity(self.bytes.len().saturating_sub(removed)));
            buf.extend_from_slice(&self.bytes[self.copy_from..start]);
            self.copy_from = self.pos;
        }
    }

    fn parse_value(&mut self, depth: usize) -> bool {
        if depth >= MAX_JSON_DEPTH {
            return false;
        }
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string(),
            Some(b't') => self.parse_literal(b"true"),
            Some(b'f') => self.parse_literal(b"false"),
            Some(b'n') => self.parse_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => false,
        }
    }

    fn parse_object(&mut self, depth: usize) -> bool {
        if self.next_byte() != Some(b'{') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return true;
        }
        loop {
            if !self.parse_string() {
                return false;
            }
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return false;
            }
            self.skip_ws();
            if !self.parse_value(depth) {
                return false;
            }
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => self.skip_ws(),
                Some(b'}') => return true,
                _ => return false,
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> bool {
        if self.next_byte() != Some(b'[') {
            return false;
        }
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return true;
        }
        loop {
            if !self.parse_value(depth) {
                return false;
            }
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => self.skip_ws(),
                Some(b']') => return true,
                _ => return false,
            }
        }
    }

    fn parse_string(&mut self) -> bool {
        if self.next_byte() != Some(b'"') {
            return false;
        }
        while let Some(b) = self.next_byte() {
            match b {
                b'"' => return true,
                b'\\' => match self.next_byte() {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => {}
                    Some(b'u') => {
                        let Some(hex) = self.bytes.get(self.pos..self.pos + 4) else {
                            return false;
                        };
                        if !hex.iter().all(u8::is_ascii_hexdigit) {
                            return false;
                        }
                        self.pos += 4;
                    }
                    _ => return false,
                },
                // Unescaped control characters U+0000..=U+001F are forbidden by RFC 8259.
                b if b < 0x20 => return false,
                _ => {}
            }
        }
        false
    }

    fn parse_number(&mut self) -> bool {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.next_byte() {
            Some(b'0') => {}
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return false,
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.consume_digits() {
                return false;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.consume_digits() {
                return false;
            }
        }
        true
    }

    fn consume_digits(&mut self) -> bool {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        self.pos > start
    }

    fn parse_literal(&mut self, literal: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            true
        } else {
            false
        }
    }

    fn finish(self) -> Option<String> {
        let mut buf = self.out?;
        buf.extend_from_slice(&self.bytes[self.copy_from..]);
        // Only ASCII ws bytes (0x20, 0x09, 0x0A, 0x0D) were skipped from valid UTF-8.
        String::from_utf8(buf).ok()
    }
}

/// Validates and minifies a standalone RFC 8259 JSON object or array.
/// Returns `(is_valid_container, Some(minified))` when whitespace was removed,
/// `(true, None)` when already compact, or `(false, None)` when invalid or scalar.
fn validate_and_minify_container(input: &str) -> (bool, Option<String>) {
    let bytes = input.as_bytes();
    if !matches!(first_non_ws(bytes), Some(b'{' | b'[')) {
        return (false, None);
    }
    let mut m = Minifier::new(bytes);
    m.skip_ws();
    if !m.parse_value(0) {
        return (false, None);
    }
    m.skip_ws();
    if m.pos != bytes.len() {
        return (false, None);
    }
    (true, m.finish())
}

/// Strips insignificant RFC 8259 Section 2 whitespace from a valid JSON object
/// or array. Returns `None` if `input` is invalid, a bare scalar, or already compact.
pub fn minify_json(input: &str) -> Option<String> {
    validate_and_minify_container(input).1
}

/// Deterministically minifies valid RFC 8259 JSON in text:
/// 1. Standalone JSON object or array (with optional surrounding RFC 8259 `ws`).
/// 2. JSONL / NDJSON where at least two non-empty lines are all valid JSON
///    objects or arrays.
/// 3. Markdown fenced ```` ```json ```` blocks containing valid JSON objects or arrays.
///
/// Returns `Cow::Borrowed(input)` with zero allocations when nothing shrinks.
pub fn minify_json_in_text(input: &str) -> Cow<'_, str> {
    if let Some(first) = first_non_ws(input.as_bytes())
        && matches!(first, b'{' | b'[')
    {
        let (valid, minified) = validate_and_minify_container(input);
        if let Some(out) = minified {
            return Cow::Owned(out);
        }
        if valid {
            return Cow::Borrowed(input);
        }
        if input.contains('\n')
            && let Some(out) = minify_jsonl(input)
        {
            return Cow::Owned(out);
        }
    }

    if input.contains("```")
        && let Some(out) = minify_fenced_json_blocks(input)
    {
        return Cow::Owned(out);
    }

    Cow::Borrowed(input)
}

fn minify_jsonl(input: &str) -> Option<String> {
    let mut records: Vec<Cow<'_, str>> = Vec::new();
    let mut non_ws_lines = 0usize;

    for raw_line in input.split('\n') {
        if raw_line.bytes().all(is_ws) {
            continue;
        }
        let (valid, minified) = validate_and_minify_container(raw_line);
        if !valid {
            return None;
        }
        non_ws_lines += 1;
        match minified {
            Some(min) => records.push(Cow::Owned(min)),
            None => records.push(Cow::Borrowed(raw_line)),
        }
    }

    if non_ws_lines < 2 {
        return None;
    }
    let joined = records.join("\n");
    if joined.len() < input.len() {
        Some(joined)
    } else {
        None
    }
}

fn parse_fence_open(line: &str) -> Option<(&str, usize)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    let tick_start = i;
    while i < bytes.len() && bytes[i] == b'`' {
        i += 1;
    }
    let tick_count = i - tick_start;
    if tick_count < 3 {
        return None;
    }
    let rest = line[i..].trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'));
    Some((rest, tick_count))
}

fn is_fence_close(line: &str, open_ticks: usize) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && i < 3 && bytes[i] == b' ' {
        i += 1;
    }
    let tick_start = i;
    while i < bytes.len() && bytes[i] == b'`' {
        i += 1;
    }
    let tick_count = i - tick_start;
    if tick_count < open_ticks {
        return false;
    }
    bytes[i..]
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

fn line_ending(line: &str) -> &'static str {
    if line.ends_with("\r\n") {
        "\r\n"
    } else if line.ends_with('\n') {
        "\n"
    } else {
        ""
    }
}

fn minify_fenced_json_blocks(input: &str) -> Option<String> {
    let mut out: Option<String> = None;
    let mut copy_from = 0usize;
    let mut offset = 0usize;
    let mut open_ticks = 0usize;
    let mut is_json_fence = false;
    let mut body_start = 0usize;
    let mut last_body_eol = "";

    for line in input.split_inclusive('\n') {
        let line_start = offset;
        offset += line.len();

        if open_ticks == 0 {
            if let Some((lang, ticks)) = parse_fence_open(line) {
                open_ticks = ticks;
                is_json_fence = lang.eq_ignore_ascii_case("json");
                body_start = offset;
                last_body_eol = "";
            }
            continue;
        }

        if is_fence_close(line, open_ticks) {
            if is_json_fence && line_start > body_start {
                let body = &input[body_start..line_start];
                if let Some(min) = minify_json(body) {
                    let new_len = min.len() + last_body_eol.len();
                    if new_len < body.len() {
                        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                        buf.push_str(&input[copy_from..body_start]);
                        buf.push_str(&min);
                        buf.push_str(last_body_eol);
                        copy_from = line_start;
                    }
                }
            }
            open_ticks = 0;
            is_json_fence = false;
        } else {
            last_body_eol = line_ending(line);
        }
    }

    let mut buf = out?;
    buf.push_str(&input[copy_from..]);
    Some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minifies_pretty_json_and_strips_only_rfc8259_ws() {
        let input = " \t\r\n{\n  \"a\": 1,\r\n  \"b\": [ true , false , null ]\n}\n ";
        assert_eq!(minify_json(input).as_deref(), Some(r#"{"a":1,"b":[true,false,null]}"#));
    }

    #[test]
    fn preserves_strings_escapes_numbers_key_order_and_duplicate_keys() {
        let input = r#"{
  "z": "  keep   \t spaces : , {} []  ",
  "a": 1.00,
  "big": 999999999999999999999999999999,
  "exp": 1.50E+03,
  "dup": 1,
  "dup": 2,
  "esc": "a\/b \u0041 \u0020 \" \\ \n",
  "utf8": "café 日本語"
}"#;
        let expected = r#"{"z":"  keep   \t spaces : , {} []  ","a":1.00,"big":999999999999999999999999999999,"exp":1.50E+03,"dup":1,"dup":2,"esc":"a\/b \u0041 \u0020 \" \\ \n","utf8":"café 日本語"}"#;
        let out = minify_json(input).unwrap();
        assert_eq!(out, expected);
        // Idempotent.
        assert_eq!(minify_json(&out), None);
    }

    #[test]
    fn rejects_already_compact_scalars_and_invalid_json() {
        let cases = [
            "",
            "   \n\t",
            r#"{"a":1,"b":[2,3]}"#,
            "[]",
            "{}",
            "  42  ",
            "  true\n",
            "  \"hello\"  ",
            "{\"a\": 1,}",
            "[1, 2,]",
            "{a: 1}",
            "{\"a\": 'b'}",
            "{\"a\": 01}",
            "{\"a\": 1.}",
            "{\"a\": 1e}",
            "{\"a\": +1}",
            "{\"a\": \"bad\nnewline\"}",
            "{\"a\": \"\\x20\"}",
            "{\"a\": \"\\u123\"}",
            "{\"a\": 1} trailing",
            "\u{00a0}{\"a\": 1}",
            "{\"a\":\x0b1}",
            "{\"a\":\x0c1}",
            "\u{feff}{\"a\": 1}",
            "{\"a\": 1 // comment\n}",
        ];
        for case in cases {
            assert_eq!(minify_json(case), None, "unexpectedly minified: {case:?}");
        }
    }

    #[test]
    fn rejects_excessive_nesting_without_stack_overflow() {
        let deep = format!("{}1{}", "[".repeat(600), "]".repeat(600));
        assert_eq!(minify_json(&deep), None);
    }

    #[test]
    fn minifies_jsonl_records_only_when_all_lines_are_json_containers() {
        let jsonl = "{\"a\": 1, \"b\": 2}\n\n{\"c\": 3, \"d\": 4}\n";
        assert_eq!(
            minify_json_in_text(jsonl).as_ref(),
            "{\"a\":1,\"b\":2}\n{\"c\":3,\"d\":4}"
        );

        let mixed = "{\"a\": 1}\nnot json\n{\"b\": 2}";
        assert!(matches!(minify_json_in_text(mixed), Cow::Borrowed(_)));
    }

    #[test]
    fn minifies_fenced_json_blocks_only_and_preserves_other_fences() {
        let doc = "Header:\n```json\n{\n  \"k\": \"v\",\n  \"arr\": [ 1 , 2 ]\n}\n```\nKeep:\n```python\n{\n  \"k\": \"v\"\n}\n```\nDone.";
        let expected = "Header:\n```json\n{\"k\":\"v\",\"arr\":[1,2]}\n```\nKeep:\n```python\n{\n  \"k\": \"v\"\n}\n```\nDone.";
        assert_eq!(minify_json_in_text(doc).as_ref(), expected);

        let already = "```json\n{\"a\":1}\n```";
        assert!(matches!(minify_json_in_text(already), Cow::Borrowed(_)));

        let unclosed = "```json\n{\n  \"a\": 1\n}";
        assert!(matches!(minify_json_in_text(unclosed), Cow::Borrowed(_)));
    }

    #[test]
    fn preserves_crlf_line_endings_around_fenced_json_block() {
        let doc = "A\r\n```json\r\n{\r\n  \"a\": 1\r\n}\r\n```\r\nB";
        let expected = "A\r\n```json\r\n{\"a\":1}\r\n```\r\nB";
        assert_eq!(minify_json_in_text(doc).as_ref(), expected);
    }

    #[test]
    fn ignores_read_file_line_numbered_json() {
        let numbered = "1| {\n2|   \"name\": \"kaede\",\n3|   \"version\": \"0.1.0\"\n4| }";
        assert!(matches!(minify_json_in_text(numbered), Cow::Borrowed(_)));
    }
}
