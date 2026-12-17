//! Intercepción conservadora de comandos bash que tienen equivalente nativo.
//!
//! El agente usa `bash` para el 76% de sus llamadas, y de esas un 38% son
//! patrones que ya tienen una tool nativa mejor. En vez de confiar en que el
//! modelo obedezca al prompt, aquí se detectan los patrones **inequívocos** y se
//! ejecuta la tool nativa, devolviendo el resultado con el mismo formato que
//! esperaría el modelo.
//!
//! Principio de diseño: **preferir no interceptar a interceptar mal**. Si hay
//! cualquier duda (ruta fuera del repo indexado, flags raros, pipes, redirecciones,
//! múltiples comandos), se deja pasar el bash original. Un falso negativo cuesta
//! una llamada; un falso positivo confunde al modelo y cuesta tres.
//!
//! Patrones interceptados (solo si el fichero pertenece a un proyecto indexado):
//! - `grep -n "patrón" fichero.rs`  -> search_graph filtrado por fichero
//! - `sed -n 'A,Bp' fichero.rs`     -> get_code_snippet del símbolo que cubre A..B
//! - `cat fichero.rs | head -N`     -> file_outline
//!
//! Todo lo demás (cargo, git, curl, python, logs, configs, deps) pasa intacto.

use serde_json::json;
use std::path::{Path, PathBuf};

/// Qué tool nativa sustituye al comando, con sus argumentos ya resueltos.
#[derive(Debug, Clone, PartialEq)]
pub enum Interception {
    /// `grep -n "patrón" fichero` -> búsqueda en el grafo acotada al fichero.
    SearchGraph {
        query: String,
        file: String,
        /// Raíz del repo resuelta (del prefijo `cd X &&` o del cwd). Se pasa
        /// como `project` a la tool nativa para no depender de que el cwd de la
        /// sesion coincida con el repo.
        repo: String,
    },
    /// `sed -n 'A,Bp' fichero` -> cuerpo del símbolo que cubre ese rango.
    CodeSnippet {
        file: String,
        start: usize,
        end: usize,
        repo: String,
    },
    /// `cat fichero | head -N` -> outline del fichero.
    FileOutline { file: String, repo: String },
}

impl Interception {
    /// Nombre de la tool nativa que se ejecutará.
    pub fn tool_name(&self) -> &'static str {
        match self {
            Interception::SearchGraph { .. } => "search_graph",
            Interception::CodeSnippet { .. } => "get_code_snippet",
            Interception::FileOutline { .. } => "file_outline",
        }
    }

    /// Argumentos para la tool nativa.
    pub fn args(&self) -> serde_json::Value {
        match self {
            Interception::SearchGraph { query, repo, .. } => {
                json!({ "query": query, "project": repo })
            }
            Interception::CodeSnippet { file, start, repo, .. } => {
                json!({ "qualified_name": file, "start_line": start, "project": repo })
            }
            Interception::FileOutline { file, repo } => {
                json!({ "path": file, "project": repo })
            }
        }
    }

    /// Raiz del repo asociada a la intercepcion.
    pub fn repo(&self) -> &str {
        match self {
            Interception::SearchGraph { repo, .. }
            | Interception::CodeSnippet { repo, .. }
            | Interception::FileOutline { repo, .. } => repo,
        }
    }

    /// Explicación legible para el log y para el soul del agente.
    pub fn describe(&self) -> String {
        match self {
            Interception::SearchGraph { query, file, .. } => {
                format!("grep -n '{query}' {file} -> search_graph")
            }
            Interception::CodeSnippet { file, start, end, .. } => {
                format!("sed -n '{start},{end}p' {file} -> get_code_snippet")
            }
            Interception::FileOutline { file, .. } => {
                format!("cat {file} | head -> file_outline")
            }
        }
    }
}

/// Decide si un comando bash debe interceptarse.
///
/// `is_indexed_file` responde si una ruta pertenece a un proyecto ya indexado.
/// Si devuelve false, no se intercepta: el grafo no tendría el fichero y el
/// resultado sería peor que el grep original.
pub fn detect(
    command: &str,
    cwd: &Path,
    is_indexed_file: impl Fn(&Path) -> bool,
) -> Option<Interception> {
    let cmd = command.trim();

    // Solo se aceptan comandos de una línea.
    if cmd.lines().count() > 1 {
        return None;
    }

    // Prefijo `cd <dir> && `: es el patrón más común en uso real (77% de los
    // greps). Se extrae el directorio y se reescribe el cwd para resolver las
    // rutas relativas igual que lo haría el shell.
    let (cmd, effective_cwd) = match split_cd_prefix(cmd) {
        Some((dir, rest)) => {
            let base = if Path::new(&dir).is_absolute() {
                PathBuf::from(&dir)
            } else {
                cwd.join(&dir)
            };
            (rest, base)
        }
        None => (cmd.to_string(), cwd.to_path_buf()),
    };
    let cmd = cmd.trim();
    let cwd = effective_cwd.as_path();

    // Rechazo rápido: cualquier otra composición cambia la semántica.
    if cmd.contains(';')
        || cmd.contains("&&")
        || cmd.contains("||")
        || cmd.contains('>')
        || cmd.contains("$(")
        || cmd.contains('`')
    {
        return None;
    }

    if let Some(i) = detect_grep(cmd, cwd, &is_indexed_file) {
        return Some(i);
    }
    if let Some(i) = detect_sed(cmd, cwd, &is_indexed_file) {
        return Some(i);
    }
    if let Some(i) = detect_cat_head(cmd, cwd, &is_indexed_file) {
        return Some(i);
    }
    None
}

/// Separa un prefijo `cd <dir> && ` del resto del comando.
///
/// Devuelve `(dir, resto)` solo si el prefijo es exactamente un `cd` simple
/// seguido de `&&`. Cualquier otra forma (`cd -`, `cd $VAR`, `cd a; cd b`)
/// devuelve None y el comando se deja pasar intacto.
fn split_cd_prefix(cmd: &str) -> Option<(String, String)> {
    let rest = cmd.strip_prefix("cd ")?;
    let (dir, tail) = rest.split_once("&&")?;
    let dir = dir.trim();
    if dir.is_empty() || dir.contains('$') || dir.contains('`') || dir.contains('~') {
        return None;
    }
    // Un solo directorio, sin espacios raros.
    if dir.split_whitespace().count() != 1 {
        return None;
    }
    Some((dir.to_string(), tail.trim().to_string()))
}

/// `grep -n "patrón" fichero` o `grep -n patrón fichero`.
///
/// Solo se aceptan las formas simples: sin `-r`, sin `--include`, sin `-A/-B`,
/// sin múltiples ficheros. Con flags raros el resultado del grafo no equivaldría.
fn detect_grep(
    cmd: &str,
    cwd: &Path,
    is_indexed: &impl Fn(&Path) -> bool,
) -> Option<Interception> {
    let rest = cmd.strip_prefix("grep ")?;
    let tokens = shell_tokens(rest);
    if tokens.is_empty() {
        return None;
    }

    let mut pattern: Option<String> = None;
    let mut file: Option<String> = None;
    let mut saw_n_flag = false;

    for tok in &tokens {
        if tok.starts_with('-') {
            // Solo se permite -n (y combinaciones que lo incluyan sin otras
            // letras que cambien la salida: -n, -in, -ni).
            let flags = tok.trim_start_matches('-');
            if flags.is_empty() || !flags.chars().all(|c| c == 'n' || c == 'i') {
                return None;
            }
            if flags.contains('n') {
                saw_n_flag = true;
            }
            continue;
        }
        if pattern.is_none() {
            pattern = Some(tok.clone());
        } else if file.is_none() {
            file = Some(tok.clone());
        } else {
            // Más de un fichero: no interceptar.
            return None;
        }
    }

    if !saw_n_flag {
        return None;
    }
    let pattern = pattern?;
    let file = file?;

    // El patrón debe ser un identificador simple. Si lleva regex, comodines o
    // espacios, el grafo no lo puede resolver igual.
    if !is_searchable_pattern(&pattern) {
        return None;
    }

    let path = resolve(cwd, &file);
    if !is_indexed(&path) {
        return None;
    }

    Some(Interception::SearchGraph {
        query: pattern,
        file,
        repo: cwd.display().to_string(),
    })
}

/// `sed -n 'A,Bp' fichero`.
fn detect_sed(cmd: &str, cwd: &Path, is_indexed: &impl Fn(&Path) -> bool) -> Option<Interception> {
    let rest = cmd.strip_prefix("sed ")?;
    let tokens = shell_tokens(rest);
    if tokens.len() != 3 {
        return None;
    }
    if tokens[0] != "-n" {
        return None;
    }
    let range = &tokens[1];
    let file = &tokens[2];

    // Formato exacto A,Bp
    let body = range.strip_suffix('p')?;
    let (a, b) = body.split_once(',')?;
    let start: usize = a.trim().parse().ok()?;
    let end: usize = b.trim().parse().ok()?;
    if start == 0 || end < start {
        return None;
    }

    let path = resolve(cwd, file);
    if !is_indexed(&path) {
        return None;
    }

    Some(Interception::CodeSnippet {
        file: file.clone(),
        start,
        end,
        repo: cwd.display().to_string(),
    })
}

/// `cat fichero | head -N` o `cat fichero | head`.
fn detect_cat_head(
    cmd: &str,
    cwd: &Path,
    is_indexed: &impl Fn(&Path) -> bool,
) -> Option<Interception> {
    let (left, right) = cmd.split_once('|')?;
    let left = left.trim();
    let right = right.trim();

    let file = left.strip_prefix("cat ")?.trim();
    if file.contains(' ') {
        return None;
    }

    // head o head -N
    if right != "head" {
        let n = right.strip_prefix("head -")?;
        if n.parse::<usize>().is_err() {
            return None;
        }
    }

    let path = resolve(cwd, file);
    if !is_indexed(&path) {
        return None;
    }

    Some(Interception::FileOutline {
        file: file.to_string(),
        repo: cwd.display().to_string(),
    })
}

/// Tokeniza respetando comillas simples y dobles.
fn shell_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in s.chars() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            None => match ch {
                '\'' | '"' => quote = Some(ch),
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        out.push(std::mem::take(&mut cur));
                    }
                }
                c => cur.push(c),
            },
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// True si el patrón es buscable en el grafo.
///
/// Se aceptan identificadores (`run_turn`, `DaemonApp::run_turn`) y también
/// patrones con prefijo de declaración (`fn run_turn`, `struct Config`), que
/// son el caso más común en uso real: `search_graph` los resuelve igual porque
/// tokeniza por palabras. Se rechaza cualquier cosa con metacaracteres de regex
/// (`.*`, `^`, `$`, `[`, `|`) porque el grafo no los interpreta.
fn is_searchable_pattern(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    // Metacaracteres de regex: el grafo no los soporta.
    if t.contains(".*")
        || t.contains('^')
        || t.contains('$')
        || t.contains('[')
        || t.contains(']')
        || t.contains('|')
        || t.contains('\\')
        || t.contains('*')
        || t.contains('+')
        || t.contains('?')
        || t.contains('(')
        || t.contains(')')
    {
        return false;
    }
    // Solo letras, dígitos, espacios, `_`, `:`, `.` y `-`.
    t.chars()
        .all(|c| c.is_alphanumeric() || c == '_' || c == ':' || c == '.' || c == '-' || c == ' ')
}

fn resolve(cwd: &Path, file: &str) -> PathBuf {
    let p = PathBuf::from(file);
    if p.is_absolute() {
        p
    } else {
        cwd.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn always_indexed(_: &Path) -> bool {
        true
    }
    fn never_indexed(_: &Path) -> bool {
        false
    }

    #[test]
    fn detects_simple_grep() {
        let i = detect(
            r#"grep -n "run_turn" crates/kaede-agentd/src/daemon.rs"#,
            Path::new("/repo"),
            always_indexed,
        )
        .unwrap();
        assert_eq!(
            i,
            Interception::SearchGraph {
                query: "run_turn".into(),
                file: "crates/kaede-agentd/src/daemon.rs".into(),
                repo: "/repo".into()
            }
        );
        assert_eq!(i.tool_name(), "search_graph");
    }

    #[test]
    fn detects_grep_without_quotes() {
        let i = detect("grep -n run_turn daemon.rs", Path::new("/repo"), always_indexed).unwrap();
        assert_eq!(i.tool_name(), "search_graph");
    }

    #[test]
    fn rejects_grep_on_unindexed_file() {
        assert!(
            detect("grep -n foo bar.rs", Path::new("/repo"), never_indexed).is_none(),
            "no debe interceptar ficheros fuera del grafo"
        );
    }

    #[test]
    fn rejects_grep_with_regex_pattern() {
        // Patrón con regex: el grafo no lo resuelve igual.
        assert!(detect(r#"grep -n "fn .*turn" a.rs"#, Path::new("/r"), always_indexed).is_none());
        assert!(detect(r#"grep -n "^pub" a.rs"#, Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn rejects_grep_with_extra_flags() {
        // -r, -A, -B, --include cambian la salida.
        assert!(detect("grep -rn foo .", Path::new("/r"), always_indexed).is_none());
        assert!(detect("grep -n -A 5 foo a.rs", Path::new("/r"), always_indexed).is_none());
        assert!(detect("grep -n --include=*.rs foo a.rs", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn rejects_grep_without_n_flag() {
        assert!(detect("grep foo a.rs", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn rejects_grep_with_multiple_files() {
        assert!(detect("grep -n foo a.rs b.rs", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn detects_sed_range() {
        let i = detect("sed -n '100,140p' daemon.rs", Path::new("/repo"), always_indexed).unwrap();
        assert_eq!(
            i,
            Interception::CodeSnippet {
                file: "daemon.rs".into(),
                start: 100,
                end: 140,
                repo: "/repo".into()
            }
        );
        assert_eq!(i.tool_name(), "get_code_snippet");
    }

    #[test]
    fn rejects_sed_without_p_suffix() {
        assert!(detect("sed -n '100,140' a.rs", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn rejects_sed_with_other_commands() {
        assert!(detect("sed -i 's/a/b/' a.rs", Path::new("/r"), always_indexed).is_none());
        assert!(detect("sed -n '1,5p' a.rs | head", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn detects_cat_head() {
        let i = detect("cat daemon.rs | head -50", Path::new("/repo"), always_indexed).unwrap();
        assert_eq!(
            i,
            Interception::FileOutline {
                file: "daemon.rs".into(),
                repo: "/repo".into()
            }
        );
        assert_eq!(i.tool_name(), "file_outline");
    }

    #[test]
    fn detects_cat_head_without_n() {
        let i = detect("cat a.rs | head", Path::new("/r"), always_indexed).unwrap();
        assert_eq!(i.tool_name(), "file_outline");
    }

    #[test]
    fn detects_cd_prefix_and_resolves_relative_paths() {
        // El patron mas comun en uso real: cd al repo y grep relativo.
        let i = detect(
            r#"cd /repo && grep -n "run_turn" crates/daemon.rs"#,
            Path::new("/home/user"),
            always_indexed,
        )
        .unwrap();
        assert_eq!(
            i,
            Interception::SearchGraph {
                query: "run_turn".into(),
                file: "crates/daemon.rs".into(),
                repo: "/repo".into()
            }
        );
    }

    #[test]
    fn cd_prefix_resolves_relative_dir_against_cwd() {
        // cd relativo: la ruta del fichero se resuelve contra cwd/dir.
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let i = detect(
            "cd sub && sed -n '10,20p' a.rs",
            Path::new("/base"),
            move |p: &Path| {
                seen2.lock().unwrap().push(p.to_path_buf());
                true
            },
        )
        .unwrap();
        assert_eq!(i.tool_name(), "get_code_snippet");
        let paths = seen.lock().unwrap();
        assert!(
            paths.iter().any(|p| p == Path::new("/base/sub/a.rs")),
            "deberia resolver contra /base/sub: {paths:?}"
        );
    }

    #[test]
    fn rejects_cd_with_vars_or_tilde() {
        for cmd in [
            "cd $HOME && grep -n foo a.rs",
            "cd ~/repo && grep -n foo a.rs",
            "cd `pwd` && grep -n foo a.rs",
        ] {
            assert!(
                detect(cmd, Path::new("/r"), always_indexed).is_none(),
                "no debe interceptar: {cmd}"
            );
        }
    }

    #[test]
    fn rejects_cd_without_simple_dir() {
        assert!(detect("cd a b && grep -n foo x.rs", Path::new("/r"), always_indexed).is_none());
        assert!(detect("cd && grep -n foo x.rs", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn rejects_compound_commands() {
        // Cualquier composición cambia la semántica.
        for cmd in [
            "grep -n foo a.rs; echo done",
            "grep -n foo a.rs && echo ok",
            "grep -n foo a.rs > out.txt",
            "grep -n foo a.rs || true",
            "echo $(grep -n foo a.rs)",
        ] {
            assert!(
                detect(cmd, Path::new("/r"), always_indexed).is_none(),
                "no debe interceptar: {cmd}"
            );
        }
    }

    #[test]
    fn rejects_non_interceptable_commands() {
        for cmd in [
            "cargo build --release",
            "git status",
            "curl https://api.example.com",
            "python3 -c 'print(1)'",
            "systemctl --user status kaede-agentd",
            "journalctl -u kaede-agentd -n 50",
            "ls -la",
            "df -h",
            "ps -eo pid,args",
        ] {
            assert!(
                detect(cmd, Path::new("/r"), always_indexed).is_none(),
                "no debe interceptar: {cmd}"
            );
        }
    }

    #[test]
    fn rejects_multiline_commands() {
        assert!(detect("grep -n foo a.rs\necho hi", Path::new("/r"), always_indexed).is_none());
    }

    #[test]
    fn shell_tokens_respects_quotes() {
        assert_eq!(
            shell_tokens(r#"-n "hello world" a.rs"#),
            vec!["-n", "hello world", "a.rs"]
        );
        assert_eq!(shell_tokens("-n 'x y' f"), vec!["-n", "x y", "f"]);
    }

    #[test]
    fn searchable_pattern_accepts_identifiers_and_decl_prefixes() {
        assert!(is_searchable_pattern("run_turn"));
        assert!(is_searchable_pattern("DaemonApp::run_turn"));
        assert!(is_searchable_pattern("a.b"));
        // Prefijos de declaracion: el caso mas comun en uso real.
        assert!(is_searchable_pattern("fn run_turn"));
        assert!(is_searchable_pattern("struct Config"));
        assert!(is_searchable_pattern("pub async fn run_turn"));
        // Metacaracteres de regex: el grafo no los soporta.
        assert!(!is_searchable_pattern("fn .*turn"));
        assert!(!is_searchable_pattern("^pub"));
        assert!(!is_searchable_pattern("a|b"));
        assert!(!is_searchable_pattern("foo[0-9]"));
        assert!(!is_searchable_pattern(""));
    }

    #[test]
    fn detects_grep_with_declaration_prefix_pattern() {
        // El patron real que se uso: 'fn run_turn' con espacio dentro de comillas.
        let i = detect(
            r#"cd /repo && grep -n 'fn run_turn' crates/daemon.rs"#,
            Path::new("/home/user"),
            always_indexed,
        )
        .unwrap();
        assert_eq!(
            i,
            Interception::SearchGraph {
                query: "fn run_turn".into(),
                file: "crates/daemon.rs".into(),
                repo: "/repo".into()
            }
        );
    }

    #[test]
    fn describe_is_human_readable() {
        let i = Interception::SearchGraph {
            query: "foo".into(),
            file: "a.rs".into(),
            repo: "/repo".into(),
        };
        assert!(i.describe().contains("grep"));
        assert!(i.describe().contains("search_graph"));
    }
}
