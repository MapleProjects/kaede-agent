//! Tools nativas del grafo de código.
//!
//! Estas tools sustituyen por completo al MCP `codebase-memory-mcp`: viven en
//! el mismo proceso que el agente, no requieren configuración ni arrancar un
//! binario externo, y comparten el motor SQLite+FTS5 de `codebase_engine`.
//!
//! Superficie deliberadamente pequeña (7 tools) para no inflar el contexto:
//! - `index_repository`  indexa o reindexa un repo (incremental).
//! - `list_projects`     qué hay indexado.
//! - `get_architecture`  resumen: lenguajes, tipos, hotspots.
//! - `search_graph`      búsqueda BM25 por nombre/firma.
//! - `get_code_snippet`  cuerpo real de un símbolo.
//! - `trace_path`        callers/callees con profundidad.
//! - `index_status`      estado y estadísticas de un proyecto.

use crate::codebase_engine::{
    CodebaseEngine, default_graph_path, no_project_hint, project_name_for, require_project,
};
use crate::codebase_index::{architecture_summary, format_hits, format_report, index_repository};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Nombres de las tools nativas del grafo.
pub const NATIVE_CODEBASE_TOOLS: &[&str] = &[
    "index_repository",
    "list_projects",
    "get_architecture",
    "search_graph",
    "get_code_snippet",
    "trace_path",
    "index_status",
];

/// True si el nombre corresponde a una tool nativa del grafo.
pub fn is_native_codebase_tool(name: &str) -> bool {
    NATIVE_CODEBASE_TOOLS.contains(&name)
}

/// Definiciones de las tools para el modelo.
pub fn tool_definitions() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "index_repository",
            "Indexa un repositorio en el grafo de código local (incremental: solo reprocesa \
             ficheros cambiados). Llama a esta tool con `path` cuando trabajes en un proyecto \
             fuera del cwd de la sesión (por ejemplo, sesiones iniciadas en `~`). Sin `path` \
             usa el cwd de la sesión.",
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Ruta del repo (soporta `~/` y rutas relativas). Por defecto el cwd." },
                    "project": { "type": "string", "description": "Nombre del proyecto. Por defecto el nombre del directorio." },
                    "max_files": { "type": "integer", "description": "Tope de ficheros a indexar (default 5000)." }
                }
            }),
        ),
        (
            "list_projects",
            "Lista los proyectos indexados en el grafo con su ruta y fecha de indexado.",
            json!({ "type": "object", "properties": {} }),
        ),
        (
            "get_architecture",
            "Resumen de arquitectura de un proyecto: símbolos por tipo, ficheros con más \
             símbolos y tipos de relación. Punto de entrada para entender un repo.",
            json!({
                "type": "object",
                "properties": {
                    "project": { "type": "string", "description": "Proyecto. Por defecto el del cwd." }
                }
            }),
        ),
        (
            "search_graph",
            "Busca símbolos en el grafo por nombre o firma (BM25). Devuelve nombre, tipo, \
             fichero:líneas y qualified_name. Mucho más barato que grep para localizar código. \
             Con varios términos exige que todos aparezcan (AND) y solo cae a OR si nada coincide.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Términos de búsqueda (todos deben aparecer; si no, se relaja a cualquiera)." },
                    "project": { "type": "string" },
                    "label": { "type": "string", "description": "Filtra por tipo: Function, Method, Struct, Class, Enum, Trait, Module, File, Constant." },
                    "limit": { "type": "integer", "description": "Máximo de resultados (default 20)." }
                },
                "required": ["query"]
            }),
        ),
        (
            "get_code_snippet",
            "Devuelve el cuerpo real de un símbolo leyendo el fichero. Acepta el qualified_name \
             exacto de search_graph o un nombre corto (resuelve por búsqueda).",
            json!({
                "type": "object",
                "properties": {
                    "qualified_name": { "type": "string", "description": "qualified_name o nombre corto." },
                    "project": { "type": "string" }
                },
                "required": ["qualified_name"]
            }),
        ),
        (
            "trace_path",
            "Traza quién llama a un símbolo (inbound) o a quién llama (outbound) siguiendo \
             aristas CALLS hasta `depth` niveles. Para análisis de impacto.",
            json!({
                "type": "object",
                "properties": {
                    "function_name": { "type": "string", "description": "qualified_name o nombre corto." },
                    "project": { "type": "string" },
                    "direction": { "type": "string", "enum": ["inbound", "outbound", "both"], "description": "Default both." },
                    "depth": { "type": "integer", "description": "Niveles a recorrer (default 2)." }
                },
                "required": ["function_name"]
            }),
        ),
        (
            "index_status",
            "Estado del grafo de un proyecto: símbolos, relaciones, ficheros y fecha de indexado.",
            json!({
                "type": "object",
                "properties": {
                    "project": { "type": "string" }
                }
            }),
        ),
    ]
}

/// Estado compartido del motor (una conexión SQLite reutilizada).
#[derive(Clone)]
pub struct CodebaseTools {
    engine: Arc<Mutex<CodebaseEngine>>,
}

impl CodebaseTools {
    /// Abre el grafo por defecto.
    pub fn open_default() -> Result<Self> {
        let path = default_graph_path();
        let engine = CodebaseEngine::open(&path)?;
        Ok(Self {
            engine: Arc::new(Mutex::new(engine)),
        })
    }

    /// Abre un grafo concreto (tests).
    pub fn open_at(path: &Path) -> Result<Self> {
        let engine = CodebaseEngine::open(path)?;
        Ok(Self {
            engine: Arc::new(Mutex::new(engine)),
        })
    }

    /// En memoria (tests).
    pub fn in_memory() -> Result<Self> {
        let engine = CodebaseEngine::open_memory()?;
        Ok(Self {
            engine: Arc::new(Mutex::new(engine)),
        })
    }

    /// True si la ruta pertenece a un proyecto ya indexado.
    ///
    /// Se usa para decidir si un comando bash puede interceptarse: si el
    /// fichero no esta en el grafo, la tool nativa no lo encontraria y el
    /// resultado seria peor que el comando original.
    pub fn is_indexed_file(&self, path: &Path) -> bool {
        let Ok(engine) = self.engine.lock() else {
            return false;
        };
        let Ok(projects) = engine.list_projects() else {
            return false;
        };
        let abs = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        for (_name, root, _) in projects {
            if abs.starts_with(Path::new(&root)) {
                return true;
            }
        }
        false
    }

    /// Ejecuta una tool nativa del grafo sin bloquear workers de Tokio.
    pub async fn call(&self, tool: &str, args: &Value, cwd: &Path) -> Result<String> {
        let me = self.clone();
        let tool = tool.to_string();
        let args = args.clone();
        let cwd = cwd.to_path_buf();
        tokio::task::spawn_blocking(move || match tool.as_str() {
            "index_repository" => me.index_repository(&args, &cwd),
            "list_projects" => me.list_projects(),
            "get_architecture" => me.get_architecture(&args, &cwd),
            "search_graph" => me.search_graph(&args, &cwd),
            "get_code_snippet" => me.get_code_snippet(&args, &cwd),
            "trace_path" => me.trace_path(&args, &cwd),
            "index_status" => me.index_status(&args, &cwd),
            other => bail!("tool de grafo desconocida: {other}"),
        })
        .await
        .context("codebase tool worker panicked")?
    }

    fn index_repository(&self, args: &Value, cwd: &Path) -> Result<String> {
        let root = args
            .get("path")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|p| crate::native::resolve_path(p, cwd))
            .unwrap_or_else(|| cwd.to_path_buf());
        let project = args.get("project").and_then(|v| v.as_str());
        let max_files = args
            .get("max_files")
            .and_then(|v| v.as_u64())
            .unwrap_or(5000) as usize;

        let mut engine = self.engine.lock().unwrap();
        let report = index_repository(&mut engine, &root, project, max_files)?;
        Ok(format_report(&report))
    }

    fn list_projects(&self) -> Result<String> {
        let engine = self.engine.lock().unwrap();
        let projects = engine.list_projects()?;
        if projects.is_empty() {
            return Ok(format!("No hay proyectos indexados.\n{}", no_project_hint()));
        }
        let mut out = String::from("Proyectos indexados:\n");
        for (name, root, indexed_at) in projects {
            let (nodes, edges, files) = engine.stats(&name).unwrap_or((0, 0, 0));
            out.push_str(&format!(
                "  {name} — {nodes} símbolos, {edges} relaciones, {files} ficheros\n    {root}\n    indexado: {indexed_at}\n"
            ));
        }
        Ok(out)
    }

    fn get_architecture(&self, args: &Value, cwd: &Path) -> Result<String> {
        let engine = self.engine.lock().unwrap();
        let project = self.resolve_project(&engine, args, cwd)?;
        let root = require_project(&engine, &project)?;
        architecture_summary(&engine, &project, &root)
    }

    fn search_graph(&self, args: &Value, cwd: &Path) -> Result<String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .context("search_graph requiere 'query'")?;
        let label = args.get("label").and_then(|v| v.as_str());
        let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize;

        let engine = self.engine.lock().unwrap();
        let project = self.resolve_project(&engine, args, cwd)?;
        let hits = engine.search(&project, query, label, limit)?;
        Ok(format_hits(&hits, limit))
    }

    fn get_code_snippet(&self, args: &Value, cwd: &Path) -> Result<String> {
        let qn = args
            .get("qualified_name")
            .and_then(|v| v.as_str())
            .context("get_code_snippet requiere 'qualified_name'")?;

        let engine = self.engine.lock().unwrap();
        let project = self.resolve_project(&engine, args, cwd)?;
        let root = require_project(&engine, &project)?;

        // Intento directo por qualified_name exacto.
        if let Some(body) = engine.read_symbol(&project, qn, &root)? {
            return Ok(body);
        }

        // Fallback: resolver por nombre corto via búsqueda, priorizando coincidencia exacta de símbolo.
        let hits = engine.search(&project, qn, None, 10)?;
        if hits.is_empty() {
            bail!(
                "No encontré '{qn}' en el grafo de '{project}'. Prueba `search_graph` con otros \
                 términos, o reindexa con `index_repository`."
            );
        }
        let non_file_hits: Vec<_> = hits.iter().filter(|h| h.label != "File").collect();
        let pool: Vec<_> = if non_file_hits.is_empty() {
            hits.iter().collect()
        } else {
            non_file_hits
        };
        let exact: Vec<_> = pool
            .iter()
            .copied()
            .filter(|h| h.name == qn || h.qualified_name == qn || h.qualified_name.ends_with(&format!("::{qn}")))
            .collect();
        let candidates = if !exact.is_empty() { exact } else { pool };

        if candidates.len() > 1 {
            let list: Vec<String> = candidates
                .iter()
                .map(|h| format!("  {} [{}] {}:{}", h.qualified_name, h.label, h.file_path, h.start_line))
                .collect();
            bail!(
                "'{qn}' es ambiguo, hay {} candidatos:\n{}\nPasa el qualified_name exacto.",
                candidates.len(),
                list.join("\n")
            );
        }
        let best = candidates[0];
        engine
            .read_symbol(&project, &best.qualified_name, &root)?
            .ok_or_else(|| anyhow::anyhow!("el símbolo existe en el grafo pero no se pudo leer"))
    }

    fn trace_path(&self, args: &Value, cwd: &Path) -> Result<String> {
        let name = args
            .get("function_name")
            .and_then(|v| v.as_str())
            .context("trace_path requiere 'function_name'")?;
        let direction = args
            .get("direction")
            .and_then(|v| v.as_str())
            .unwrap_or("both");
        let depth = args.get("depth").and_then(|v| v.as_u64()).unwrap_or(2) as usize;

        let engine = self.engine.lock().unwrap();
        let project = self.resolve_project(&engine, args, cwd)?;

        // Resolver el nombre corto al qualified_name real sin lecturas espurias en `/`.
        let qn = if engine.has_symbol(&project, name)? {
            name.to_string()
        } else {
            let hits = engine.search(&project, name, None, 10)?;
            let best = hits
                .iter()
                .find(|h| h.name == name && h.label != "File")
                .or_else(|| hits.iter().find(|h| h.label != "File"))
                .or_else(|| hits.first());
            match best {
                Some(h) => h.qualified_name.clone(),
                None => bail!(
                    "No encontré '{name}' en '{project}'. Usa `search_graph` para localizarlo."
                ),
            }
        };

        let mut out = format!("Traza de {qn} (profundidad {depth}):\n");
        if direction == "inbound" || direction == "both" {
            let callers = engine.callers(&project, &qn, depth)?;
            out.push_str(&format!("\nLlamado por ({}):\n", callers.len()));
            if callers.is_empty() {
                out.push_str("  (nadie)\n");
            }
            for (caller, via) in callers.iter().take(40) {
                out.push_str(&format!("  {caller}  ← {via}\n"));
            }
        }
        if direction == "outbound" || direction == "both" {
            let callees = engine.callees(&project, &qn, depth)?;
            out.push_str(&format!("\nLlama a ({}):\n", callees.len()));
            if callees.is_empty() {
                out.push_str("  (nada)\n");
            }
            for (callee, from) in callees.iter().take(40) {
                out.push_str(&format!("  {callee}  ← {from}\n"));
            }
        }
        Ok(out)
    }

    fn index_status(&self, args: &Value, cwd: &Path) -> Result<String> {
        let engine = self.engine.lock().unwrap();
        let project = self.resolve_project(&engine, args, cwd)?;
        let (nodes, edges, files) = engine.stats(&project)?;
        let root = require_project(&engine, &project)?;
        Ok(format!(
            "Proyecto '{project}'\n  símbolos: {nodes}\n  relaciones: {edges}\n  ficheros: {files}\n  raíz: {}",
            root.display()
        ))
    }

    /// Resuelve el proyecto: argumento explícito, o el del cwd, o el único indexado.
    fn resolve_project(
        &self,
        engine: &CodebaseEngine,
        args: &Value,
        cwd: &Path,
    ) -> Result<String> {
        let projects = engine.list_projects()?;
        if projects.is_empty() {
            bail!("{}", no_project_hint());
        }

        if let Some(p) = args.get("project").and_then(|v| v.as_str())
            && !p.trim().is_empty()
        {
            let trimmed = p.trim();
            if let Some((name, _, _)) = projects.iter().find(|(n, _, _)| n == trimmed) {
                return Ok(name.clone());
            }
            // Accept filesystem paths (including ~/ and subpaths) by matching the most specific indexed root.
            let candidate = crate::native::resolve_path(trimmed, cwd);
            let canon = candidate.canonicalize().unwrap_or_else(|_| candidate.to_path_buf());
            if let Some((name, _, _)) = projects
                .iter()
                .filter(|(_, root, _)| {
                    let r = Path::new(root);
                    canon.starts_with(r) || candidate.starts_with(r) || r == canon || r == candidate
                })
                .max_by_key(|(_, root, _)| root.len())
            {
                return Ok(name.clone());
            }
            let by_dir = project_name_for(&canon);
            if let Some((name, _, _)) = projects.iter().find(|(n, _, _)| n == &by_dir) {
                return Ok(name.clone());
            }
            let names: Vec<&str> = projects.iter().map(|(n, _, _)| n.as_str()).collect();
            bail!(
                "Proyecto '{}' no encontrado en el grafo. Indexados: {}.",
                trimmed,
                names.join(", ")
            );
        }

        // Most specific indexed root containing cwd (using Path component comparison).
        let canon_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
        if let Some((name, _, _)) = projects
            .iter()
            .filter(|(_, root, _)| {
                let r = Path::new(root);
                canon_cwd.starts_with(r) || cwd.starts_with(r)
            })
            .max_by_key(|(_, root, _)| root.len())
        {
            return Ok(name.clone());
        }

        // Coincidencia por nombre de directorio.
        let dir_name = project_name_for(cwd);
        if projects.iter().any(|(n, _, _)| n == &dir_name) {
            return Ok(dir_name);
        }

        // Si solo hay uno, es ese.
        if projects.len() == 1 {
            return Ok(projects[0].0.clone());
        }

        let names: Vec<&str> = projects.iter().map(|(n, _, _)| n.as_str()).collect();
        bail!(
            "No pude determinar el proyecto para {}. Indexados: {}. Pasa `project` explícito.",
            cwd.display(),
            names.join(", ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_repo(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kaede-cbt-{name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        dir
    }

    #[tokio::test]
    async fn index_search_and_snippet_roundtrip() {
        let dir = temp_repo("rt");
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn alpha() {\n    1\n}\n\npub fn beta() {\n    alpha();\n}\n",
        )
        .unwrap();

        let tools = CodebaseTools::in_memory().unwrap();

        let report = tools
            .call("index_repository", &json!({"path": dir.display().to_string()}), &dir)
            .await
            .unwrap();
        assert!(report.contains("Indexado"), "{report}");

        let hits = tools
            .call("search_graph", &json!({"query": "alpha"}), &dir)
            .await
            .unwrap();
        assert!(hits.contains("alpha"), "{hits}");

        let snippet = tools
            .call("get_code_snippet", &json!({"qualified_name": "alpha"}), &dir)
            .await
            .unwrap();
        assert!(snippet.contains("pub fn alpha"), "{snippet}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn trace_path_finds_callers() {
        let dir = temp_repo("trace");
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn helper() {}\n\npub fn caller() {\n    helper();\n}\n",
        )
        .unwrap();

        let tools = CodebaseTools::in_memory().unwrap();
        tools
            .call("index_repository", &json!({"path": dir.display().to_string()}), &dir)
            .await
            .unwrap();

        let trace = tools
            .call(
                "trace_path",
                &json!({"function_name": "helper", "direction": "inbound"}),
                &dir,
            )
            .await
            .unwrap();
        assert!(trace.contains("caller"), "{trace}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn list_projects_reports_empty_with_hint() {
        let tools = CodebaseTools::in_memory().unwrap();
        let out = tools.call("list_projects", &json!({}), Path::new("/tmp")).await.unwrap();
        assert!(out.contains("No hay proyectos indexados"));
        assert!(out.contains("index_repository"), "debe dar pista accionable");
    }

    #[tokio::test]
    async fn architecture_and_status_work() {
        let dir = temp_repo("arch2");
        std::fs::write(dir.join("src/a.rs"), "pub fn f() {}\npub struct S;\n").unwrap();
        let tools = CodebaseTools::in_memory().unwrap();
        tools
            .call("index_repository", &json!({"path": dir.display().to_string()}), &dir)
            .await
            .unwrap();

        let arch = tools.call("get_architecture", &json!({}), &dir).await.unwrap();
        assert!(arch.contains("Símbolos por tipo"), "{arch}");

        let status = tools.call("index_status", &json!({}), &dir).await.unwrap();
        assert!(status.contains("símbolos"), "{status}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn resolve_project_accepts_repo_path_and_subpath() {
        let dir = temp_repo("pathres");
        let sub = dir.join("src");
        std::fs::write(sub.join("lib.rs"), "pub fn path_hit() {}\n").unwrap();

        let tools = CodebaseTools::in_memory().unwrap();
        tools
            .call("index_repository", &json!({"path": dir.display().to_string()}), &dir)
            .await
            .unwrap();

        // Passing either the repo path or a subdirectory as `project` resolves to the project name.
        let hits = tools
            .call(
                "search_graph",
                &json!({"query": "path_hit", "project": sub.display().to_string()}),
                Path::new("/tmp"),
            )
            .await
            .unwrap();
        assert!(hits.contains("path_hit"), "{hits}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn dart_flutter_repo_without_git_indexes_and_resolves_cleanly() {
        let dir = std::env::temp_dir().join(format!("kaede-dart-repo-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("lib/pages")).unwrap();
        std::fs::write(dir.join("pubspec.yaml"), "name: sample_app\n").unwrap();
        std::fs::write(
            dir.join("lib/pages/episode_page.dart"),
            "class EpisodeState {\n  void _toggleControls() {\n    _pausePlayer();\n  }\n  Future<void> _pausePlayer() async {}\n}\n",
        )
        .unwrap();

        let tools = CodebaseTools::in_memory().unwrap();
        let report = tools
            .call("index_repository", &json!({"path": dir.display().to_string()}), Path::new("/tmp"))
            .await
            .unwrap();
        assert!(report.contains("Dart"), "{report}");

        let hits = tools
            .call("search_graph", &json!({"query": "_toggleControls", "project": dir.display().to_string()}), Path::new("/tmp"))
            .await
            .unwrap();
        assert!(hits.contains("_toggleControls"), "{hits}");

        let snippet = tools
            .call("get_code_snippet", &json!({"qualified_name": "_pausePlayer", "project": dir.display().to_string()}), Path::new("/tmp"))
            .await
            .unwrap();
        assert!(snippet.contains("_pausePlayer"), "{snippet}");

        let trace = tools
            .call("trace_path", &json!({"function_name": "_pausePlayer", "direction": "inbound", "project": dir.display().to_string()}), Path::new("/tmp"))
            .await
            .unwrap();
        assert!(trace.contains("_toggleControls"), "{trace}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_definitions_cover_all_native_names() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|(n, _, _)| *n).collect();
        for expected in NATIVE_CODEBASE_TOOLS {
            assert!(names.contains(expected), "falta la definicion de {expected}");
        }
        assert_eq!(defs.len(), NATIVE_CODEBASE_TOOLS.len());
    }

    #[test]
    fn is_native_codebase_tool_matches() {
        assert!(is_native_codebase_tool("search_graph"));
        assert!(is_native_codebase_tool("index_repository"));
        assert!(!is_native_codebase_tool("bash"));
        assert!(!is_native_codebase_tool("query_graph"));
    }
}
