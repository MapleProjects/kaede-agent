//! Motor de codebase nativo: indexado y consulta del grafo de símbolos.
//!
//! Sustituye a `codebase-memory-mcp` (binario Go de terceros, 270 MB) por una
//! implementación propia en Rust sobre SQLite con FTS5. El objetivo es que el
//! agente tenga el grafo de código disponible sin depender de un MCP externo,
//! sin configuración por parte del usuario y sin el coste de arrancar un
//! proceso aparte.
//!
//! Esquema (compatible en espíritu con el del MCP original para no perder
//! funcionalidad, pero simplificado):
//! - `projects`: un registro por repo indexado.
//! - `file_hashes`: sha256 por fichero, para indexado incremental.
//! - `nodes`: símbolos (Function, Method, Struct, Class, File, ...).
//! - `edges`: relaciones (CALLS, IMPORTS, DEFINES, ...).
//! - `nodes_fts`: índice FTS5 sobre nombre y qualified_name para búsqueda BM25.

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Etiquetas de nodo que se extraen del código.
pub const NODE_LABELS: &[&str] = &[
    "Function",
    "Method",
    "Struct",
    "Class",
    "Enum",
    "Interface",
    "Trait",
    "Module",
    "File",
    "Constant",
    "Type",
];

/// Un símbolo extraído de un fichero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Symbol {
    pub label: String,
    pub name: String,
    pub qualified_name: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    /// Firma o primera línea del cuerpo, para dar contexto sin leer el fichero.
    pub signature: String,
}

/// Una relación entre símbolos.
#[derive(Debug, Clone)]
pub struct Relation {
    pub source_qn: String,
    pub target_qn: String,
    pub kind: String,
}

/// Resultado de una búsqueda en el grafo.
#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub name: String,
    pub qualified_name: String,
    pub label: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub signature: String,
    pub score: f64,
}

/// Motor de indexado y consulta.
pub struct CodebaseEngine {
    conn: Connection,
}

impl CodebaseEngine {
    /// Abre (o crea) la base de datos del grafo.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let conn = Connection::open(path)
            .with_context(|| format!("no se pudo abrir el grafo en {}", path.display()))?;
        let engine = Self { conn };
        engine.init_schema()?;
        Ok(engine)
    }

    /// Abre en memoria (tests).
    pub fn open_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let engine = Self { conn };
        engine.init_schema()?;
        Ok(engine)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS projects (
                name TEXT PRIMARY KEY,
                root_path TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS file_hashes (
                project TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL DEFAULT 0,
                size INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (project, rel_path)
            );

            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project TEXT NOT NULL,
                label TEXT NOT NULL,
                name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                file_path TEXT NOT NULL DEFAULT '',
                start_line INTEGER NOT NULL DEFAULT 0,
                end_line INTEGER NOT NULL DEFAULT 0,
                signature TEXT NOT NULL DEFAULT '',
                UNIQUE(project, qualified_name)
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(project, label);
            CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(project, name);
            CREATE INDEX IF NOT EXISTS idx_nodes_file ON nodes(project, file_path);

            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project TEXT NOT NULL,
                source_qn TEXT NOT NULL,
                target_qn TEXT NOT NULL,
                kind TEXT NOT NULL,
                UNIQUE(project, source_qn, target_qn, kind)
            );
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(project, source_qn, kind);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(project, target_qn, kind);

            CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                qualified_name,
                name,
                signature,
                content='nodes',
                content_rowid='id',
                tokenize='unicode61'
            );
            "#,
        )?;
        Ok(())
    }

    /// Registra o actualiza un proyecto.
    pub fn upsert_project(&self, name: &str, root: &Path) -> Result<()> {
        self.conn.execute(
            "INSERT INTO projects(name, root_path, indexed_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET root_path=excluded.root_path, indexed_at=excluded.indexed_at",
            params![name, root.display().to_string(), now_rfc3339()],
        )?;
        Ok(())
    }

    /// Lista los proyectos indexados.
    pub fn list_projects(&self) -> Result<Vec<(String, String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT name, root_path, indexed_at FROM projects ORDER BY name")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Hash guardado de un fichero, para indexado incremental.
    pub fn file_hash(&self, project: &str, rel_path: &str) -> Result<Option<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT sha256 FROM file_hashes WHERE project=?1 AND rel_path=?2")?;
        let out = stmt
            .query_row(params![project, rel_path], |r| r.get::<_, String>(0))
            .optional()?;
        Ok(out)
    }

    /// Guarda el hash de un fichero.
    pub fn set_file_hash(
        &self,
        project: &str,
        rel_path: &str,
        sha: &str,
        mtime_ns: i64,
        size: i64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO file_hashes(project, rel_path, sha256, mtime_ns, size)
             VALUES (?1,?2,?3,?4,?5)
             ON CONFLICT(project, rel_path) DO UPDATE SET
                sha256=excluded.sha256, mtime_ns=excluded.mtime_ns, size=excluded.size",
            params![project, rel_path, sha, mtime_ns, size],
        )?;
        Ok(())
    }

    /// Reconstruye el índice FTS completo (tras purgas masivas).
    pub fn rebuild_fts(&self) -> Result<()> {
        self.conn
            .execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')", [])?;
        Ok(())
    }

    /// Lista los `file_path` distintos de un proyecto.
    ///
    /// Se usa para purgar del grafo los ficheros que ya no se recorren (borrados
    /// o excluidos por ser código vendored): el indexado incremental solo añade
    /// y actualiza, nunca quita.
    pub fn file_paths(&self, project: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT file_path FROM nodes WHERE project=?1 AND file_path<>''",
        )?;
        let rows = stmt.query_map(params![project], |r| r.get::<_, String>(0))?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Borra todos los nodos y aristas de un fichero (reindexado limpio).
    pub fn clear_file(&self, project: &str, rel_path: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM edges WHERE project=?1 AND source_qn IN
                (SELECT qualified_name FROM nodes WHERE project=?1 AND file_path=?2)",
            params![project, rel_path],
        )?;
        self.conn.execute(
            "DELETE FROM nodes WHERE project=?1 AND file_path=?2",
            params![project, rel_path],
        )?;
        Ok(())
    }

    /// Inserta símbolos y reconstruye el índice FTS de esos nodos.
    pub fn insert_symbols(&mut self, project: &str, symbols: &[Symbol]) -> Result<()> {
        let tx = self.conn.transaction()?;
        for s in symbols {
            tx.execute(
                "INSERT INTO nodes(project, label, name, qualified_name, file_path, start_line, end_line, signature)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
                 ON CONFLICT(project, qualified_name) DO UPDATE SET
                    label=excluded.label, name=excluded.name, file_path=excluded.file_path,
                    start_line=excluded.start_line, end_line=excluded.end_line,
                    signature=excluded.signature",
                params![
                    project,
                    s.label,
                    s.name,
                    s.qualified_name,
                    s.file_path,
                    s.start_line as i64,
                    s.end_line as i64,
                    s.signature
                ],
            )?;
        }
        tx.commit()?;
        // Reconstruir FTS es barato para un fichero y evita desincronización.
        self.conn
            .execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')", [])?;
        Ok(())
    }

    /// Inserta relaciones.
    pub fn insert_relations(&mut self, project: &str, rels: &[Relation]) -> Result<()> {
        let tx = self.conn.transaction()?;
        for r in rels {
            tx.execute(
                "INSERT OR IGNORE INTO edges(project, source_qn, target_qn, kind)
                 VALUES (?1,?2,?3,?4)",
                params![project, r.source_qn, r.target_qn, r.kind],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Búsqueda BM25 sobre el grafo.
    ///
    /// Acepta lenguaje natural: los tokens se combinan con OR y se ordenan por
    /// relevancia. `label` filtra por tipo de símbolo.
    pub fn search(
        &self,
        project: &str,
        query: &str,
        label: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let fts_query = build_fts_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }
        // AND-first: a multi-term query ("workflow preflight directive") should prefer symbols
        // that contain ALL terms. Only when nothing matches do we relax to OR, so a single
        // common word cannot flood the result list with unrelated symbols.
        let and_query = build_fts_query_and(query);
        if !and_query.is_empty() && and_query != fts_query {
            let strict = self.search_with_fts(project, &and_query, label, limit)?;
            if !strict.is_empty() {
                return Ok(strict);
            }
        }
        self.search_with_fts(project, &fts_query, label, limit)
    }

    fn search_with_fts(
        &self,
        project: &str,
        fts_query: &str,
        label: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let limit = limit.max(1) as i64;

        let sql = if label.is_some() {
            "SELECT n.name, n.qualified_name, n.label, n.file_path, n.start_line, n.end_line,
                    n.signature, bm25(nodes_fts) AS score
             FROM nodes_fts
             JOIN nodes n ON n.id = nodes_fts.rowid
             WHERE nodes_fts MATCH ?1 AND n.project = ?2 AND n.label = ?3
             ORDER BY score LIMIT ?4"
        } else {
            "SELECT n.name, n.qualified_name, n.label, n.file_path, n.start_line, n.end_line,
                    n.signature, bm25(nodes_fts) AS score
             FROM nodes_fts
             JOIN nodes n ON n.id = nodes_fts.rowid
             WHERE nodes_fts MATCH ?1 AND n.project = ?2
             ORDER BY score LIMIT ?3"
        };

        let mut stmt = self.conn.prepare(sql)?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<SearchHit> {
            Ok(SearchHit {
                name: r.get(0)?,
                qualified_name: r.get(1)?,
                label: r.get(2)?,
                file_path: r.get(3)?,
                start_line: r.get::<_, i64>(4)? as usize,
                end_line: r.get::<_, i64>(5)? as usize,
                signature: r.get(6)?,
                score: r.get(7)?,
            })
        };

        let rows: Vec<SearchHit> = if let Some(lbl) = label {
            stmt.query_map(params![fts_query, project, lbl, limit], map_row)?
                .filter_map(|r| r.ok())
                .collect()
        } else {
            stmt.query_map(params![fts_query, project, limit], map_row)?
                .filter_map(|r| r.ok())
                .collect()
        };
        Ok(rows)
    }

    /// Comprueba si un `qualified_name` existe en el proyecto sin tocar disco.
    pub fn has_symbol(&self, project: &str, qualified_name: &str) -> Result<bool> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM nodes WHERE project=?1 AND qualified_name=?2 LIMIT 1",
                params![project, qualified_name],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Lee el cuerpo de un símbolo desde el fichero real.
    ///
    /// `max_lines` recorta el cuerpo con un aviso explícito en vez de volcar
    /// un símbolo de 800 líneas entero al contexto.
    pub fn read_symbol(
        &self,
        project: &str,
        qualified_name: &str,
        root: &Path,
    ) -> Result<Option<String>> {
        self.read_symbol_bounded(project, qualified_name, root, None)
    }

    /// Igual que `read_symbol`, con tope opcional de líneas del cuerpo.
    pub fn read_symbol_bounded(
        &self,
        project: &str,
        qualified_name: &str,
        root: &Path,
        max_lines: Option<usize>,
    ) -> Result<Option<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT file_path, start_line, end_line, signature, label
             FROM nodes WHERE project=?1 AND qualified_name=?2",
        )?;
        let row = stmt
            .query_row(params![project, qualified_name], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)? as usize,
                    r.get::<_, i64>(2)? as usize,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })
            .optional()?;

        let Some((file_path, start, end, signature, label)) = row else {
            return Ok(None);
        };
        let abs = root.join(&file_path);
        let content = std::fs::read_to_string(&abs).unwrap_or_default();
        let lines: Vec<&str> = content.lines().collect();
        let from = start.saturating_sub(1).min(lines.len());
        let to = end.min(lines.len()).max(from);
        let mut body = lines[from..to].join("\n");
        let mut truncated = false;
        if let Some(max) = max_lines
            && max > 0
            && to.saturating_sub(from) > max
        {
            body = lines[from..from + max].join("\n");
            truncated = true;
        }

        let mut out = format!(
            "// {label} {qualified_name}\n// {file_path}:{start}-{end}\n// {signature}\n\n{body}"
        );
        if truncated {
            let max = max_lines.unwrap_or(0);
            out.push_str(&format!(
                "\n\n[truncado a {max} de {} líneas; usa `start_line`/`end_line` o `max_lines` para el resto]",
                to.saturating_sub(from)
            ));
        }
        Ok(Some(out))
    }

    /// Quién llama a un símbolo (inbound CALLS).
    pub fn callers(&self, project: &str, qn: &str, depth: usize) -> Result<Vec<(String, String)>> {
        self.walk_edges(project, qn, depth, "CALLS", true)
    }

    /// A quién llama un símbolo (outbound CALLS).
    pub fn callees(&self, project: &str, qn: &str, depth: usize) -> Result<Vec<(String, String)>> {
        self.walk_edges(project, qn, depth, "CALLS", false)
    }

    fn walk_edges(
        &self,
        project: &str,
        start: &str,
        depth: usize,
        kind: &str,
        inbound: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut frontier = vec![start.to_string()];
        let mut out = Vec::new();
        seen.insert(start.to_string());

        for _ in 0..depth.max(1) {
            let mut next = Vec::new();
            for qn in &frontier {
                let sql = if inbound {
                    "SELECT source_qn FROM edges WHERE project=?1 AND target_qn=?2 AND kind=?3"
                } else {
                    "SELECT target_qn FROM edges WHERE project=?1 AND source_qn=?2 AND kind=?3"
                };
                let mut stmt = self.conn.prepare(sql)?;
                let rows = stmt.query_map(params![project, qn, kind], |r| r.get::<_, String>(0))?;
                for r in rows.flatten() {
                    if seen.insert(r.clone()) {
                        out.push((r.clone(), qn.clone()));
                        next.push(r);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        Ok(out)
    }

    /// Estadísticas del proyecto.
    pub fn stats(&self, project: &str) -> Result<(usize, usize, usize)> {
        let nodes: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM nodes WHERE project=?1",
            params![project],
            |r| r.get(0),
        )?;
        let edges: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM edges WHERE project=?1",
            params![project],
            |r| r.get(0),
        )?;
        let files: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT file_path) FROM nodes WHERE project=?1 AND file_path<>''",
            params![project],
            |r| r.get(0),
        )?;
        Ok((nodes as usize, edges as usize, files as usize))
    }

    /// Borra un proyecto completo.
    pub fn delete_project(&self, project: &str) -> Result<bool> {
        let existed: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM projects WHERE name=?1",
                params![project],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !existed {
            return Ok(false);
        }
        self.conn
            .execute("DELETE FROM edges WHERE project=?1", params![project])?;
        self.conn
            .execute("DELETE FROM nodes WHERE project=?1", params![project])?;
        self.conn
            .execute("DELETE FROM file_hashes WHERE project=?1", params![project])?;
        self.conn
            .execute("DELETE FROM projects WHERE name=?1", params![project])?;
        self.conn
            .execute("INSERT INTO nodes_fts(nodes_fts) VALUES('rebuild')", [])?;
        Ok(true)
    }

    /// Conteo de símbolos por etiqueta.
    pub fn label_counts(&self, project: &str) -> Result<Vec<(String, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT label, COUNT(*) c FROM nodes WHERE project=?1 GROUP BY label ORDER BY c DESC",
        )?;
        let rows = stmt.query_map(params![project], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Ficheros con más símbolos (hotspots estructurales).
    pub fn file_hotspots(&self, project: &str, limit: usize) -> Result<Vec<(String, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT file_path, COUNT(*) c FROM nodes
             WHERE project=?1 AND file_path<>'' AND label<>'File'
             GROUP BY file_path ORDER BY c DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![project, limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Conteo de relaciones por tipo.
    pub fn relation_counts(&self, project: &str) -> Result<Vec<(String, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT kind, COUNT(*) c FROM edges WHERE project=?1 GROUP BY kind ORDER BY c DESC",
        )?;
        let rows = stmt.query_map(params![project], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Busca un símbolo por nombre exacto en TODOS los proyectos indexados.
    ///
    /// Devuelve `(proyecto, hit)`. Sirve para resolver un nombre corto sin
    /// tener que adivinar en qué repo vive, y sin leer un solo fichero.
    pub fn find_symbol_any_project(&self, name: &str, limit: usize) -> Result<Vec<(String, SearchHit)>> {
        let mut stmt = self.conn.prepare(
            "SELECT project, name, qualified_name, label, file_path, start_line, end_line, signature
             FROM nodes WHERE name=?1 AND label<>'File' ORDER BY project, file_path, start_line LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![name, limit.max(1) as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                SearchHit {
                    name: r.get(1)?,
                    qualified_name: r.get(2)?,
                    label: r.get(3)?,
                    file_path: r.get(4)?,
                    start_line: r.get::<_, i64>(5)? as usize,
                    end_line: r.get::<_, i64>(6)? as usize,
                    signature: r.get(7)?,
                    score: 0.0,
                },
            ))
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Nodos de un fichero concreto.
    pub fn file_symbols(&self, project: &str, rel_path: &str) -> Result<Vec<SearchHit>> {
        let mut stmt = self.conn.prepare(
            "SELECT name, qualified_name, label, file_path, start_line, end_line, signature
             FROM nodes WHERE project=?1 AND file_path=?2 ORDER BY start_line",
        )?;
        let rows = stmt.query_map(params![project, rel_path], |r| {
            Ok(SearchHit {
                name: r.get(0)?,
                qualified_name: r.get(1)?,
                label: r.get(2)?,
                file_path: r.get(3)?,
                start_line: r.get::<_, i64>(4)? as usize,
                end_line: r.get::<_, i64>(5)? as usize,
                signature: r.get(6)?,
                score: 0.0,
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    /// Nodos de un fichero concreto, resolviendo el path relativo por sufijo.
    ///
    /// Acepta `src/lib.rs`, `lib.rs` o una ruta absoluta: se compara contra el
    /// `file_path` guardado (relativo a la raíz del proyecto) y se queda con la
    /// coincidencia más específica. Evita que el agente tenga que adivinar el
    /// prefijo exacto antes de pedir el outline.
    pub fn file_symbols_by_path(&self, project: &str, path: &str) -> Result<Vec<SearchHit>> {
        let direct = self.file_symbols(project, path)?;
        if !direct.is_empty() {
            return Ok(direct);
        }
        let needle = path.trim_start_matches("./").trim_start_matches('/');
        let mut stmt = self.conn.prepare(
            "SELECT name, qualified_name, label, file_path, start_line, end_line, signature
             FROM nodes WHERE project=?1 AND (file_path LIKE '%' || ?2 OR file_path = ?3)
             ORDER BY start_line",
        )?;
        let rows = stmt.query_map(params![project, needle, needle], |r| {
            Ok(SearchHit {
                name: r.get(0)?,
                qualified_name: r.get(1)?,
                label: r.get(2)?,
                file_path: r.get(3)?,
                start_line: r.get::<_, i64>(4)? as usize,
                end_line: r.get::<_, i64>(5)? as usize,
                signature: r.get(6)?,
                score: 0.0,
            })
        })?;
        let mut hits: Vec<SearchHit> = rows.filter_map(|r| r.ok()).collect();
        // Quedarse solo con el fichero cuyo sufijo coincide de verdad.
        let suffix = format!("/{needle}");
        hits.retain(|h| h.file_path == needle || h.file_path.ends_with(&suffix));
        Ok(hits)
    }
}

/// Convierte una consulta libre en sintaxis FTS5 segura.
///
/// Los tokens se citan para que caracteres como `(`, `*` o `:` no rompan el
/// parser de FTS5, y se unen con OR para que una consulta en lenguaje natural
/// ("update settings") encuentre nodos que contengan cualquiera de las palabras.
fn build_fts_query(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    tokens.join(" OR ")
}

/// Same tokens joined with AND: used first so multi-term queries prefer symbols that
/// contain every term, falling back to OR only when nothing matches.
fn build_fts_query_and(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    tokens.join(" AND ")
}

fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Deriva el nombre de proyecto a partir de la ruta raíz.
pub fn project_name_for(root: &Path) -> String {
    root.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "project".to_string())
}

/// Ruta por defecto del grafo.
pub fn default_graph_path() -> PathBuf {
    let base = std::env::var("XDG_DATA_HOME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
            PathBuf::from(home).join(".local/share")
        });
    base.join("kaede-agent/codebase.db")
}

/// Extensiones de fichero que se indexan.
pub fn is_indexable(path: &Path) -> bool {
    const EXTS: &[&str] = &[
        "rs", "go", "py", "dart", "js", "jsx", "ts", "tsx", "java", "kt", "kts", "c", "h", "cc",
        "cpp", "hpp", "cs", "rb", "php", "swift", "m", "mm", "scala", "zig", "lua", "sql",
        "proto", "vue", "svelte", "sh", "bash", "zsh", "toml", "yaml", "yml", "json", "md",
    ];
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Directorios que nunca se indexan.
pub fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "node_modules"
            | "target"
            | "dist"
            | "build"
            | ".dart_tool"
            | ".fvm"
            | ".pub-cache"
            | ".symlinks"
            | "Pods"
            | "ephemeral"
            | ".build"
            | "coverage"
            | ".venv"
            | "venv"
            | "__pycache__"
            | ".next"
            | ".cache"
            | "vendor"
            | ".gradle"
            | ".idea"
            | ".vscode"
    )
}

/// Directorios de código de terceros: no son el proyecto.
///
/// Se excluyen del grafo por defecto porque en un repo real suponen la mayor
/// parte de los símbolos (en Mapleblox, 20.256 de 27.687 = 73%) y contaminan
/// cualquier búsqueda. `index_repository(include_vendored=true)` los incluye
/// cuando de verdad se quiere analizar la dependencia.
pub fn is_vendored_dir(name: &str) -> bool {
    matches!(
        name,
        "third_party"
            | "third-party"
            | "3rdparty"
            | "_deps"
            | "external"
            | "extern"
            | "subprojects"
            | "deps"
            | "vendor"
            | "vendored"
    ) || name.starts_with("build-")
        || name.starts_with("cmake-build-")
}

/// Calcula el sha256 de un fichero en streaming (memoria constante).
pub fn file_sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Mapa de extensiones a lenguaje, para el resumen de arquitectura.
pub fn language_of(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("rs") => "Rust",
        Some("go") => "Go",
        Some("py") => "Python",
        Some("dart") => "Dart",
        Some("js") | Some("jsx") => "JavaScript",
        Some("ts") | Some("tsx") => "TypeScript",
        Some("java") => "Java",
        Some("kt") | Some("kts") => "Kotlin",
        Some("c") | Some("h") => "C",
        Some("cc") | Some("cpp") | Some("hpp") => "C++",
        Some("cs") => "C#",
        Some("rb") => "Ruby",
        Some("php") => "PHP",
        Some("swift") => "Swift",
        Some("zig") => "Zig",
        Some("proto") => "Protobuf",
        Some("vue") => "Vue",
        Some("svelte") => "Svelte",
        Some("sh") | Some("bash") | Some("zsh") => "Shell",
        Some("lua") => "Lua",
        Some("sql") => "SQL",
        Some("toml") => "TOML",
        Some("yaml") | Some("yml") => "YAML",
        Some("json") => "JSON",
        Some("md") => "Markdown",
        _ => "Other",
    }
}

/// Agrupa ficheros por lenguaje.
pub fn language_breakdown(files: &[PathBuf]) -> HashMap<&'static str, usize> {
    let mut out: HashMap<&'static str, usize> = HashMap::new();
    for f in files {
        *out.entry(language_of(f)).or_insert(0) += 1;
    }
    out
}

/// Valida que una ruta sea un repo indexable (no `/`, no `$HOME`, no `/tmp`).
pub fn is_safe_repo_root(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let s = path.to_string_lossy();
    if s == "/" || s == "/tmp" || s == "/home" {
        return false;
    }
    if let Ok(home) = std::env::var("HOME")
        && s == home
    {
        return false;
    }
    // Debe tener algún marcador de proyecto.
    let has_marker = [
        "Cargo.toml",
        "package.json",
        "pubspec.yaml",
        "go.mod",
        "pyproject.toml",
        "setup.py",
        "CMakeLists.txt",
        "Makefile",
        "build.gradle",
        "build.gradle.kts",
        "pom.xml",
        "deno.json",
        "Package.swift",
        ".git",
    ]
    .iter()
    .any(|m| path.join(m).exists());
    if has_marker {
        return true;
    }

    // Sin manifiesto: se acepta si el propio directorio contiene fuentes
    // indexables (carpetas de scripts sueltos, que antes se rechazaban). Se
    // exige que estén en el primer nivel para no aceptar un directorio padre
    // como ~/Proyectos, que solo tiene subdirectorios.
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .filter(|e| is_indexable(&e.path()))
        .take(1)
        .count()
        > 0
}

/// Error accionable cuando no hay proyecto indexado.
pub fn no_project_hint() -> &'static str {
    "No hay proyecto indexado. Llama a `index_repository` con la ruta del repo \
     (o sin argumentos para usar el cwd de la sesión) y reintenta."
}

/// Error accionable cuando el proyecto no existe.
pub fn unknown_project_hint(name: &str) -> String {
    format!(
        "El proyecto '{name}' no está indexado. Usa `list_projects` para ver los \
         disponibles, o `index_repository` para indexarlo."
    )
}

/// Comprueba que el proyecto existe y devuelve su raíz.
pub fn require_project(engine: &CodebaseEngine, name: &str) -> Result<PathBuf> {
    let projects = engine.list_projects()?;
    for (pname, root, _) in &projects {
        if pname == name {
            return Ok(PathBuf::from(root));
        }
    }
    bail!("{}", unknown_project_hint(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym(label: &str, name: &str, qn: &str, file: &str, line: usize) -> Symbol {
        Symbol {
            label: label.to_string(),
            name: name.to_string(),
            qualified_name: qn.to_string(),
            file_path: file.to_string(),
            start_line: line,
            end_line: line + 10,
            signature: format!("fn {name}()"),
        }
    }

    #[test]
    fn fts_query_quotes_tokens_and_joins_with_or() {
        assert_eq!(build_fts_query("update settings"), "\"update\" OR \"settings\"");
        // Caracteres peligrosos para FTS5 no rompen el parser.
        assert_eq!(build_fts_query("foo(bar)*"), "\"foo\" OR \"bar\"");
        assert_eq!(build_fts_query(""), "");
        assert_eq!(build_fts_query("   "), "");
    }

    #[test]
    fn index_and_search_roundtrip() {
        let mut e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("demo", Path::new("/tmp/demo")).unwrap();
        e.insert_symbols(
            "demo",
            &[
                sym("Function", "update_settings", "demo::update_settings", "src/a.rs", 10),
                sym("Function", "render_ui", "demo::render_ui", "src/b.rs", 20),
                sym("Struct", "Settings", "demo::Settings", "src/a.rs", 1),
            ],
        )
        .unwrap();

        let hits = e.search("demo", "update settings", None, 10).unwrap();
        assert!(!hits.is_empty(), "la busqueda no devolvio nada");
        assert!(
            hits.iter().any(|h| h.name == "update_settings"),
            "no encontro update_settings: {hits:?}"
        );

        // Filtro por label.
        let structs = e.search("demo", "settings", Some("Struct"), 10).unwrap();
        assert!(structs.iter().all(|h| h.label == "Struct"));
    }

    #[test]
    fn search_prefers_all_terms_and_falls_back_to_any_term() {
        let mut e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("p", Path::new("/tmp/p")).unwrap();
        e.insert_symbols(
            "p",
            &[
                sym("Function", "workflow_gate", "p::workflow_gate", "gate.rs", 1),
                sym("Function", "workflow_save", "p::workflow_save", "save.rs", 1),
                sym("Function", "gate_open", "p::gate_open", "gate.rs", 20),
            ],
        )
        .unwrap();

        // Both terms present -> AND wins, only the symbol containing both is returned.
        let both = e.search("p", "workflow gate", None, 10).unwrap();
        assert_eq!(both.len(), 1, "{both:?}");
        assert_eq!(both[0].name, "workflow_gate");

        // No symbol has both terms -> falls back to OR and still finds candidates.
        let fallback = e.search("p", "workflow nonexistentterm", None, 10).unwrap();
        assert!(!fallback.is_empty(), "OR fallback must still return workflow symbols");
        assert!(fallback.iter().all(|h| h.name.starts_with("workflow")));
    }

    #[test]
    fn search_is_scoped_per_project() {
        let mut e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("a", Path::new("/tmp/a")).unwrap();
        e.upsert_project("b", Path::new("/tmp/b")).unwrap();
        e.insert_symbols("a", &[sym("Function", "alpha", "a::alpha", "x.rs", 1)])
            .unwrap();
        e.insert_symbols("b", &[sym("Function", "beta", "b::beta", "y.rs", 1)])
            .unwrap();

        let hits_a = e.search("a", "alpha", None, 10).unwrap();
        assert_eq!(hits_a.len(), 1);
        assert_eq!(hits_a[0].name, "alpha");
        // beta no debe aparecer en el proyecto a.
        assert!(e.search("a", "beta", None, 10).unwrap().is_empty());
    }

    #[test]
    fn callers_and_callees_walk_edges() {
        let mut e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("p", Path::new("/tmp/p")).unwrap();
        e.insert_symbols(
            "p",
            &[
                sym("Function", "a", "p::a", "f.rs", 1),
                sym("Function", "b", "p::b", "f.rs", 10),
                sym("Function", "c", "p::c", "f.rs", 20),
            ],
        )
        .unwrap();
        e.insert_relations(
            "p",
            &[
                Relation {
                    source_qn: "p::a".into(),
                    target_qn: "p::b".into(),
                    kind: "CALLS".into(),
                },
                Relation {
                    source_qn: "p::b".into(),
                    target_qn: "p::c".into(),
                    kind: "CALLS".into(),
                },
            ],
        )
        .unwrap();

        // a llama a b, b llama a c.
        let callees = e.callees("p", "p::a", 2).unwrap();
        let names: Vec<&str> = callees.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"p::b"));
        assert!(names.contains(&"p::c"), "no llego a profundidad 2: {names:?}");

        // c es llamado por b, y transitivamente por a.
        let callers = e.callers("p", "p::c", 2).unwrap();
        let cnames: Vec<&str> = callers.iter().map(|(n, _)| n.as_str()).collect();
        assert!(cnames.contains(&"p::b"));
        assert!(cnames.contains(&"p::a"));
    }

    #[test]
    fn stats_and_delete_project() {
        let mut e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("p", Path::new("/tmp/p")).unwrap();
        e.insert_symbols("p", &[sym("Function", "f", "p::f", "a.rs", 1)])
            .unwrap();
        let (nodes, _edges, files) = e.stats("p").unwrap();
        assert_eq!(nodes, 1);
        assert_eq!(files, 1);

        assert!(e.delete_project("p").unwrap());
        assert!(!e.delete_project("p").unwrap(), "borrar dos veces debe dar false");
        assert!(e.list_projects().unwrap().is_empty());
    }

    #[test]
    fn file_hash_tracks_incremental_indexing() {
        let e = CodebaseEngine::open_memory().unwrap();
        e.upsert_project("p", Path::new("/tmp/p")).unwrap();
        assert!(e.file_hash("p", "a.rs").unwrap().is_none());
        e.set_file_hash("p", "a.rs", "abc123", 1, 100).unwrap();
        assert_eq!(e.file_hash("p", "a.rs").unwrap().as_deref(), Some("abc123"));
        // Actualizar el hash.
        e.set_file_hash("p", "a.rs", "def456", 2, 200).unwrap();
        assert_eq!(e.file_hash("p", "a.rs").unwrap().as_deref(), Some("def456"));
    }

    #[test]
    fn indexable_extensions_and_ignored_dirs() {
        assert!(is_indexable(Path::new("a.rs")));
        assert!(is_indexable(Path::new("a.py")));
        assert!(!is_indexable(Path::new("a.png")));
        assert!(!is_indexable(Path::new("Makefile")));
        assert!(is_ignored_dir("target"));
        assert!(is_ignored_dir("node_modules"));
        assert!(!is_ignored_dir("src"));
    }

    #[test]
    fn language_detection() {
        assert_eq!(language_of(Path::new("a.rs")), "Rust");
        assert_eq!(language_of(Path::new("a.go")), "Go");
        assert_eq!(language_of(Path::new("a.unknownext")), "Other");
    }

    #[test]
    fn safe_repo_root_rejects_home_and_root() {
        assert!(!is_safe_repo_root(Path::new("/")));
        assert!(!is_safe_repo_root(Path::new("/tmp")));
        if let Ok(home) = std::env::var("HOME") {
            assert!(!is_safe_repo_root(Path::new(&home)));
        }
    }

    #[test]
    fn safe_repo_root_accepts_a_folder_of_loose_sources() {
        // Un directorio sin manifiesto pero con fuentes en el primer nivel debe
        // poder indexarse (scripts sueltos), mientras que un directorio padre
        // que solo contiene subdirectorios sigue rechazandose.
        let dir = std::env::temp_dir().join(format!("kaede-loose-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("script.py"), "def f():\n    pass\n").unwrap();
        assert!(is_safe_repo_root(&dir), "deberia aceptar carpeta con fuentes");

        let parent = std::env::temp_dir().join(format!("kaede-parent-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(parent.join("sub")).unwrap();
        assert!(!is_safe_repo_root(&parent), "un padre de solo subdirectorios no");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&parent);
    }
}
