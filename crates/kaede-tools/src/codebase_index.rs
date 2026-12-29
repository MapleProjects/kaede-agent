//! Indexado de repositorios: recorrido, extracción e inserción en el grafo.
//!
//! Indexado incremental: se compara el sha256 de cada fichero con el guardado
//! y solo se reprocesan los que cambiaron. Un repo de 40 ficheros se indexa en
//! menos de un segundo; uno de 500 en unos pocos segundos.

use crate::codebase_engine::{
    CodebaseEngine, Symbol, file_sha256, is_ignored_dir, is_indexable, is_safe_repo_root,
    is_vendored_dir, language_breakdown, project_name_for,
};
use crate::codebase_extract;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// Resumen de una operación de indexado.
#[derive(Debug, Clone, serde::Serialize)]
pub struct IndexReport {
    pub project: String,
    pub root: String,
    pub files_scanned: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
    pub files_pruned: usize,
    pub symbols: usize,
    pub relations: usize,
    pub elapsed_ms: u128,
    pub languages: Vec<(String, usize)>,
}

/// Recorre un repo y devuelve los ficheros indexables.
///
/// `include_vendored` decide si se entra en `third_party/`, `_deps/`,
/// `build-*`, etc. Por defecto no: ese código no es el proyecto y en repos
/// reales supone la mayor parte del grafo.
pub fn collect_files(root: &Path, max_files: usize) -> Vec<PathBuf> {
    collect_files_with(root, max_files, false)
}

/// Igual que `collect_files`, con control explícito del código vendored.
pub fn collect_files_with(root: &Path, max_files: usize, include_vendored: bool) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        if out.len() >= max_files {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !is_ignored_dir(&name)
                    && !name.starts_with('.')
                    && (include_vendored || !is_vendored_dir(&name))
                {
                    stack.push(path);
                }
            } else if ft.is_file() && is_indexable(&path) {
                out.push(path);
                if out.len() >= max_files {
                    break;
                }
            }
        }
    }
    out.sort();
    out
}

/// Indexa un repositorio completo (o incremental si ya existía).
pub fn index_repository(
    engine: &mut CodebaseEngine,
    root: &Path,
    project_override: Option<&str>,
    max_files: usize,
) -> Result<IndexReport> {
    index_repository_with(engine, root, project_override, max_files, false)
}

/// Igual que `index_repository`, con control del código vendored.
pub fn index_repository_with(
    engine: &mut CodebaseEngine,
    root: &Path,
    project_override: Option<&str>,
    max_files: usize,
    include_vendored: bool,
) -> Result<IndexReport> {
    let started = std::time::Instant::now();
    let root = root
        .canonicalize()
        .with_context(|| format!("ruta inexistente: {}", root.display()))?;

    if !is_safe_repo_root(&root) {
        bail!(
            "{} no parece un repositorio indexable (sin Cargo.toml/package.json/go.mod/.git, \
             o es una ruta del sistema). Pasa la ruta de un proyecto concreto.",
            root.display()
        );
    }

    let project = project_override
        .map(|s| s.to_string())
        .unwrap_or_else(|| project_name_for(&root));

    engine.upsert_project(&project, &root)?;

    let files = collect_files_with(&root, max_files, include_vendored);
    let files_scanned = files.len();
    let mut files_indexed = 0usize;
    let mut files_skipped = 0usize;
    let mut total_symbols = 0usize;
    let mut total_relations = 0usize;

    for abs in &files {
        let rel = abs
            .strip_prefix(&root)
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| abs.to_string_lossy().to_string());

        let Ok(meta) = std::fs::metadata(abs) else {
            continue;
        };
        // Ficheros enormes (minificados, generados) no se leen ni se hashean.
        if !meta.is_file() || meta.len() > 2_000_000 {
            files_skipped += 1;
            continue;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        let size = meta.len() as i64;

        let sha = match file_sha256(abs) {
            Ok(s) => s,
            Err(_) => continue,
        };

        // Indexado incremental: si el hash no cambió, no se reprocesa.
        if let Ok(Some(prev)) = engine.file_hash(&project, &rel)
            && prev == sha
        {
            files_skipped += 1;
            continue;
        }

        let Ok(content) = crate::native::read_text_bounded(abs, 2_000_000) else {
            files_skipped += 1;
            continue;
        };

        let (symbols, relations) = codebase_extract::extract(abs, &rel, &content);
        engine.clear_file(&project, &rel)?;
        engine.insert_symbols(&project, &symbols)?;
        engine.insert_relations(&project, &relations)?;
        engine.set_file_hash(&project, &rel, &sha, mtime_ns, size)?;

        total_symbols += symbols.len();
        total_relations += relations.len();
        files_indexed += 1;
    }

    let mut languages: Vec<(String, usize)> = language_breakdown(&files)
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    languages.sort_by(|a, b| b.1.cmp(&a.1));

    // Purga: el indexado incremental solo añade y actualiza, así que un fichero
    // borrado o que deja de recorrerse (p.ej. al excluir código vendored) se
    // quedaría en el grafo para siempre. Se comparan los ficheros vistos ahora
    // con los que el grafo tiene y se borran los que ya no están.
    let seen: std::collections::HashSet<String> = files
        .iter()
        .filter_map(|abs| {
            abs.strip_prefix(&root)
                .ok()
                .map(|p| p.to_string_lossy().to_string())
        })
        .collect();
    let mut files_pruned = 0usize;
    for rel in engine.file_paths(&project)? {
        if !seen.contains(&rel) {
            engine.clear_file(&project, &rel)?;
            files_pruned += 1;
        }
    }
    if files_pruned > 0 {
        engine.rebuild_fts()?;
    }

    Ok(IndexReport {
        project,
        root: root.display().to_string(),
        files_scanned,
        files_indexed,
        files_skipped,
        files_pruned,
        symbols: total_symbols,
        relations: total_relations,
        elapsed_ms: started.elapsed().as_millis(),
        languages,
    })
}

/// Formatea el reporte de indexado para el modelo (compacto, sin ruido).
pub fn format_report(r: &IndexReport) -> String {
    let langs: Vec<String> = r
        .languages
        .iter()
        .take(6)
        .map(|(l, n)| format!("{l} {n}"))
        .collect();
    format!(
        "Indexado '{project}' en {ms}ms\n\
         Ficheros: {scanned} escaneados, {indexed} indexados, {skipped} sin cambios, {pruned} purgados\n\
         Grafo: {symbols} símbolos, {relations} relaciones\n\
         Lenguajes: {langs}\n\
         Raíz: {root}",
        project = r.project,
        ms = r.elapsed_ms,
        scanned = r.files_scanned,
        indexed = r.files_indexed,
        skipped = r.files_skipped,
        pruned = r.files_pruned,
        symbols = r.symbols,
        relations = r.relations,
        langs = if langs.is_empty() {
            "(ninguno)".to_string()
        } else {
            langs.join(", ")
        },
        root = r.root,
    )
}

/// Resumen de arquitectura: lenguajes, conteo por label y ficheros más densos.
pub fn architecture_summary(
    engine: &CodebaseEngine,
    project: &str,
    root: &Path,
) -> Result<String> {
    let (nodes, edges, files) = engine.stats(project)?;
    let mut out = String::new();
    out.push_str(&format!(
        "Proyecto '{project}' — {nodes} símbolos, {edges} relaciones, {files} ficheros\n\
         Raíz: {}\n\n",
        root.display()
    ));

    // Conteo por label.
    let labels = engine.label_counts(project)?;
    if !labels.is_empty() {
        out.push_str("Símbolos por tipo:\n");
        for (label, count) in labels.iter().take(10) {
            out.push_str(&format!("  {label}: {count}\n"));
        }
        out.push('\n');
    }

    // Ficheros con más símbolos (los "hotspots" estructurales).
    let hotspots = engine.file_hotspots(project, 8)?;
    if !hotspots.is_empty() {
        out.push_str("Ficheros con más símbolos:\n");
        for (file, count) in hotspots {
            out.push_str(&format!("  {file} ({count})\n"));
        }
        out.push('\n');
    }

    // Tipos de relación.
    let rels = engine.relation_counts(project)?;
    if !rels.is_empty() {
        out.push_str("Relaciones:\n");
        for (kind, count) in rels.iter().take(8) {
            out.push_str(&format!("  {kind}: {count}\n"));
        }
    }
    Ok(out)
}

/// Formatea resultados de búsqueda de forma compacta.
///
/// Una línea por hit: `nombre [Label] ruta:inicio-fin — firma`. El
/// `qualified_name` solo se imprime cuando aporta algo (difiere del nombre),
/// porque en el 90% de los casos es `ruta::nombre` y repetirlo duplica el
/// coste en tokens de cada búsqueda.
pub fn format_hits(hits: &[crate::codebase_engine::SearchHit], limit: usize) -> String {
    if hits.is_empty() {
        return "Sin resultados en el grafo. Prueba otros términos o indexa el repo con `index_repository`.".to_string();
    }
    let mut out = String::new();
    for h in hits.iter().take(limit) {
        let sig = if h.signature.is_empty() {
            String::new()
        } else {
            format!(" — {}", clip(&h.signature, 70))
        };
        out.push_str(&format!(
            "{} [{}] {}:{}-{}{}\n",
            h.name, h.label, h.file_path, h.start_line, h.end_line, sig
        ));
        if h.qualified_name != h.name && !h.qualified_name.ends_with(&format!("::{name}", name = h.name)) {
            out.push_str(&format!("  qn: {}\n", h.qualified_name));
        }
    }
    if hits.len() > limit {
        out.push_str(&format!("\n(+{} más)", hits.len() - limit));
    }
    out
}

/// Formatea la lista de símbolos de un fichero (una línea por símbolo).
///
/// Cuando dos símbolos comparten nombre (típico: métodos `label`/`icon` de dos
/// enums distintos en el mismo fichero) se añade el `qualified_name` para poder
/// distinguirlos; si no hay colisión no se imprime, para no gastar tokens.
pub fn format_file_symbols(file: &str, hits: &[crate::codebase_engine::SearchHit], limit: usize) -> String {
    let real: Vec<&crate::codebase_engine::SearchHit> =
        hits.iter().filter(|h| h.label != "File").collect();
    if real.is_empty() {
        return format!("{file}: sin símbolos en el grafo (¿fichero no indexado o lenguaje sin extractor?)");
    }
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for h in &real {
        *counts.entry(h.name.as_str()).or_insert(0) += 1;
    }
    let mut out = format!("{file} — {} símbolos\n", real.len());
    for h in real.iter().take(limit) {
        let dup = counts.get(h.name.as_str()).copied().unwrap_or(0) > 1;
        let extra = if dup {
            format!("  ({})", h.qualified_name)
        } else {
            String::new()
        };
        out.push_str(&format!(
            "  {:>5}-{:<5} {:<10} {}{}\n",
            h.start_line, h.end_line, h.label, h.name, extra
        ));
    }
    if real.len() > limit {
        out.push_str(&format!("  … (+{} más; sube `limit`)\n", real.len() - limit));
    }
    out
}

fn clip(s: &str, max: usize) -> String {
    let t = s.trim();
    if t.chars().count() <= max {
        return t.to_string();
    }
    let mut out: String = t.chars().take(max).collect();
    out.push('…');
    out
}

/// Símbolos exportados para tests.
pub fn extract_symbols_for_test(path: &Path, rel: &str, content: &str) -> Vec<Symbol> {
    codebase_extract::extract(path, rel, content).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_repo(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kaede-cb-{name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        dir
    }

    #[test]
    fn indexes_a_small_repo_and_reports() {
        let dir = temp_repo("small");
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub fn alpha() {}\npub fn beta() { alpha(); }\n",
        )
        .unwrap();

        let mut engine = CodebaseEngine::open_memory().unwrap();
        let report = index_repository(&mut engine, &dir, Some("small"), 1000).unwrap();

        assert_eq!(report.project, "small");
        assert!(report.files_indexed >= 1, "{report:?}");
        assert!(report.symbols >= 2, "{report:?}");
        assert!(report.languages.iter().any(|(l, _)| l == "Rust"));

        let hits = engine.search("small", "alpha", None, 10).unwrap();
        assert!(hits.iter().any(|h| h.name == "alpha"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_index_skips_unchanged_files() {
        let dir = temp_repo("incr");
        std::fs::write(dir.join("src/a.rs"), "pub fn one() {}\n").unwrap();

        let mut engine = CodebaseEngine::open_memory().unwrap();
        let first = index_repository(&mut engine, &dir, Some("incr"), 1000).unwrap();
        assert!(first.files_indexed >= 1);

        // Segunda pasada sin cambios: todo se salta.
        let second = index_repository(&mut engine, &dir, Some("incr"), 1000).unwrap();
        assert_eq!(second.files_indexed, 0, "no deberia reindexar: {second:?}");
        assert!(second.files_skipped >= 1);

        // Cambiar el fichero fuerza reindexado.
        std::fs::write(dir.join("src/a.rs"), "pub fn one() {}\npub fn two() {}\n").unwrap();
        let third = index_repository(&mut engine, &dir, Some("incr"), 1000).unwrap();
        assert_eq!(third.files_indexed, 1, "{third:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reindex_prunes_files_that_are_no_longer_walked() {
        let dir = temp_repo("prune");
        std::fs::write(dir.join("src/a.rs"), "pub fn one() {}\n").unwrap();
        std::fs::create_dir_all(dir.join("third_party/lib")).unwrap();
        std::fs::write(dir.join("third_party/lib/v.rs"), "pub fn vendored() {}\n").unwrap();

        let mut engine = CodebaseEngine::open_memory().unwrap();
        // Primera pasada incluyendo vendored: el símbolo entra en el grafo.
        index_repository_with(&mut engine, &dir, Some("prune"), 1000, true).unwrap();
        assert!(
            engine.search("prune", "vendored", None, 10).unwrap().iter().any(|h| h.name == "vendored"),
            "vendored deberia estar indexado"
        );

        // Segunda pasada por defecto: el fichero vendored deja de recorrerse y se purga.
        let report = index_repository(&mut engine, &dir, Some("prune"), 1000).unwrap();
        assert!(report.files_pruned >= 1, "deberia purgar el fichero vendored: {report:?}");
        assert!(
            !engine.search("prune", "vendored", None, 10).unwrap().iter().any(|h| h.name == "vendored"),
            "vendored no deberia seguir en el grafo"
        );
        assert!(
            engine.search("prune", "one", None, 10).unwrap().iter().any(|h| h.name == "one"),
            "el codigo propio debe seguir"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_non_repo_paths() {
        let mut engine = CodebaseEngine::open_memory().unwrap();
        let err = index_repository(&mut engine, Path::new("/tmp"), None, 100).unwrap_err();
        assert!(err.to_string().contains("no parece un repositorio"), "{err}");
    }

    #[test]
    fn collect_files_skips_ignored_dirs() {
        let dir = temp_repo("collect");
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join("target/junk.rs"), "fn x() {}").unwrap();
        std::fs::write(dir.join("src/keep.rs"), "fn y() {}").unwrap();

        let files = collect_files(&dir, 1000);
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert!(names.contains(&"keep.rs".to_string()), "{names:?}");
        assert!(!names.contains(&"junk.rs".to_string()), "target no debe indexarse");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vendored_code_is_excluded_unless_requested() {
        let dir = temp_repo("vendored");
        std::fs::create_dir_all(dir.join("third_party/lib")).unwrap();
        std::fs::create_dir_all(dir.join("build-sync/_deps/x")).unwrap();
        std::fs::write(dir.join("third_party/lib/vendored.rs"), "pub fn v() {}").unwrap();
        std::fs::write(dir.join("build-sync/_deps/x/dep.rs"), "pub fn d() {}").unwrap();
        std::fs::write(dir.join("src/own.rs"), "pub fn own() {}").unwrap();

        let names = |files: Vec<PathBuf>| -> Vec<String> {
            files
                .iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
                .collect()
        };

        let default = names(collect_files(&dir, 1000));
        assert!(default.contains(&"own.rs".to_string()), "{default:?}");
        assert!(!default.contains(&"vendored.rs".to_string()), "{default:?}");
        assert!(!default.contains(&"dep.rs".to_string()), "{default:?}");

        let with_vendored = names(collect_files_with(&dir, 1000, true));
        assert!(with_vendored.contains(&"vendored.rs".to_string()), "{with_vendored:?}");
        assert!(with_vendored.contains(&"dep.rs".to_string()), "{with_vendored:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn architecture_summary_has_sections() {
        let dir = temp_repo("arch");
        std::fs::write(dir.join("src/a.rs"), "pub fn f() {}\npub struct S;\n").unwrap();
        let mut engine = CodebaseEngine::open_memory().unwrap();
        index_repository(&mut engine, &dir, Some("arch"), 1000).unwrap();

        let summary = architecture_summary(&engine, "arch", &dir).unwrap();
        assert!(summary.contains("arch"));
        assert!(summary.contains("Símbolos por tipo"));
        assert!(summary.contains("Function"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_hits_is_compact_and_marks_truncation() {
        use crate::codebase_engine::SearchHit;
        let hits: Vec<SearchHit> = (0..5)
            .map(|i| SearchHit {
                name: format!("f{i}"),
                qualified_name: format!("p::f{i}"),
                label: "Function".into(),
                file_path: "a.rs".into(),
                start_line: i + 1,
                end_line: i + 2,
                signature: "fn f()".into(),
                score: 0.0,
            })
            .collect();
        let out = format_hits(&hits, 2);
        assert!(out.contains("f0"));
        assert!(out.contains("(+3 más)"));
    }
}
