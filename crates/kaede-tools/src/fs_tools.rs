//! Dedicated directory listing and single-file stat native tool (`list_dir`).
//!
//! Replaces multi-step `ls`, `stat`, and shallow `find` shell calls with structured metadata
//! (entry type, human size, permissions mode, symlink target, modified timestamp).

use crate::native::resolve_path;
use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use regex::Regex;
use serde_json::{Value, json};
use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "list_dir",
        "List directory contents with types, human sizes, permissions, symlink targets, and timestamps, OR inspect metadata of a single file (replaces ls/stat/shallow find).",
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory or file path (defaults to session cwd)." },
                "pattern": { "type": "string", "description": "Optional filename/path glob or substring filter (e.g. '*.rs')." },
                "max_depth": { "type": "integer", "description": "Traversal depth 1-6 (default 1 = immediate children)." },
                "hidden": { "type": "boolean", "description": "Include dotfiles (default true)." },
                "limit": { "type": "integer", "description": "Maximum entries to return (default 200, max 1000)." }
            }
        }),
    )
}

pub fn call(args: &Value, cwd: &Path) -> Result<String> {
    let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let target = resolve_path(raw_path, cwd);
    let meta = fs::symlink_metadata(&target)
        .with_context(|| format!("cannot stat '{}'", target.display()))?;

    if !meta.is_dir() && !(meta.file_type().is_symlink() && target.is_dir()) {
        return Ok(format_single_file(&target, &meta));
    }

    let max_depth = args
        .get("max_depth")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .clamp(1, 6) as usize;
    let hidden = args.get("hidden").and_then(|v| v.as_bool()).unwrap_or(true);
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(200)
        .clamp(1, 1000) as usize;
    let pattern = args
        .get("pattern")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut entries: Vec<EntryRow> = Vec::new();
    let mut total_seen = 0usize;
    collect_dir(
        &target,
        &target,
        1,
        max_depth,
        hidden,
        pattern,
        &mut total_seen,
        &mut entries,
    )?;

    if entries.is_empty() {
        return Ok(format!(
            "{} (0 matching entries)",
            target.display()
        ));
    }

    entries.sort_by(|a, b| {
        if max_depth == 1 {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.rel.cmp(&b.rel))
        } else {
            a.rel.cmp(&b.rel)
        }
    });

    let truncated = entries.len() > limit;
    if truncated {
        entries.truncate(limit);
    }

    let mut out = Vec::with_capacity(entries.len() + 2);
    out.push(format!(
        "{} ({} entries{}):",
        target.display(),
        entries.len(),
        if truncated {
            format!(" of {total_seen} total")
        } else {
            String::new()
        }
    ));
    for e in &entries {
        let size_col = if e.is_dir {
            "     -".to_string()
        } else {
            format!("{:>6}", human_size(e.size))
        };
        let suffix = if e.is_dir { "/" } else { "" };
        if let Some(ref sym) = e.symlink_target {
            out.push(format!(
                "[link] {} {} {}{} -> {}",
                size_col, e.mtime, e.rel, suffix, sym
            ));
        } else if e.is_dir {
            out.push(format!("[dir ] {} {} {}{}", size_col, e.mtime, e.rel, suffix));
        } else {
            out.push(format!("[file] {} {} {} {}", size_col, e.mtime, e.mode, e.rel));
        }
    }
    if truncated {
        out.push(format!(
            "[Truncated at limit={limit}; narrow with `pattern` or raise `limit`]"
        ));
    }
    Ok(out.join("\n"))
}

struct EntryRow {
    rel: String,
    is_dir: bool,
    size: u64,
    mode: String,
    mtime: String,
    symlink_target: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn collect_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    hidden: bool,
    pattern: Option<&str>,
    total_seen: &mut usize,
    out: &mut Vec<EntryRow>,
) -> Result<()> {
    let rd = fs::read_dir(dir).with_context(|| format!("failed to read {}", dir.display()))?;
    let mut subdirs: Vec<PathBuf> = Vec::new();
    for item in rd.flatten() {
        let path = item.path();
        let name = item.file_name();
        let name_str = name.to_string_lossy();
        if !hidden && name_str.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let is_link = meta.file_type().is_symlink();
        let link_target_is_dir = if is_link { path.is_dir() } else { false };
        let is_dir = meta.is_dir() || link_target_is_dir;

        let rel = path
            .strip_prefix(root)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| name_str.to_string());

        let matched = pattern.is_none_or(|pat| {
            if pat.contains('/') {
                glob_match(pat, &rel)
            } else {
                glob_match(pat, &name_str)
            }
        });

        if matched {
            *total_seen += 1;
            if out.len() < 2000 {
                let symlink_target = if is_link {
                    fs::read_link(&path).ok().map(|p| p.display().to_string())
                } else {
                    None
                };
                out.push(EntryRow {
                    rel,
                    is_dir,
                    size: meta.len(),
                    mode: format_mode(&meta),
                    mtime: format_mtime(meta.modified().ok()),
                    symlink_target,
                });
            }
        }

        if depth < max_depth && meta.is_dir() && !is_link {
            let skip_noise = matches!(
                name_str.as_ref(),
                ".git" | "target" | "node_modules" | "__pycache__"
            );
            if !skip_noise {
                subdirs.push(path);
            }
        }
    }
    for sub in subdirs {
        collect_dir(
            root,
            &sub,
            depth + 1,
            max_depth,
            hidden,
            pattern,
            total_seen,
            out,
        )?;
    }
    Ok(())
}

fn format_single_file(path: &Path, meta: &Metadata) -> String {
    let is_link = meta.file_type().is_symlink();
    let kind = if is_link {
        match fs::read_link(path) {
            Ok(target) => format!("symlink -> {}", target.display()),
            Err(_) => "symlink".to_string(),
        }
    } else if meta.is_file() {
        "regular file".to_string()
    } else {
        "special".to_string()
    };

    let real_len = fs::metadata(path).map(|m| m.len()).unwrap_or_else(|_| meta.len());
    let mode = format_mode(meta);
    let mtime = format_mtime(meta.modified().ok());

    let mut extra = String::new();
    if path.is_file() && real_len <= 4 * 1024 * 1024 {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(txt) = std::str::from_utf8(&bytes) {
                extra = format!("\nlines: {} (UTF-8 text)", txt.lines().count());
            } else {
                extra = "\nencoding: binary/non-UTF8".to_string();
            }
        }
    }

    format!(
        "path: {}\ntype: {}\nsize: {} ({} bytes)\nmode: {}\nmodified: {}{}",
        path.display(),
        kind,
        human_size(real_len),
        real_len,
        mode,
        mtime,
        extra
    )
}

fn format_mode(meta: &Metadata) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let m = meta.permissions().mode() & 0o777;
        format!("{m:03o}")
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        "---".to_string()
    }
}

fn format_mtime(time: Option<SystemTime>) -> String {
    match time {
        Some(t) => {
            let dt: DateTime<Local> = DateTime::from(t);
            dt.format("%Y-%m-%d %H:%M").to_string()
        }
        None => "----/--/-- --:--".to_string(),
    }
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "K", "M", "G", "T"];
    if bytes < 1024 {
        return format!("{bytes}B");
    }
    let mut val = bytes as f64;
    let mut idx = 0usize;
    while val >= 1024.0 && idx + 1 < UNITS.len() {
        val /= 1024.0;
        idx += 1;
    }
    format!("{val:.1}{}", UNITS[idx])
}

fn glob_match(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') && !pattern.contains('?') {
        return text.contains(pattern);
    }
    let mut regex_pat = String::from("^");
    for ch in pattern.chars() {
        match ch {
            '*' => regex_pat.push_str(".*"),
            '?' => regex_pat.push('.'),
            other => regex_pat.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex_pat.push('$');
    Regex::new(&regex_pat).is_ok_and(|re| re.is_match(text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn lists_directory_sorted_and_stats_single_file() {
        let dir = std::env::temp_dir().join(format!("kaede-listdir-{}", Uuid::new_v4()));
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("alpha.rs"), "fn main() {}\n// line2\n").unwrap();
        fs::write(dir.join("sub/beta.txt"), "hello").unwrap();

        let listed = call(&json!({"path": dir.display().to_string()}), &dir).unwrap();
        assert!(listed.contains("[dir ]"), "{listed}");
        assert!(listed.contains("sub/"), "{listed}");
        assert!(listed.contains("alpha.rs"), "{listed}");

        let deep = call(
            &json!({"path": ".", "max_depth": 2, "pattern": "*.txt"}),
            &dir,
        )
        .unwrap();
        assert!(deep.contains("sub/beta.txt"), "{deep}");
        assert!(!deep.contains("alpha.rs"), "{deep}");

        let single = call(&json!({"path": "alpha.rs"}), &dir).unwrap();
        assert!(single.contains("regular file"), "{single}");
        assert!(single.contains("lines: 2"), "{single}");

        let _ = fs::remove_dir_all(&dir);
    }
}
