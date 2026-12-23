//! Dedicated directory listing and single-file stat native tool (`list_dir`).
//!
//! Replaces multi-step `ls`, `stat`, and shallow `find` shell calls with structured metadata
//! (entry type, human size, permissions mode, symlink target, modified timestamp).

use crate::native::{
    DEFAULT_SEARCH_TIMEOUT, SearchAbort, broad_root_skip_depth, check_search_abort,
    is_broad_root_heavy_dir, read_file_bytes_bounded, resolve_path,
};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use kaede_llm::CancelSignal;
use regex::Regex;
use serde_json::{Value, json};
use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const MAX_LIST_DEPTH: u64 = 20;
const MAX_SCAN_ENTRIES: usize = 20_000;
const MAX_SINGLE_FILE_SNIFF_BYTES: u64 = 4 * 1024 * 1024;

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
                "limit": { "type": "integer", "description": "Maximum entries to return (default 200, no upper cap)." }
            }
        }),
    )
}

pub fn call(args: &Value, cwd: &Path) -> Result<String> {
    call_with_guard(args, cwd, None, DEFAULT_SEARCH_TIMEOUT)
}

pub fn call_with_guard(
    args: &Value,
    cwd: &Path,
    cancel: Option<&CancelSignal>,
    timeout: Duration,
) -> Result<String> {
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
        .clamp(1, MAX_LIST_DEPTH) as usize;
    let hidden = args.get("hidden").and_then(|v| v.as_bool()).unwrap_or(true);
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(200)
        .max(1) as usize;
    let pattern = args
        .get("pattern")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let skip_depth = broad_root_skip_depth(&target);
    let root_is_fs_root =
        fs::canonicalize(&target).unwrap_or_else(|_| target.clone()) == Path::new("/");
    let deadline = Some(Instant::now() + timeout);

    let mut entries: Vec<EntryRow> = Vec::new();
    let mut total_seen = 0usize;
    let mut scanned = 0usize;
    let mut skipped_dirs = 0usize;
    let mut scan_capped = false;
    let mut aborted: Option<SearchAbort> = None;
    let mut ctx = WalkCtx {
        root: &target,
        max_depth,
        hidden,
        pattern,
        skip_depth,
        root_is_fs_root,
        cancel,
        deadline,
        total_seen: &mut total_seen,
        scanned: &mut scanned,
        skipped_dirs: &mut skipped_dirs,
        scan_capped: &mut scan_capped,
        aborted: &mut aborted,
        out: &mut entries,
    };
    collect_dir(&target, 1, &mut ctx)?;

    if aborted == Some(SearchAbort::Cancelled) {
        bail!("list_dir cancelled before completing");
    }

    if entries.is_empty() {
        if aborted == Some(SearchAbort::TimedOut) {
            bail!(
                "list_dir timed out before scanning {}; narrow `path`, `pattern`, or `max_depth`",
                target.display()
            );
        }
        let mut msg = format!("{} (0 matching entries)", target.display());
        if skipped_dirs > 0 {
            msg.push_str(&format!(
                " [Skipped {skipped_dirs} heavy dir(s) under broad root; pass a narrower path to inspect them]"
            ));
        }
        return Ok(msg);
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

    let mut out = Vec::with_capacity(entries.len() + 3);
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
    if aborted == Some(SearchAbort::TimedOut) {
        out.push("[Search timed out before finishing; narrow `path`, `pattern`, or `max_depth`]".to_string());
    } else if scan_capped {
        out.push(format!(
            "[Stopped scanning after {MAX_SCAN_ENTRIES} entries; narrow `path`, `pattern`, or `max_depth`]"
        ));
    } else if truncated {
        out.push(format!(
            "[Truncated at limit={limit}; narrow with `pattern` or raise `limit`]"
        ));
    }
    if skipped_dirs > 0 {
        out.push(format!(
            "[Skipped {skipped_dirs} heavy dir(s) under broad root; pass a narrower path to inspect them]"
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

struct WalkCtx<'a> {
    root: &'a Path,
    max_depth: usize,
    hidden: bool,
    pattern: Option<&'a str>,
    skip_depth: Option<usize>,
    root_is_fs_root: bool,
    cancel: Option<&'a CancelSignal>,
    deadline: Option<Instant>,
    total_seen: &'a mut usize,
    scanned: &'a mut usize,
    skipped_dirs: &'a mut usize,
    scan_capped: &'a mut bool,
    aborted: &'a mut Option<SearchAbort>,
    out: &'a mut Vec<EntryRow>,
}

fn collect_dir(dir: &Path, depth: usize, ctx: &mut WalkCtx<'_>) -> Result<()> {
    if let Some(reason) = check_search_abort(ctx.cancel, ctx.deadline) {
        *ctx.aborted = Some(reason);
        return Ok(());
    }
    let rd = fs::read_dir(dir).with_context(|| format!("failed to read {}", dir.display()))?;
    let mut subdirs: Vec<PathBuf> = Vec::new();
    for item in rd.flatten() {
        if let Some(reason) = check_search_abort(ctx.cancel, ctx.deadline) {
            *ctx.aborted = Some(reason);
            return Ok(());
        }
        if *ctx.scanned >= MAX_SCAN_ENTRIES {
            *ctx.scan_capped = true;
            return Ok(());
        }
        *ctx.scanned += 1;

        let path = item.path();
        let name = item.file_name();
        let name_str = name.to_string_lossy();
        if !ctx.hidden && name_str.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let is_link = meta.file_type().is_symlink();
        let link_target_is_dir = if is_link { path.is_dir() } else { false };
        let is_dir = meta.is_dir() || link_target_is_dir;

        let rel = path
            .strip_prefix(ctx.root)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| name_str.to_string());

        let matched = ctx.pattern.is_none_or(|pat| {
            if pat.contains('/') {
                glob_match(pat, &rel)
            } else {
                glob_match(pat, &name_str)
            }
        });

        if matched {
            *ctx.total_seen += 1;
            if ctx.out.len() < 2000 {
                let symlink_target = if is_link {
                    fs::read_link(&path).ok().map(|p| p.display().to_string())
                } else {
                    None
                };
                ctx.out.push(EntryRow {
                    rel,
                    is_dir,
                    size: meta.len(),
                    mode: format_mode(&meta),
                    mtime: format_mtime(meta.modified().ok()),
                    symlink_target,
                });
            }
        }

        if depth < ctx.max_depth && meta.is_dir() && !is_link {
            let skip_noise = matches!(
                name_str.as_ref(),
                ".git" | "target" | "node_modules" | "__pycache__"
            );
            let skip_broad = ctx
                .skip_depth
                .is_some_and(|max_d| depth <= max_d && is_broad_root_heavy_dir(&name_str, depth, ctx.root_is_fs_root));
            if skip_broad {
                *ctx.skipped_dirs += 1;
            } else if !skip_noise {
                subdirs.push(path);
            }
        }
    }
    for sub in subdirs {
        if ctx.aborted.is_some() || *ctx.scan_capped {
            break;
        }
        collect_dir(&sub, depth + 1, ctx)?;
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
    if path.is_file() && real_len <= MAX_SINGLE_FILE_SNIFF_BYTES {
        if let Ok(bytes) = read_file_bytes_bounded(path, MAX_SINGLE_FILE_SNIFF_BYTES) {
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
