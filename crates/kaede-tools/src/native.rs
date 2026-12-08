use anyhow::{Context, bail};
use ignore::WalkBuilder;
use regex::Regex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use uuid::Uuid;

struct JobEntry {
    command: String,
    cwd: String,
    output: Arc<Mutex<String>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    child: Option<Child>,
}

/// Manages background shell processes spawned via `bash(action="spawn")`.
#[derive(Clone, Default)]
pub struct JobManager {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
}

impl JobManager {
    pub async fn spawn(&self, command: &str, cwd: &Path) -> anyhow::Result<String> {
        let mut child = Command::new("bash")
            .arg("-lc")
            .arg(command)
            .current_dir(cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("failed to spawn background command")?;

        let out = Arc::new(Mutex::new(String::new()));
        let code = Arc::new(Mutex::new(None));

        if let Some(mut stdout) = child.stdout.take() {
            let out_buf = Arc::clone(&out);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stdout.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let text = String::from_utf8_lossy(&buf[..n]);
                    let mut guard = out_buf.lock().await;
                    if guard.len() < 256_000 {
                        guard.push_str(&text);
                    }
                }
            });
        }
        if let Some(mut stderr) = child.stderr.take() {
            let out_buf = Arc::clone(&out);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let text = String::from_utf8_lossy(&buf[..n]);
                    let mut guard = out_buf.lock().await;
                    if guard.len() < 256_000 {
                        guard.push_str(&text);
                    }
                }
            });
        }

        let job_id = Uuid::new_v4().to_string()[..8].to_string();
        self.jobs.lock().await.insert(
            job_id.clone(),
            JobEntry {
                command: command.to_string(),
                cwd: cwd.display().to_string(),
                output: out,
                exit_code: code,
                child: Some(child),
            },
        );
        Ok(job_id)
    }

    pub async fn status(&self, job_id: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        if let Some(ref mut ch) = entry.child
            && let Ok(Some(status)) = ch.try_wait()
        {
            *entry.exit_code.lock().await = Some(status.code().unwrap_or(-1));
            entry.child = None;
        }
        let code = *entry.exit_code.lock().await;
        let out = entry.output.lock().await.clone();
        let tail: String = out
            .chars()
            .rev()
            .take(4000)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        Ok(json!({
            "job_id": job_id,
            "running": code.is_none(),
            "exit_code": code,
            "cwd": entry.cwd,
            "command": entry.command,
            "output_tail": tail
        })
        .to_string())
    }

    pub async fn list(&self) -> String {
        let mut jobs = self.jobs.lock().await;
        let mut items = Vec::new();
        for (id, entry) in jobs.iter_mut() {
            if let Some(ref mut ch) = entry.child
                && let Ok(Some(status)) = ch.try_wait()
            {
                *entry.exit_code.lock().await = Some(status.code().unwrap_or(-1));
                entry.child = None;
            }
            let code = *entry.exit_code.lock().await;
            items.push(json!({
                "job_id": id,
                "running": code.is_none(),
                "exit_code": code,
                "command": entry.command
            }));
        }
        Value::Array(items).to_string()
    }

    pub async fn kill(&self, job_id: &str) -> anyhow::Result<String> {
        let mut jobs = self.jobs.lock().await;
        let entry = jobs
            .get_mut(job_id)
            .with_context(|| format!("unknown job_id '{job_id}'"))?;
        if let Some(ref mut ch) = entry.child {
            ch.kill().await?;
            *entry.exit_code.lock().await = Some(-9);
            entry.child = None;
            return Ok(format!("Killed background job {job_id}"));
        }
        Ok(format!("Background job {job_id} already finished"))
    }
}

pub fn resolve_path(raw: &str, cwd: &Path) -> PathBuf {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = dirs_home() {
            home.join(rest)
        } else {
            PathBuf::from(raw)
        }
    } else {
        PathBuf::from(raw)
    };
    if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    }
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

pub fn read_file_lines(
    path: &Path,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> anyhow::Result<String> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let lines: Vec<&str> = raw.lines().collect();
    if lines.is_empty() {
        return Ok(format!("{} is empty (0 lines)", path.display()));
    }
    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or_else(|| (start + 399).min(lines.len())).min(lines.len());
    if start > lines.len() {
        bail!("start_line {start} exceeds file length ({} lines)", lines.len());
    }
    let mut out = Vec::with_capacity(end - start + 2);
    out.push(format!(
        "Showing lines {start}-{end} of {} ({})",
        lines.len(),
        path.display()
    ));
    for idx in start..=end {
        out.push(format!("{idx}: {}", lines[idx - 1]));
    }
    Ok(out.join("\n"))
}

pub fn write_file_content(path: &Path, content: &str, append: bool) -> anyhow::Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    if append {
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        f.write_all(content.as_bytes())?;
        Ok(format!("Appended {} bytes to {}", content.len(), path.display()))
    } else {
        fs::write(path, content)?;
        Ok(format!("Wrote {} bytes to {}", content.len(), path.display()))
    }
}

pub fn edit_file_exact(
    path: &Path,
    target: &str,
    replacement: &str,
    replace_all: bool,
) -> anyhow::Result<String> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let count = raw.matches(target).count();
    if count == 0 {
        bail!("target text not found in {}", path.display());
    }
    if count > 1 && !replace_all {
        bail!(
            "target matched {count} times in {}; provide more context or set replace_all=true",
            path.display()
        );
    }
    let updated = if replace_all {
        raw.replace(target, replacement)
    } else {
        raw.replacen(target, replacement, 1)
    };
    fs::write(path, updated)?;
    Ok(format!(
        "Edited {} ({} occurrence(s) replaced)",
        path.display(),
        if replace_all { count } else { 1 }
    ))
}

pub fn find_files_in_dir(root: &Path, pattern: Option<&str>, limit: usize) -> anyhow::Result<String> {
    let matcher = pattern
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Regex::new)
        .transpose()
        .context("invalid regex pattern")?;
    let mut results = Vec::new();
    for entry in WalkBuilder::new(root)
        .hidden(false)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target" && e.file_name() != "node_modules")
        .build()
        .flatten()
    {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let path_str = entry.path().display().to_string();
        if matcher.as_ref().is_none_or(|re| re.is_match(&path_str)) {
            results.push(path_str);
            if results.len() >= limit {
                break;
            }
        }
    }
    if results.is_empty() {
        return Ok("No matching files.".to_string());
    }
    Ok(results.join("\n"))
}

pub fn grep_in_dir(
    root: &Path,
    pattern: &str,
    is_regex: bool,
    limit: usize,
) -> anyhow::Result<String> {
    let compiled = if is_regex {
        Regex::new(pattern).context("invalid regex")?
    } else {
        Regex::new(&regex::escape(pattern))?
    };
    let mut hits = Vec::new();
    for entry in WalkBuilder::new(root)
        .hidden(false)
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target" && e.file_name() != "node_modules")
        .build()
        .flatten()
    {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let Ok(content) = fs::read_to_string(entry.path()) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if compiled.is_match(line) {
                let clipped: String = line.chars().take(240).collect();
                hits.push(format!("{}:{}: {}", entry.path().display(), idx + 1, clipped));
                if hits.len() >= limit {
                    return Ok(hits.join("\n"));
                }
            }
        }
    }
    if hits.is_empty() {
        return Ok("No matches found.".to_string());
    }
    Ok(hits.join("\n"))
}

pub async fn run_bash_foreground(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
) -> anyhow::Result<String> {
    let mut child = Command::new("bash")
        .arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("failed to execute bash")?;

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let res = tokio::time::timeout(Duration::from_secs(timeout_secs.max(1)), async move {
        let mut out_bytes = Vec::new();
        let mut err_bytes = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = s.read_to_end(&mut out_bytes).await;
        }
        if let Some(ref mut e) = stderr {
            let _ = e.read_to_end(&mut err_bytes).await;
        }
        let status = child.wait().await?;
        anyhow::Ok((status, out_bytes, err_bytes))
    })
    .await;

    match res {
        Ok(Ok((status, out_b, err_b))) => {
            let code = status.code().unwrap_or(-1);
            let out_s = String::from_utf8_lossy(&out_b);
            let err_s = String::from_utf8_lossy(&err_b);
            let mut combined = format!("exit_code: {code}\n");
            if !out_s.trim().is_empty() {
                combined.push_str(&out_s);
            }
            if !err_s.trim().is_empty() {
                if !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str("stderr:\n");
                combined.push_str(&err_s);
            }
            Ok(combined)
        }
        Ok(Err(e)) => Err(e),
        Err(_) => bail!("command timed out after {timeout_secs}s"),
    }
}

/// Fetch web page preferring local `obscura fetch`, falling back cleanly to `reqwest`.
pub async fn web_fetch_url(url: &str, obscura_bin: &str) -> anyhow::Result<String> {
    if !obscura_bin.trim().is_empty() {
        let attempt = tokio::time::timeout(
            Duration::from_secs(35),
            Command::new(obscura_bin)
                .args(["fetch", url])
                .output(),
        )
        .await;
        if let Ok(Ok(output)) = attempt
            && output.status.success()
        {
            let txt = String::from_utf8_lossy(&output.stdout).to_string();
            if !txt.trim().is_empty() {
                return Ok(txt);
            }
        }
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()?;
    let resp = client
        .get(url)
        .header("User-Agent", "kaede-agent/0.1")
        .send()
        .await
        .with_context(|| format!("failed to fetch {url}"))?;
    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        bail!("HTTP {status} fetching {url}: {body}");
    }
    Ok(strip_html_tags(&body))
}

fn strip_html_tags(input: &str) -> String {
    static SCRIPT_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"(?is)<(script|style)[^>]*>.*?</(script|style)>").unwrap());
    static TAG_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());
    static WS_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

    let no_scripts = SCRIPT_RE.replace_all(input, " ");
    let plain = TAG_RE.replace_all(&no_scripts, "\n");
    let collapsed = WS_RE.replace_all(&plain, "\n\n");
    collapsed.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_and_read_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("kaede-edit-{}.txt", Uuid::new_v4()));
        write_file_content(&tmp, "alpha\nbeta\ngamma\n", false).unwrap();
        edit_file_exact(&tmp, "beta", "DELTA", false).unwrap();
        let read = read_file_lines(&tmp, Some(1), Some(3)).unwrap();
        assert!(read.contains("2: DELTA"));
        let _ = std::fs::remove_file(&tmp);
    }
}
