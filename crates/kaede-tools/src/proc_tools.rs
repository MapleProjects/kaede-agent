//! Native Linux `/proc` process inspection, waiting, and controlled signalling (`proc_inspect`).
//!
//! Replaces brittle `ps | grep`, `pgrep`, `while ... sleep`, `/proc/<pid>/maps|fd|environ`,
//! and self-killing `pkill -f` shell pipelines with direct structured inspection.

use anyhow::{Context, Result, bail};
use kaede_llm::CancelSignal;
use regex::RegexBuilder;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "proc_inspect",
        "Inspect live OS processes directly via /proc without spawning grep/ps/pkill. Supports `list` (find by name/cmdline), `inspect` (exe, cwd, cmdline, rss, open fds, filtered memory maps/.dll/.so, env), `wait` (for PID/pattern exit or appear without sleep loops), and `kill` (signal non-self process by PID or unique pattern).",
        json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["list", "inspect", "wait", "kill"], "description": "Default list." },
                "pattern": { "type": "string", "description": "Substring or regex to match against process name, exe, or cmdline." },
                "pid": { "type": "integer", "description": "Target process ID." },
                "filter": { "type": "string", "description": "Optional substring filter for inspect sections (`maps`, `fds`, `environ`), e.g. '.dll' or 'socket'." },
                "sections": {
                    "type": "array",
                    "items": { "type": "string", "enum": ["summary", "fds", "maps", "environ"] },
                    "description": "Sections to include for `inspect` (default ['summary', 'fds'])."
                },
                "state": { "type": "string", "enum": ["exit", "appear"], "description": "For `wait`: wait until target exits or appears (default exit)." },
                "timeout_secs": { "type": "integer", "description": "Timeout in seconds for `wait` (default 30, max 300)." },
                "signal": { "type": "string", "enum": ["TERM", "KILL", "INT", "HUP", "TREE"], "description": "For `kill`: signal to send (TREE stops systemd scope / process group). Default TERM." },
                "limit": { "type": "integer", "description": "Max rows for `list` (default 30, no upper cap)." }
            }
        }),
    )
}

#[derive(Debug, Clone)]
struct ProcSummary {
    pid: u32,
    ppid: u32,
    state: char,
    comm: String,
    cmdline: String,
    exe: String,
    rss_kb: u64,
    threads: u64,
    elapsed_secs: u64,
}

pub async fn call(
    args: &Value,
    read_only: bool,
    cancel: Option<&CancelSignal>,
) -> Result<String> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("list");

    match action {
        "list" | "find" => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || list_procs(&args))
                .await
                .context("proc_inspect list worker panicked")?
        }
        "inspect" => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || inspect_proc(&args))
                .await
                .context("proc_inspect worker panicked")?
        }
        "wait" => wait_proc(args, cancel).await,
        "kill" => {
            if read_only {
                bail!("proc_inspect action='kill' is disabled in read-only mode");
            }
            kill_proc(args).await
        }
        other => bail!(
            "unknown proc_inspect action '{other}'. Valid actions: list, inspect, wait, kill."
        ),
    }
}

fn list_procs(args: &Value) -> Result<String> {
    let pattern = args
        .get("pattern")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(30)
        .max(1) as usize;

    let mut procs = scan_procs(pattern)?;
    procs.sort_by(|a, b| b.rss_kb.cmp(&a.rss_kb).then_with(|| a.pid.cmp(&b.pid)));
    let total = procs.len();
    if procs.is_empty() {
        return Ok(match pattern {
            Some(p) => format!("No non-kernel processes matched pattern '{p}'."),
            None => "No processes visible in /proc.".to_string(),
        });
    }
    procs.truncate(limit);

    let mut out = Vec::with_capacity(procs.len() + 2);
    out.push(format!(
        "PID     PPID    ST RSS      ELAPSED  COMMAND (showing {} of {total})",
        procs.len()
    ));
    for p in procs {
        let cmd_disp = if p.cmdline.is_empty() {
            format!("[{}]", p.comm)
        } else {
            clip_str(&p.cmdline, 160)
        };
        out.push(format!(
            "{:<7} {:<7} {}  {:<8} {:<8} {}",
            p.pid,
            p.ppid,
            p.state,
            format_kb(p.rss_kb),
            format_elapsed(p.elapsed_secs),
            cmd_disp
        ));
    }
    Ok(out.join("\n"))
}

fn inspect_proc(args: &Value) -> Result<String> {
    let target = resolve_single_target(args)?;
    let filter = args
        .get("filter")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());

    let sections: Vec<String> = args
        .get("sections")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_ascii_lowercase))
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| vec!["summary".to_string(), "fds".to_string()]);

    let want = |name: &str| sections.iter().any(|s| s == name || s == "all");
    let pid = target.pid;
    let mut out = Vec::new();

    if want("summary") {
        let cwd = fs::read_link(format!("/proc/{pid}/cwd"))
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "(unavailable)".to_string());
        out.push(format!(
            "pid: {}\nppid: {}\nstate: {}\nname: {}\nexe: {}\ncwd: {}\nrss: {}\nthreads: {}\nelapsed: {}\ncmdline: {}",
            pid,
            target.ppid,
            target.state,
            target.comm,
            if target.exe.is_empty() { "(unavailable)" } else { &target.exe },
            cwd,
            format_kb(target.rss_kb),
            target.threads,
            format_elapsed(target.elapsed_secs),
            if target.cmdline.is_empty() { &target.comm } else { &target.cmdline }
        ));
    }

    if want("fds") {
        let fd_dir = format!("/proc/{pid}/fd");
        let mut fds = Vec::new();
        match fs::read_dir(&fd_dir) {
            Ok(rd) => {
                let mut rows: Vec<(u64, String)> = Vec::new();
                for entry in rd.flatten() {
                    let fd_num = entry.file_name().to_string_lossy().parse::<u64>().unwrap_or(u64::MAX);
                    let target_str = fs::read_link(entry.path())
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|e| format!("({e})"));
                    if let Some(ref f) = filter
                        && !target_str.to_ascii_lowercase().contains(f)
                    {
                        continue;
                    }
                    rows.push((fd_num, target_str));
                }
                rows.sort_by_key(|(n, _)| *n);
                let total = rows.len();
                for (n, tgt) in rows.into_iter().take(60) {
                    fds.push(format!("  fd {n}: {tgt}"));
                }
                out.push(format!(
                    "\n## open_fds ({total} matching):\n{}",
                    if fds.is_empty() {
                        "  (none matching)".to_string()
                    } else {
                        fds.join("\n")
                    }
                ));
            }
            Err(err) => out.push(format!("\n## open_fds: unavailable ({err})")),
        }
    }

    if want("maps") {
        match fs::read_to_string(format!("/proc/{pid}/maps")) {
            Ok(raw) => {
                let mut paths = BTreeSet::new();
                for line in raw.lines() {
                    let cols: Vec<&str> = line.split_whitespace().collect();
                    if cols.len() >= 6 {
                        let mapped = cols[5..].join(" ");
                        if let Some(ref f) = filter
                            && !mapped.to_ascii_lowercase().contains(f)
                        {
                            continue;
                        }
                        paths.insert(mapped);
                    }
                }
                let total = paths.len();
                let listed: Vec<String> = paths
                    .into_iter()
                    .take(120)
                    .map(|p| format!("  {p}"))
                    .collect();
                out.push(format!(
                    "\n## mapped_files ({total} unique):\n{}",
                    if listed.is_empty() {
                        "  (none matching)".to_string()
                    } else {
                        listed.join("\n")
                    }
                ));
            }
            Err(err) => out.push(format!("\n## mapped_files: unavailable ({err})")),
        }
    }

    if want("environ") {
        match fs::read(format!("/proc/{pid}/environ")) {
            Ok(bytes) => {
                let mut vars = Vec::new();
                for chunk in bytes.split(|b| *b == 0) {
                    if chunk.is_empty() {
                        continue;
                    }
                    let kv = String::from_utf8_lossy(chunk);
                    if let Some(ref f) = filter
                        && !kv.to_ascii_lowercase().contains(f)
                    {
                        continue;
                    }
                    let formatted = redact_sensitive_env(&kv);
                    vars.push(format!("  {formatted}"));
                    if vars.len() >= 80 {
                        break;
                    }
                }
                out.push(format!(
                    "\n## environ:\n{}",
                    if vars.is_empty() {
                        "  (none matching)".to_string()
                    } else {
                        vars.join("\n")
                    }
                ));
            }
            Err(err) => out.push(format!("\n## environ: unavailable ({err})")),
        }
    }

    Ok(out.join("\n"))
}

async fn wait_proc(args: &Value, cancel: Option<&CancelSignal>) -> Result<String> {
    let pid = args.get("pid").and_then(|v| v.as_u64()).map(|p| p as u32);
    let pattern = args
        .get("pattern")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if pid.is_none() && pattern.is_none() {
        bail!("proc_inspect action='wait' requires `pid` or `pattern`.");
    }
    let state = args
        .get("state")
        .and_then(|v| v.as_str())
        .unwrap_or("exit");
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(30)
        .clamp(1, 300);

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let started = Instant::now();

    loop {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            bail!("wait aborted by cancellation signal");
        }

        let alive_matches: Vec<u32> = if let Some(p) = pid {
            if proc_alive(p) { vec![p] } else { Vec::new() }
        } else {
            let pat = pattern.clone();
            tokio::task::spawn_blocking(move || {
                scan_procs(pat.as_deref()).map(|list| list.into_iter().map(|p| p.pid).collect())
            })
            .await
            .context("proc_inspect wait worker panicked")??
        };

        match state {
            "exit" if alive_matches.is_empty() => {
                return Ok(format!(
                    "Target process exited after {:.1}s.",
                    started.elapsed().as_secs_f32()
                ));
            }
            "appear" if !alive_matches.is_empty() => {
                return Ok(format!(
                    "Target process appeared after {:.1}s: pid(s) {:?}",
                    started.elapsed().as_secs_f32(),
                    alive_matches
                ));
            }
            "exit" | "appear" => {}
            other => bail!("unknown wait state '{other}'. Expected 'exit' or 'appear'."),
        }

        if Instant::now() >= deadline {
            bail!(
                "timed out after {timeout_secs}s waiting for target to {state}; matching pid(s): {:?}",
                alive_matches
            );
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

async fn kill_proc(args: &Value) -> Result<String> {
    let target = resolve_single_target(args)?;
    let pid = target.pid;
    let self_pid = std::process::id();
    if pid <= 1 || pid == self_pid {
        bail!("refusing to signal protected/self PID {pid}");
    }

    let sig_name = args
        .get("signal")
        .and_then(|v| v.as_str())
        .unwrap_or("TERM")
        .to_ascii_uppercase();

    if sig_name == "TREE" {
        let stopped = tokio::task::spawn_blocking(move || crate::detach::terminate_tree(pid))
            .await
            .unwrap_or(false);
        return Ok(format!(
            "Sent TREE termination to pid {pid} ({}); alive_after={}",
            target.comm, !stopped
        ));
    }

    let sig_flag = match sig_name.as_str() {
        "TERM" | "SIGTERM" => "-TERM",
        "KILL" | "SIGKILL" => "-KILL",
        "INT" | "SIGINT" => "-INT",
        "HUP" | "SIGHUP" => "-HUP",
        other => bail!("unsupported signal '{other}'. Use TERM, KILL, INT, HUP, or TREE."),
    };

    let status = tokio::process::Command::new("kill")
        .args([sig_flag, &pid.to_string()])
        .status()
        .await
        .with_context(|| format!("failed to invoke kill {sig_flag} {pid}"))?;
    if !status.success() {
        bail!("kill {sig_flag} {pid} failed with {status}");
    }
    tokio::time::sleep(Duration::from_millis(120)).await;
    let still_alive = proc_alive(pid);
    Ok(format!(
        "Sent {sig_flag} to pid {pid} ({}); alive_after={still_alive}",
        target.comm
    ))
}

fn resolve_single_target(args: &Value) -> Result<ProcSummary> {
    if let Some(pid) = args.get("pid").and_then(|v| v.as_u64()).map(|p| p as u32) {
        return read_proc_summary(pid)
            .with_context(|| format!("process {pid} not found in /proc"));
    }
    let Some(pat) = args
        .get("pattern")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        bail!("requires either `pid` or `pattern`");
    };
    let matches = scan_procs(Some(pat))?;
    if matches.is_empty() {
        bail!("no live process matched pattern '{pat}'");
    }
    if matches.len() > 1 {
        let preview: Vec<String> = matches
            .iter()
            .take(5)
            .map(|p| format!("{} ({})", p.pid, clip_str(&p.cmdline, 60)))
            .collect();
        bail!(
            "pattern '{pat}' matched {} processes; specify `pid` explicitly: {}",
            matches.len(),
            preview.join(", ")
        );
    }
    Ok(matches.into_iter().next().unwrap())
}

fn scan_procs(pattern: Option<&str>) -> Result<Vec<ProcSummary>> {
    let self_pid = std::process::id();
    let re = match pattern {
        Some(pat) => Some(
            RegexBuilder::new(pat)
                .case_insensitive(true)
                .build()
                .or_else(|_| {
                    RegexBuilder::new(&regex::escape(pat))
                        .case_insensitive(true)
                        .build()
                })?,
        ),
        None => None,
    };

    let uptime_secs = read_system_uptime_secs().unwrap_or(0.0);
    let mut out = Vec::new();
    let rd = fs::read_dir("/proc").context("cannot read /proc")?;
    for entry in rd.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == self_pid {
            continue;
        }
        let Some(summary) = read_proc_summary_with_uptime(pid, uptime_secs) else {
            continue;
        };
        // Skip kernel threads unless explicitly matched with a pattern.
        if summary.cmdline.is_empty() && re.is_none() {
            continue;
        }
        if let Some(ref rx) = re {
            let matched = rx.is_match(&summary.comm)
                || rx.is_match(&summary.cmdline)
                || rx.is_match(&summary.exe);
            if !matched {
                continue;
            }
        }
        out.push(summary);
    }
    Ok(out)
}

fn read_proc_summary(pid: u32) -> Option<ProcSummary> {
    let uptime = read_system_uptime_secs().unwrap_or(0.0);
    read_proc_summary_with_uptime(pid, uptime)
}

fn read_proc_summary_with_uptime(pid: u32, uptime_secs: f64) -> Option<ProcSummary> {
    let stat_raw = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let open_paren = stat_raw.find('(')?;
    let close_paren = stat_raw.rfind(')')?;
    if close_paren <= open_paren {
        return None;
    }
    let comm = stat_raw[open_paren + 1..close_paren].to_string();
    let rest = stat_raw[close_paren + 2..].split_whitespace().collect::<Vec<_>>();
    // Fields after ')': [0]=state, [1]=ppid, ..., [19]=starttime (in ticks)
    let state = rest.first().and_then(|s| s.chars().next()).unwrap_or('?');
    if state == 'Z' {
        return None;
    }
    let ppid = rest.get(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let start_ticks = rest.get(19).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
    let elapsed_secs = if uptime_secs > 0.0 && start_ticks > 0 {
        (uptime_secs - (start_ticks as f64 / 100.0)).max(0.0) as u64
    } else {
        0
    };

    let cmdline = fs::read(format!("/proc/{pid}/cmdline"))
        .ok()
        .map(|bytes| {
            bytes
                .split(|b| *b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default();

    let exe = fs::read_link(format!("/proc/{pid}/exe"))
        .map(|p| p.display().to_string())
        .unwrap_or_default();

    let (mut rss_kb, mut threads) = (0u64, 1u64);
    if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
        for line in status.lines() {
            if let Some(val) = line.strip_prefix("VmRSS:") {
                rss_kb = val
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<u64>().ok())
                    .unwrap_or(0);
            } else if let Some(val) = line.strip_prefix("Threads:") {
                threads = val.trim().parse::<u64>().unwrap_or(1);
            }
        }
    }

    Some(ProcSummary {
        pid,
        ppid,
        state,
        comm,
        cmdline,
        exe,
        rss_kb,
        threads,
        elapsed_secs,
    })
}

fn read_system_uptime_secs() -> Option<f64> {
    let raw = fs::read_to_string("/proc/uptime").ok()?;
    raw.split_whitespace().next()?.parse::<f64>().ok()
}

fn proc_alive(pid: u32) -> bool {
    if pid == 0 || !Path::new(&format!("/proc/{pid}")).exists() {
        return false;
    }
    read_proc_summary(pid).is_some()
}

fn redact_sensitive_env(kv: &str) -> String {
    let Some((k, v)) = kv.split_once('=') else {
        return kv.to_string();
    };
    let upper = k.to_ascii_uppercase();
    let sensitive = ["KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL"]
        .iter()
        .any(|needle| upper.contains(needle));
    if sensitive && !v.is_empty() {
        format!("{k}=<redacted len={}>", v.len())
    } else {
        kv.to_string()
    }
}

fn format_kb(kb: u64) -> String {
    if kb >= 1024 * 1024 {
        format!("{:.1}G", kb as f64 / (1024.0 * 1024.0))
    } else if kb >= 1024 {
        format!("{:.1}M", kb as f64 / 1024.0)
    } else {
        format!("{kb}K")
    }
}

fn format_elapsed(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}h{:02}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m{:02}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

fn clip_str(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn inspect_and_wait_work_without_spawning_shell_grep() {
        // Spawn a short-lived child process whose cmdline won't collide with our own test PID.
        let mut child = tokio::process::Command::new("sleep")
            .arg("0.4")
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();

        let listed = call(&json!({"action": "list", "pattern": "sleep"}), false, None)
            .await
            .unwrap();
        assert!(listed.contains(&pid.to_string()), "{listed}");

        let inspected = call(
            &json!({"action": "inspect", "pid": pid, "sections": ["summary", "fds", "environ"]}),
            false,
            None,
        )
        .await
        .unwrap();
        assert!(inspected.contains("name: sleep"), "{inspected}");
        assert!(inspected.contains("open_fds"), "{inspected}");

        let waited = call(
            &json!({"action": "wait", "pid": pid, "state": "exit", "timeout_secs": 5}),
            false,
            None,
        )
        .await
        .unwrap();
        assert!(waited.contains("exited"), "{waited}");
        let _ = child.wait().await;
    }

    #[tokio::test]
    async fn kill_refuses_self_pid_and_respects_read_only() {
        let self_pid = std::process::id();
        assert!(
            call(&json!({"action": "kill", "pid": self_pid}), false, None)
                .await
                .is_err()
        );
        assert!(
            call(&json!({"action": "kill", "pid": 999999}), true, None)
                .await
                .is_err()
        );
    }
}
