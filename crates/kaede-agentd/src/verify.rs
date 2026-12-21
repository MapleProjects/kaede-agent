//! Deterministic postcondition checks for workflow steps.
//!
//! A workflow step may carry a `verify` clause. Before the daemon accepts `status="done"` for
//! that step it runs the check here. No LLM involved: the point is that a step cannot be
//! declared finished unless its observable postcondition actually holds.

use kaede_memory::Verify;
use std::path::PathBuf;
use std::time::Duration;

/// Expand a leading `~` to `$HOME`.
fn expand_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    if trimmed == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    }
    PathBuf::from(trimmed)
}

/// Run a `Verify` clause. Returns `Ok(())` when the postcondition holds, or a human-readable
/// failure reason.
pub async fn run_verify(v: &Verify) -> Result<(), String> {
    match v {
        Verify::FileExists { path } => {
            let p = expand_path(path);
            if p.exists() {
                Ok(())
            } else {
                Err(format!("FileExists({path}) → no existe"))
            }
        }
        Verify::FileContains { path, pattern } => {
            let p = expand_path(path);
            match std::fs::read_to_string(&p) {
                Ok(content) => {
                    if content.contains(pattern) {
                        Ok(())
                    } else {
                        Err(format!("FileContains({path}, {pattern:?}) → patrón no encontrado"))
                    }
                }
                Err(err) => Err(format!("FileContains({path}) → no se pudo leer: {err}")),
            }
        }
        Verify::BashExit0 { cmd } => {
            if cmd.contains("sudo") {
                return Err("BashExit0 → comandos con sudo no están permitidos".to_string());
            }
            let fut = tokio::process::Command::new("bash")
                .arg("-lc")
                .arg(cmd)
                .output();
            match tokio::time::timeout(Duration::from_secs(30), fut).await {
                Ok(Ok(out)) if out.status.success() => Ok(()),
                Ok(Ok(out)) => {
                    let code = out.status.code().unwrap_or(-1);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let snippet: String = stderr.trim().chars().take(160).collect();
                    Err(format!("BashExit0({cmd}) → exit {code}: {snippet}"))
                }
                Ok(Err(err)) => Err(format!("BashExit0({cmd}) → no se pudo ejecutar: {err}")),
                Err(_) => Err(format!("BashExit0({cmd}) → timeout 30s")),
            }
        }
        Verify::HttpOk { url } => {
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return Err(format!("HttpOk({url}) → solo http/https"));
            }
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .map_err(|e| format!("HttpOk({url}) → cliente: {e}"))?;
            match client.get(url).send().await {
                Ok(resp) if resp.status().is_success() => Ok(()),
                Ok(resp) => Err(format!("HttpOk({url}) → HTTP {}", resp.status().as_u16())),
                Err(err) => Err(format!("HttpOk({url}) → {err}")),
            }
        }
    }
}

/// Short evidence tag used to prefix the closing note when a verify passes.
pub fn evidence_tag(v: &Verify) -> String {
    match v {
        Verify::FileExists { path } => format!("verify ok: FileExists({path})"),
        Verify::FileContains { path, pattern } => {
            format!("verify ok: FileContains({path}, {pattern:?})")
        }
        Verify::BashExit0 { cmd } => format!("verify ok: BashExit0({cmd})"),
        Verify::HttpOk { url } => format!("verify ok: HttpOk({url})"),
    }
}
