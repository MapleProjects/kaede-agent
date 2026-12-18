use anyhow::{Context, bail};
use kaede_core::config::MemoryConfig;
use kaede_core::paths::KaedePaths;
use kaede_memory::embeddings::{ensure_model_files, fastembed_cache_root, find_cached_snapshot};
use serde_json::{Map, Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub async fn probe_url_ok(url: &str, timeout_ms: u64) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_millis(timeout_ms))
        .build()
    else {
        return false;
    };
    client
        .get(url)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

pub fn qdrant_collections_url(qdrant_url: &str) -> String {
    format!("{}/collections", qdrant_url.trim_end_matches('/'))
}

fn is_local_qdrant(qdrant_url: &str) -> bool {
    let lower = qdrant_url.to_ascii_lowercase();
    lower.contains("127.0.0.1") || lower.contains("localhost") || lower.contains("[::1]")
}

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let local = PathBuf::from(home).join(".local/bin").join(bin);
        if local.is_file() {
            return Some(local);
        }
    }
    None
}

fn qdrant_release_asset() -> anyhow::Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Ok("qdrant-x86_64-unknown-linux-gnu.tar.gz"),
        ("linux", "aarch64") => Ok("qdrant-aarch64-unknown-linux-musl.tar.gz"),
        (os, arch) => bail!(
            "automatic Qdrant binary download is unsupported on {os}/{arch}; start Qdrant manually on localhost:6333"
        ),
    }
}

async fn download_and_install_qdrant(bin_dir: &Path) -> anyhow::Result<PathBuf> {
    let asset = qdrant_release_asset()?;
    let url = format!("https://github.com/qdrant/qdrant/releases/latest/download/{asset}");
    println!("Qdrant not found locally. Downloading standalone Qdrant binary ({asset})...");

    std::fs::create_dir_all(bin_dir)?;
    let tmp_dir = std::env::temp_dir().join(format!("kaede-qdrant-dl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;
    let archive_path = tmp_dir.join(asset);

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;
    let mut resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to download Qdrant from {url}"))?;
    if !resp.status().is_success() {
        bail!("Qdrant release download failed with {}", resp.status());
    }
    let mut file = std::fs::File::create(&archive_path)?;
    while let Some(chunk) = resp.chunk().await? {
        file.write_all(&chunk)?;
    }
    file.flush()?;
    drop(file);

    let extract_st = Command::new("tar")
        .args([
            "-xzf",
            &archive_path.display().to_string(),
            "-C",
            &tmp_dir.display().to_string(),
        ])
        .status()
        .context("failed to run `tar` to extract Qdrant")?;
    if !extract_st.success() {
        bail!("`tar -xzf` failed extracting Qdrant archive");
    }

    let extracted = tmp_dir.join("qdrant");
    if !extracted.is_file() {
        bail!("Qdrant binary not found inside extracted release archive");
    }
    let dest = bin_dir.join("qdrant");
    let inst_st = Command::new("install")
        .args([
            "-m",
            "755",
            &extracted.display().to_string(),
            &dest.display().to_string(),
        ])
        .status()
        .context("failed to install Qdrant binary")?;
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if !inst_st.success() {
        bail!("install of Qdrant binary failed");
    }
    println!("Installed standalone Qdrant at {}", dest.display());
    Ok(dest)
}

fn target_bin_dir() -> anyhow::Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
        && parent.is_dir()
    {
        return Ok(parent.to_path_buf());
    }
    let home = std::env::var_os("HOME").context("HOME not set")?;
    Ok(PathBuf::from(home).join(".local/bin"))
}

fn systemd_user_unit_exists(name: &str) -> bool {
    Command::new("systemctl")
        .args(["--user", "cat", name])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn install_qdrant_systemd_unit(
    qdrant_bin: &Path,
    storage_dir: &Path,
    systemd_dir: &Path,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(storage_dir)?;
    std::fs::create_dir_all(systemd_dir)?;
    let unit = format!(
        "[Unit]\n\
         Description=Kaede Memory Qdrant Vector Database\n\
         After=network-online.target\n\
         \n\
         [Service]\n\
         Type=simple\n\
         WorkingDirectory={}\n\
         Environment=QDRANT__STORAGE__STORAGE_PATH={}\n\
         Environment=QDRANT__LOG_LEVEL=INFO\n\
         ExecStart={}\n\
         Restart=always\n\
         RestartSec=3\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        storage_dir.display(),
        storage_dir.display(),
        qdrant_bin.display(),
    );
    let unit_path = systemd_dir.join("kaede-qdrant.service");
    std::fs::write(&unit_path, unit)?;
    println!("Installed Qdrant user unit at {}", unit_path.display());

    let reload_ok = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status()
        .is_ok_and(|s| s.success());
    if reload_ok {
        let _ = Command::new("systemctl")
            .args(["--user", "enable", "--now", "kaede-qdrant.service"])
            .status();
    }
    Ok(())
}

/// Verify Qdrant + FastEmbed Jina model are present on the system and automatically install
/// missing components (without overwriting existing Qdrant/FastEmbed installations).
pub async fn ensure_memory_stack(cfg: &MemoryConfig, paths: &KaedePaths) -> anyhow::Result<()> {
    if !cfg.enabled {
        return Ok(());
    }

    let col_url = qdrant_collections_url(&cfg.qdrant_url);
    if probe_url_ok(&col_url, 800).await {
        println!("Qdrant: OK (already reachable at {})", cfg.qdrant_url);
    } else if !is_local_qdrant(&cfg.qdrant_url) {
        println!(
            "Warning: remote Qdrant at {} is unreachable; verify network/API key.",
            cfg.qdrant_url
        );
    } else {
        // Try existing systemd services (`qdrant.service` container or previous `kaede-qdrant.service`) first.
        let mut started_via_systemd = false;
        for unit in ["qdrant.service", "kaede-qdrant.service"] {
            if systemd_user_unit_exists(unit) {
                println!("Starting existing {unit}...");
                if Command::new("systemctl")
                    .args(["--user", "start", unit])
                    .status()
                    .is_ok_and(|s| s.success())
                {
                    started_via_systemd = true;
                    break;
                }
            }
        }

        if !started_via_systemd {
            let qdrant_bin = match find_in_path("qdrant") {
                Some(p) => {
                    println!("Found existing qdrant binary at {}", p.display());
                    p
                }
                None => {
                    let bin_dir = target_bin_dir()?;
                    download_and_install_qdrant(&bin_dir).await?
                }
            };

            let storage_dir = paths.data_dir.join("qdrant");
            let mut unit_started = false;
            if let Some(home) = std::env::var_os("HOME") {
                let sd_dir = PathBuf::from(home).join(".config/systemd/user");
                if install_qdrant_systemd_unit(&qdrant_bin, &storage_dir, &sd_dir).is_ok()
                    && probe_url_ok(&col_url, 800).await
                {
                    unit_started = true;
                }
            }
            if !unit_started && !probe_url_ok(&col_url, 500).await {
                // Systemd user session inactive (e.g., containers/headless shells): launch detached.
                std::fs::create_dir_all(&storage_dir)?;
                let log_path = paths.data_dir.join("qdrant.log");
                if let Ok(log_file) = std::fs::File::create(&log_path) {
                    let err_file = log_file.try_clone().unwrap_or(log_file);
                    let _ = Command::new(&qdrant_bin)
                        .current_dir(&storage_dir)
                        .env("QDRANT__STORAGE__STORAGE_PATH", &storage_dir)
                        .stdout(std::process::Stdio::null())
                        .stderr(err_file)
                        .spawn();
                }
            }
        }

        // Wait briefly for Qdrant HTTP listener to accept connections.
        let mut ready = false;
        for _ in 0..20 {
            if probe_url_ok(&col_url, 400).await {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
        if ready {
            println!("Qdrant: OK (listening at {})", cfg.qdrant_url);
        } else {
            println!(
                "Warning: Qdrant did not answer yet at {}; check `systemctl --user status kaede-qdrant` or `kaede doctor`.",
                cfg.qdrant_url
            );
        }
    }

    // Check neural embeddings (either running /embed daemon OR local FastEmbed cache).
    let prov = cfg.embed_provider.trim().to_ascii_lowercase();
    if prov == "fastembed" || prov == "http" || prov.is_empty() {
        let health_url = cfg
            .embed_url
            .strip_suffix("/embed")
            .map(|p| format!("{p}/health"))
            .unwrap_or_default();
        if !health_url.is_empty() && probe_url_ok(&health_url, 400).await {
            println!("Embedder: OK (reusing running daemon at {health_url})");
        } else if let Some(snap) =
            find_cached_snapshot(&fastembed_cache_root(), &cfg.embed_model)
        {
            println!(
                "Embedder: OK ({} cached at {})",
                cfg.embed_model,
                snap.display()
            );
        } else if prov == "fastembed" || prov.is_empty() {
            println!(
                "Downloading FastEmbed model {} (~612MB one-time cache)...",
                cfg.embed_model
            );
            let snap = ensure_model_files(&fastembed_cache_root(), &cfg.embed_model).await?;
            println!("Embedder: OK (cached at {})", snap.display());
        }
    }

    Ok(())
}

pub struct McpIntegrationStatus {
    pub agent_name: &'static str,
    pub config_path: PathBuf,
    pub configured: bool,
    pub server_name: Option<String>,
}

fn json_has_kaede_memory_mcp(root: &Value) -> Option<String> {
    let servers = root.get("mcpServers")?.as_object()?;
    for name in ["kaede-recall", "kaede-memory", "qdrant-memory"] {
        if servers.contains_key(name) {
            return Some(name.to_string());
        }
    }
    None
}

pub fn inspect_external_mcp_clients() -> Vec<McpIntegrationStatus> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let mut out = Vec::new();

    for (agent_name, rel) in [
        ("Claude Code", ".claude.json"),
        ("Antigravity / Gemini", ".gemini/config/mcp_config.json"),
        ("MiMo Code", ".config/mimocode/mimocode.json"),
        ("OpenCode", ".config/opencode/opencode.jsonc"),
    ] {
        let p = home.join(rel);
        if p.exists() {
            let server_name = std::fs::read_to_string(&p)
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| json_has_kaede_memory_mcp(&v))
                .or_else(|| {
                    std::fs::read_to_string(&p).ok().and_then(|raw| {
                        if raw.contains("kaede-recall") {
                            Some("kaede-recall".to_string())
                        } else if raw.contains("kaede-memory") {
                            Some("kaede-memory".to_string())
                        } else {
                            None
                        }
                    })
                });
            out.push(McpIntegrationStatus {
                agent_name,
                config_path: p,
                configured: server_name.is_some(),
                server_name,
            });
        }
    }

    let codex_cfg = home.join(".codex/config.toml");
    if codex_cfg.exists() {
        let server_name = std::fs::read_to_string(&codex_cfg).ok().and_then(|raw| {
            if raw.contains("kaede-recall") {
                Some("kaede-recall".to_string())
            } else if raw.contains("kaede-memory") {
                Some("kaede-memory".to_string())
            } else {
                None
            }
        });
        out.push(McpIntegrationStatus {
            agent_name: "Codex",
            config_path: codex_cfg,
            configured: server_name.is_some(),
            server_name,
        });
    }

    out
}

/// Register `kaede memory mcp` in detected external AI agents (Claude Code, Codex,
/// Antigravity, MiMo Code) if they do not already have Kaede Memory MCP configured.
/// Never touches Kaede Agent's own `config.toml` (`[mcp.servers]`), because Kaede
/// accesses memory natively near its core.
pub fn configure_external_mcp_clients(kaede_exe: &str) -> anyhow::Result<Vec<String>> {
    let statuses = inspect_external_mcp_clients();
    let mut actions = Vec::new();
    for st in statuses {
        if st.configured {
            actions.push(format!(
                "{}: already configured via '{}'",
                st.agent_name,
                st.server_name.as_deref().unwrap_or("mcp")
            ));
            continue;
        }
        let path = &st.config_path;
        if path.extension().and_then(|e| e.to_str()) == Some("jsonc") {
            actions.push(format!(
                "{}: detected {} (JSONC comments preserved; add `\"kaede-memory\": {{\"command\": \"{kaede_exe}\", \"args\": [\"memory\", \"mcp\"]}}` manually if needed)",
                st.agent_name,
                path.display()
            ));
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            let mut raw = std::fs::read_to_string(path)?;
            if !raw.ends_with('\n') {
                raw.push('\n');
            }
            raw.push_str(&format!(
                "\n[mcp_servers.kaede-memory]\ncommand = {cmd}\nargs = [\"memory\", \"mcp\"]\n",
                cmd = serde_json::to_string(kaede_exe)?
            ));
            std::fs::write(path, raw)?;
            actions.push(format!("{}: added [mcp_servers.kaede-memory] to {}", st.agent_name, path.display()));
            continue;
        }

        let raw = std::fs::read_to_string(path)?;
        let mut root: Value = serde_json::from_str(&raw)
            .with_context(|| format!("invalid JSON in {}", path.display()))?;
        let obj = root
            .as_object_mut()
            .with_context(|| format!("expected JSON object in {}", path.display()))?;
        let servers = obj
            .entry("mcpServers")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .with_context(|| format!("expected object mcpServers in {}", path.display()))?;
        servers.insert(
            "kaede-memory".to_string(),
            json!({
                "command": kaede_exe,
                "args": ["memory", "mcp"],
            }),
        );
        std::fs::write(path, serde_json::to_string_pretty(&root)?)?;
        actions.push(format!(
            "{}: added kaede-memory MCP to {}",
            st.agent_name,
            path.display()
        ));
    }
    Ok(actions)
}
