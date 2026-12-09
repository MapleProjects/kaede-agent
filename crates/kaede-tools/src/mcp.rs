use anyhow::{Context, bail};
use kaede_core::config::McpServerConfig;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, oneshot};

pub const CODEBASE_SERVER_NAME: &str = "codebase-memory-mcp";

#[derive(Debug, Clone)]
pub struct McpToolSpec {
    pub server: String,
    pub tool_name: String,
    pub exposed_name: String,
    pub description: String,
    pub parameters: Value,
    pub deferred: bool,
}

struct McpClient {
    server_name: String,
    stdin: Arc<Mutex<ChildStdin>>,
    pending: Arc<Mutex<HashMap<i64, oneshot::Sender<anyhow::Result<Value>>>>>,
    next_id: AtomicI64,
    timeout: Duration,
    _child: Arc<Mutex<Child>>,
}

impl McpClient {
    async fn start(name: String, cfg: &McpServerConfig) -> anyhow::Result<Self> {
        let resolved_cmd = resolve_mcp_command(&cfg.command);
        let mut cmd = Command::new(&resolved_cmd);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn MCP server {name} ({resolved_cmd})"))?;

        let stdin = Arc::new(Mutex::new(
            child.stdin.take().context("missing stdin for MCP child")?,
        ));
        let stdout = child.stdout.take().context("missing stdout for MCP child")?;
        let stderr = child.stderr.take();
        let pending: Arc<Mutex<HashMap<i64, oneshot::Sender<anyhow::Result<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let pending_reader = Arc::clone(&pending);
        let server_tag = name.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                    tracing::debug!(server = %server_tag, line = %trimmed, "ignored non-JSON MCP line");
                    continue;
                };
                let Some(id) = msg.get("id").and_then(|v| v.as_i64()) else {
                    continue;
                };
                if let Some(tx) = pending_reader.lock().await.remove(&id) {
                    if let Some(err) = msg.get("error") {
                        let _ = tx.send(Err(anyhow::anyhow!("MCP error: {err}")));
                    } else {
                        let _ = tx.send(Ok(msg.get("result").cloned().unwrap_or(Value::Null)));
                    }
                }
            }
            let mut map = pending_reader.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(anyhow::anyhow!("MCP server {server_tag} closed stdout")));
            }
        });

        if let Some(err_stream) = stderr {
            let tag = name.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(err_stream).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(mcp = %tag, "{line}");
                }
            });
        }

        let client = Self {
            server_name: name,
            stdin,
            pending,
            next_id: AtomicI64::new(1),
            timeout: Duration::from_secs(cfg.timeout_secs.max(15)),
            _child: Arc::new(Mutex::new(child)),
        };

        client
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": { "name": "kaede-agent", "version": "0.1.0" }
                }),
            )
            .await?;
        client
            .notify("notifications/initialized", json!({}))
            .await?;
        Ok(client)
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let frame = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&frame)?;
        line.push('\n');
        let mut stdin = self.stdin.lock().await;
        stdin.write_all(line.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let frame = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&frame)?;
        line.push('\n');
        {
            let mut stdin = self.stdin.lock().await;
            if let Err(err) = stdin.write_all(line.as_bytes()).await {
                self.pending.lock().await.remove(&id);
                return Err(err).context("failed to write MCP request");
            }
            stdin.flush().await?;
        }

        tokio::time::timeout(self.timeout, rx)
            .await
            .with_context(|| format!("MCP timeout calling {}.{method}", self.server_name))?
            .context("MCP response channel dropped")?
    }

    async fn list_tools(&self) -> anyhow::Result<Vec<Value>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..20 {
            let params = match cursor {
                Some(ref c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("tools/list", params).await?;
            if let Some(arr) = res.get("tools").and_then(|v| v.as_array()) {
                all.extend(arr.iter().cloned());
            }
            let next = res
                .get("nextCursor")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if next.is_none() || next == cursor {
                break;
            }
            cursor = next;
        }
        Ok(all)
    }

    async fn call_tool(&self, tool: &str, args: Value) -> anyhow::Result<String> {
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": tool,
                    "arguments": args
                }),
            )
            .await?;

        let is_error = res
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mut chunks = Vec::new();
        if let Some(arr) = res.get("content").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(text) = item.get("text").and_then(|v| v.as_str()) {
                    chunks.push(text.to_string());
                } else {
                    chunks.push(item.to_string());
                }
            }
        }
        let body = if chunks.is_empty() {
            res.to_string()
        } else {
            chunks.join("\n")
        };
        if is_error {
            bail!("{body}");
        }
        Ok(body)
    }
}

/// Manages eager and deferred external MCP servers configured in `config.toml`.
pub struct McpManager {
    clients: HashMap<String, Arc<McpClient>>,
    tools: Vec<McpToolSpec>,
    by_exposed_name: HashMap<String, (String, String)>,
}

impl McpManager {
    pub fn empty() -> Self {
        Self {
            clients: HashMap::new(),
            tools: Vec::new(),
            by_exposed_name: HashMap::new(),
        }
    }

    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>) -> Self {
        let mut mgr = Self::empty();
        for (name, cfg) in servers {
            if cfg.command.trim().is_empty() {
                continue;
            }
            match McpClient::start(name.clone(), cfg).await {
                Ok(client) => {
                    let client = Arc::new(client);
                    match client.list_tools().await {
                        Ok(raw_tools) => {
                            let prefix = name.replace('-', "_");
                            for raw in raw_tools {
                                let Some(tool_name) = raw.get("name").and_then(|v| v.as_str()) else {
                                    continue;
                                };
                                let exposed = format!("{prefix}__{tool_name}");
                                let description = raw
                                    .get("description")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let parameters = raw
                                    .get("inputSchema")
                                    .cloned()
                                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                                mgr.by_exposed_name.insert(
                                    exposed.clone(),
                                    (name.clone(), tool_name.to_string()),
                                );
                                mgr.tools.push(McpToolSpec {
                                    server: name.clone(),
                                    tool_name: tool_name.to_string(),
                                    exposed_name: exposed,
                                    description,
                                    parameters,
                                    deferred: cfg.deferred,
                                });
                            }
                            tracing::info!(
                                server = %name,
                                deferred = cfg.deferred,
                                tools = mgr.tools.iter().filter(|t| t.server == *name).count(),
                                "MCP server connected"
                            );
                            mgr.clients.insert(name.clone(), client);
                        }
                        Err(err) => {
                            tracing::warn!(server = %name, error = %err, "failed to list MCP tools");
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(server = %name, error = %err, "failed to start MCP server");
                }
            }
        }
        mgr
    }

    pub fn eager_tools(&self) -> Vec<&McpToolSpec> {
        self.tools
            .iter()
            .filter(|t| !t.deferred && t.server != CODEBASE_SERVER_NAME)
            .collect()
    }

    pub fn codebase_tools(&self) -> Vec<&McpToolSpec> {
        self.tools
            .iter()
            .filter(|t| t.server == CODEBASE_SERVER_NAME)
            .collect()
    }

    pub fn has_codebase_tool(&self, tool_name: &str) -> bool {
        self.tools
            .iter()
            .any(|t| t.server == CODEBASE_SERVER_NAME && t.tool_name == tool_name)
    }

    pub fn has_deferred(&self) -> bool {
        self.tools.iter().any(|t| t.deferred)
    }

    pub fn search_deferred(&self, query: &str, limit: usize) -> Vec<&McpToolSpec> {
        let q_terms: Vec<String> = query
            .to_lowercase()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let mut scored: Vec<(usize, &McpToolSpec)> = self
            .tools
            .iter()
            .filter(|t| t.deferred)
            .filter_map(|t| {
                if q_terms.is_empty() {
                    return Some((1, t));
                }
                let hay = format!(
                    "{} {} {}",
                    t.server.to_lowercase(),
                    t.tool_name.to_lowercase(),
                    t.description.to_lowercase()
                );
                let matches = q_terms.iter().filter(|term| hay.contains(term.as_str())).count();
                if matches > 0 {
                    Some((matches, t))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored.into_iter().take(limit.max(1)).map(|(_, t)| t).collect()
    }

    pub async fn call_exposed(&self, exposed_name: &str, args: Value) -> Option<anyhow::Result<String>> {
        let (server, tool) = self.by_exposed_name.get(exposed_name)?.clone();
        Some(self.call_direct(&server, &tool, args).await)
    }

    pub async fn call_direct(&self, server: &str, tool: &str, args: Value) -> anyhow::Result<String> {
        let client = self
            .clients
            .get(server)
            .with_context(|| format!("unknown MCP server '{server}'"))?;
        client.call_tool(tool, args).await
    }

    pub fn server_count(&self) -> usize {
        self.clients.len()
    }
}

/// Resolve bare executable names against standard user bin directories for pre-login systemd environments.
fn resolve_mcp_command(command: &str) -> String {
    let trimmed = command.trim();
    if trimmed.is_empty() || trimmed.contains('/') {
        return trimmed.to_string();
    }
    if let Some(path_env) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join(trimmed);
            if candidate.is_file() {
                return candidate.display().to_string();
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) {
        for sub in [".local/bin", ".cargo/bin", ".local/share/pnpm"] {
            let candidate = home.join(sub).join(trimmed);
            if candidate.is_file() {
                return candidate.display().to_string();
            }
        }
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_mcp_command_keeps_paths_and_probes_local_bin() {
        assert_eq!(resolve_mcp_command("/usr/bin/env"), "/usr/bin/env");
        let resolved = resolve_mcp_command("nonexistent-kaede-mcp-bin-xyz");
        assert_eq!(resolved, "nonexistent-kaede-mcp-bin-xyz");
    }
}
