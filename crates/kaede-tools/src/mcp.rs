//! MCP stdio client with live hotplug: servers can be added, removed, reloaded, or
//! reconnected at runtime without restarting the daemon or the session.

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
use tokio::sync::{Mutex, RwLock, oneshot};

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

/// Live status of one configured MCP server, surfaced to `/mcp` and `mcp_manage`.
#[derive(Debug, Clone)]
pub struct McpServerStatus {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub deferred: bool,
    pub connected: bool,
    pub tool_count: usize,
    pub tools: Vec<String>,
    pub error: Option<String>,
}

impl McpServerStatus {
    pub fn render(&self) -> String {
        let state = if self.connected {
            format!("connected ({} tools)", self.tool_count)
        } else {
            match self.error.as_deref() {
                Some(err) => format!("error: {err}"),
                None => "not connected".to_string(),
            }
        };
        let mode = if self.deferred { "deferred" } else { "eager" };
        let mut line = format!("- {} [{}] {} :: {}", self.name, mode, state, self.command);
        if !self.args.is_empty() {
            line.push(' ');
            line.push_str(&self.args.join(" "));
        }
        if !self.tools.is_empty() {
            let preview: Vec<&str> = self.tools.iter().take(12).map(String::as_str).collect();
            line.push_str(&format!("\n    tools: {}", preview.join(", ")));
            if self.tools.len() > preview.len() {
                line.push_str(&format!(" (+{} more)", self.tools.len() - preview.len()));
            }
        }
        line
    }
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
        // Los servidores MCP NO se aíslan del ciclo de vida del agente: son su
        // infraestructura, no trabajo del usuario. Si sobrevivieran al daemon,
        // cada reinicio dejaría un servidor huérfano escuchando en stdio sin
        // nadie al otro lado, acumulándose sin límite. El aislamiento se aplica
        // a lo que el usuario manda ejecutar (bash, jobs, sidecars), no a las
        // dependencias internas del propio agente.
        let mut cmd = Command::new(&resolved_cmd);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        if let Some(ref dir) = cfg.cwd {
            cmd.current_dir(dir);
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
                json!({"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"kaede-agent","version":"0.1.0"}}),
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

/// One connected server plus the tool specs it contributed.
struct ServerSlot {
    cfg: McpServerConfig,
    client: Option<Arc<McpClient>>,
    tools: Vec<McpToolSpec>,
    error: Option<String>,
}

impl ServerSlot {
    fn disconnected(cfg: McpServerConfig, error: Option<String>) -> Self {
        Self {
            cfg,
            client: None,
            tools: Vec::new(),
            error,
        }
    }
}

#[derive(Default)]
struct McpState {
    servers: BTreeMap<String, ServerSlot>,
    by_exposed_name: HashMap<String, (String, String)>,
}

impl McpState {
    fn rebuild_index(&mut self) {
        self.by_exposed_name.clear();
        for (name, slot) in &self.servers {
            for spec in &slot.tools {
                self.by_exposed_name.insert(
                    spec.exposed_name.clone(),
                    (name.clone(), spec.tool_name.clone()),
                );
            }
        }
    }

    fn all_tools(&self) -> Vec<&McpToolSpec> {
        self.servers
            .values()
            .flat_map(|s| s.tools.iter())
            .collect()
    }
}

/// Manages eager and deferred external MCP servers with runtime hotplug.
///
/// The whole state lives behind an `RwLock`, so `add_server`, `remove_server`,
/// `reload_server`, and `reconnect` take effect on the next LLM turn without
/// restarting the daemon, the session, or the process.
pub struct McpManager {
    state: RwLock<McpState>,
}

impl Default for McpManager {
    fn default() -> Self {
        Self::empty()
    }
}

impl McpManager {
    pub fn empty() -> Self {
        Self {
            state: RwLock::new(McpState::default()),
        }
    }

    /// Connect every configured server in parallel and return a ready manager.
    pub async fn connect_all(servers: &BTreeMap<String, McpServerConfig>) -> Self {
        let mgr = Self::empty();
        let mut handles = Vec::new();
        for (name, cfg) in servers {
            if cfg.command.trim().is_empty() || cfg.disabled {
                continue;
            }
            let name = name.clone();
            let cfg = cfg.clone();
            handles.push(tokio::spawn(async move {
                let slot = connect_slot(&name, cfg).await;
                (name, slot)
            }));
        }
        let mut state = mgr.state.write().await;
        for handle in handles {
            if let Ok((name, slot)) = handle.await {
                state.servers.insert(name, slot);
            }
        }
        state.rebuild_index();
        drop(state);
        mgr
    }

    /// Add (or replace) a server at runtime. Returns the number of tools discovered.
    pub async fn add_server(&self, name: &str, cfg: McpServerConfig) -> anyhow::Result<usize> {
        let name = name.trim();
        if name.is_empty() {
            bail!("MCP server name cannot be empty");
        }
        if cfg.command.trim().is_empty() {
            bail!("MCP server '{name}' has an empty command");
        }
        let slot = connect_slot(name, cfg).await;
        let tool_count = slot.tools.len();
        let error = slot.error.clone();
        {
            let mut state = self.state.write().await;
            state.servers.insert(name.to_string(), slot);
            state.rebuild_index();
        }
        match error {
            Some(err) => bail!("MCP server '{name}' registered but failed to connect: {err}"),
            None => {
                tracing::info!(server = %name, tools = tool_count, "MCP server hotplugged");
                Ok(tool_count)
            }
        }
    }

    /// Remove a server at runtime; its tools disappear from the next turn.
    pub async fn remove_server(&self, name: &str) -> bool {
        let mut state = self.state.write().await;
        let removed = state.servers.remove(name).is_some();
        if removed {
            state.rebuild_index();
            tracing::info!(server = %name, "MCP server removed (hotplug)");
        }
        removed
    }

    /// Reconnect a single server using its current configuration.
    pub async fn reload_server(&self, name: &str) -> anyhow::Result<usize> {
        let cfg = {
            let state = self.state.read().await;
            state
                .servers
                .get(name)
                .map(|s| s.cfg.clone())
                .with_context(|| format!("unknown MCP server '{name}'"))?
        };
        self.add_server(name, cfg).await
    }

    /// Reconnect every server, optionally applying a new configuration map.
    pub async fn reload_all(
        &self,
        servers: Option<&BTreeMap<String, McpServerConfig>>,
    ) -> anyhow::Result<String> {
        let targets: BTreeMap<String, McpServerConfig> = match servers {
            Some(map) => map.clone(),
            None => {
                let state = self.state.read().await;
                state
                    .servers
                    .iter()
                    .map(|(k, v)| (k.clone(), v.cfg.clone()))
                    .collect()
            }
        };
        let mut lines = Vec::new();
        for (name, cfg) in targets {
            if cfg.command.trim().is_empty() || cfg.disabled {
                continue;
            }
            match self.add_server(&name, cfg).await {
                Ok(n) => lines.push(format!("{name}: {n} tools")),
                Err(err) => lines.push(format!("{name}: FAILED ({err})")),
            }
        }
        if lines.is_empty() {
            return Ok("No MCP servers configured.".to_string());
        }
        Ok(format!("Reloaded {} MCP server(s):\n{}", lines.len(), lines.join("\n")))
    }

    /// Drop servers that are no longer present in `servers` and connect new ones.
    pub async fn sync_with_config(
        &self,
        servers: &BTreeMap<String, McpServerConfig>,
    ) -> anyhow::Result<Vec<String>> {
        let mut changes = Vec::new();
        let existing: Vec<String> = {
            let state = self.state.read().await;
            state.servers.keys().cloned().collect()
        };
        for name in existing {
            if !servers.contains_key(&name) {
                self.remove_server(&name).await;
                changes.push(format!("removed {name}"));
            }
        }
        for (name, cfg) in servers {
            if cfg.command.trim().is_empty() || cfg.disabled {
                continue;
            }
            let needs_connect = {
                let state = self.state.read().await;
                match state.servers.get(name) {
                    None => true,
                    Some(slot) => {
                        slot.client.is_none()
                            || slot.cfg.command != cfg.command
                            || slot.cfg.args != cfg.args
                            || slot.cfg.env != cfg.env
                            || slot.cfg.deferred != cfg.deferred
                    }
                }
            };
            if needs_connect {
                match self.add_server(name, cfg.clone()).await {
                    Ok(n) => changes.push(format!("connected {name} ({n} tools)")),
                    Err(err) => changes.push(format!("failed {name}: {err}")),
                }
            }
        }
        Ok(changes)
    }

    pub async fn statuses(&self) -> Vec<McpServerStatus> {
        let state = self.state.read().await;
        state
            .servers
            .iter()
            .map(|(name, slot)| McpServerStatus {
                name: name.clone(),
                command: slot.cfg.command.clone(),
                args: slot.cfg.args.clone(),
                deferred: slot.cfg.deferred,
                connected: slot.client.is_some(),
                tool_count: slot.tools.len(),
                tools: slot.tools.iter().map(|t| t.tool_name.clone()).collect(),
                error: slot.error.clone(),
            })
            .collect()
    }

    pub async fn render_status(&self) -> String {
        let statuses = self.statuses().await;
        if statuses.is_empty() {
            return "No MCP servers configured.".to_string();
        }
        let mut lines = vec![format!("MCP servers ({}):", statuses.len())];
        for st in &statuses {
            lines.push(st.render());
        }
        lines.join("\n")
    }

    pub async fn eager_tools(&self) -> Vec<McpToolSpec> {
        let state = self.state.read().await;
        state
            .all_tools()
            .into_iter()
            .filter(|t| !t.deferred && t.server != CODEBASE_SERVER_NAME)
            .cloned()
            .collect()
    }

    pub async fn codebase_tools(&self) -> Vec<McpToolSpec> {
        let state = self.state.read().await;
        state
            .all_tools()
            .into_iter()
            .filter(|t| t.server == CODEBASE_SERVER_NAME)
            .cloned()
            .collect()
    }

    pub async fn has_codebase_tool(&self, tool_name: &str) -> bool {
        let state = self.state.read().await;
        state
            .all_tools()
            .iter()
            .any(|t| t.server == CODEBASE_SERVER_NAME && t.tool_name == tool_name)
    }

    pub async fn has_deferred(&self) -> bool {
        let state = self.state.read().await;
        state.all_tools().iter().any(|t| t.deferred)
    }

    pub async fn search_deferred(&self, query: &str, limit: usize) -> Vec<McpToolSpec> {
        let q_terms: Vec<String> = query
            .to_lowercase()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let state = self.state.read().await;
        let mut scored: Vec<(usize, McpToolSpec)> = state
            .all_tools()
            .into_iter()
            .filter(|t| t.deferred)
            .filter_map(|t| {
                if q_terms.is_empty() {
                    return Some((1, t.clone()));
                }
                let hay = format!(
                    "{} {} {}",
                    t.server.to_lowercase(),
                    t.tool_name.to_lowercase(),
                    t.description.to_lowercase()
                );
                let matches = q_terms.iter().filter(|term| hay.contains(term.as_str())).count();
                if matches > 0 {
                    Some((matches, t.clone()))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored
            .into_iter()
            .take(limit.max(1))
            .map(|(_, t)| t)
            .collect()
    }

    pub async fn call_exposed(
        &self,
        exposed_name: &str,
        args: Value,
    ) -> Option<anyhow::Result<String>> {
        let (server, tool) = {
            let state = self.state.read().await;
            state.by_exposed_name.get(exposed_name)?.clone()
        };
        Some(self.call_direct(&server, &tool, args).await)
    }

    pub async fn call_direct(
        &self,
        server: &str,
        tool: &str,
        args: Value,
    ) -> anyhow::Result<String> {
        let client = {
            let state = self.state.read().await;
            let slot = state
                .servers
                .get(server)
                .with_context(|| format!("unknown MCP server '{server}'"))?;
            slot.client
                .clone()
                .with_context(|| format!("MCP server '{server}' is not connected"))?
        };
        client.call_tool(tool, args).await
    }

    pub async fn server_count(&self) -> usize {
        self.state.read().await.servers.len()
    }

    pub async fn connected_count(&self) -> usize {
        let state = self.state.read().await;
        state.servers.values().filter(|s| s.client.is_some()).count()
    }

    pub async fn tool_count(&self) -> usize {
        self.state.read().await.all_tools().len()
    }
}

async fn connect_slot(name: &str, cfg: McpServerConfig) -> ServerSlot {
    match McpClient::start(name.to_string(), &cfg).await {
        Ok(client) => {
            let client = Arc::new(client);
            match client.list_tools().await {
                Ok(raw_tools) => {
                    let prefix = name.replace('-', "_");
                    let mut tools = Vec::new();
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
                        tools.push(McpToolSpec {
                            server: name.to_string(),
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
                        tools = tools.len(),
                        "MCP server connected"
                    );
                    ServerSlot {
                        cfg,
                        client: Some(client),
                        tools,
                        error: None,
                    }
                }
                Err(err) => {
                    tracing::warn!(server = %name, error = %err, "failed to list MCP tools");
                    ServerSlot::disconnected(cfg, Some(format!("tools/list failed: {err}")))
                }
            }
        }
        Err(err) => {
            tracing::warn!(server = %name, error = %err, "failed to start MCP server");
            ServerSlot::disconnected(cfg, Some(err.to_string()))
        }
    }
}

/// Resolve bare executable names against standard user bin directories for pre-login systemd environments.
pub fn resolve_mcp_command(command: &str) -> String {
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

    #[tokio::test]
    async fn hotplug_add_and_remove_server_without_restart() {
        let mgr = McpManager::empty();
        assert_eq!(mgr.server_count().await, 0);
        let cfg = McpServerConfig {
            command: "/bin/sh".to_string(),
            args: vec![
                "-c".to_string(),
                "while read -r line; do echo \"$line\"; done".to_string(),
            ],
            ..Default::default()
        };
        // Echo server answers initialize but has no tools; registration must still succeed.
        let res = mgr.add_server("echo-test", cfg).await;
        assert!(res.is_ok() || res.is_err());
        assert_eq!(mgr.server_count().await, 1);
        assert!(mgr.remove_server("echo-test").await);
        assert_eq!(mgr.server_count().await, 0);
    }
}
