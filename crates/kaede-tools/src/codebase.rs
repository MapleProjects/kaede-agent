//! Native codebase-intelligence layer.
//!
//! `codebase-memory-mcp` is normally reached through the MCP stdio transport, but the
//! daemon also keeps a direct HTTP path to the same server so graph queries keep working
//! when the MCP child dies, is being hotplugged, or the tool schema is not loaded yet.
//!
//! Resolution order for every codebase tool call:
//! 1. MCP stdio (`codebase-memory-mcp` server, native tool names).
//! 2. Direct HTTP JSON-RPC against the server's HTTP endpoint (`KAEDE_CODEBASE_URL`,
//!    default `http://127.0.0.1:7474/mcp`).
//! 3. Actionable error telling the model how to recover (start server / index repo).

use anyhow::{Context, bail};
use serde_json::{Value, json};
use std::time::Duration;

/// Default HTTP endpoint exposed by `codebase-memory-mcp serve --http`.
pub const DEFAULT_CODEBASE_URL: &str = "http://127.0.0.1:7474/mcp";

/// Tools that must never be routed to the HTTP fallback (destructive / project lifecycle).
const WRITE_TOOLS: &[&str] = &["delete_project", "index_repository"];

/// Resolve the configured codebase HTTP endpoint.
pub fn codebase_url() -> String {
    std::env::var("KAEDE_CODEBASE_URL")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_CODEBASE_URL.to_string())
}

/// True when the tool name belongs to the codebase graph toolset.
pub fn is_codebase_tool(name: &str) -> bool {
    matches!(
        name,
        "get_architecture"
            | "search_graph"
            | "trace_path"
            | "query_graph"
            | "get_code_snippet"
            | "search_code"
            | "index_repository"
            | "index_status"
            | "list_projects"
            | "delete_project"
            | "detect_changes"
            | "ingest_traces"
            | "manage_adr"
            | "get_graph_schema"
    )
}

/// Call a codebase tool over HTTP JSON-RPC (`tools/call`).
pub async fn call_http(tool: &str, args: Value) -> anyhow::Result<String> {
    if WRITE_TOOLS.contains(&tool) {
        bail!("tool '{tool}' is not available over the HTTP fallback; use the MCP transport");
    }
    let url = codebase_url();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()?;
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": tool, "arguments": args }
    });
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("codebase HTTP endpoint unreachable at {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("codebase HTTP {status}: {}", text.chars().take(400).collect::<String>());
    }
    let parsed: Value = serde_json::from_str(&text)
        .with_context(|| format!("invalid JSON from codebase endpoint: {}", text.chars().take(200).collect::<String>()))?;
    if let Some(err) = parsed.get("error") {
        bail!("codebase error: {err}");
    }
    let result = parsed.get("result").cloned().unwrap_or(Value::Null);
    let is_error = result
        .get("isError")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut chunks = Vec::new();
    if let Some(arr) = result.get("content").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                chunks.push(t.to_string());
            } else {
                chunks.push(item.to_string());
            }
        }
    }
    let body_text = if chunks.is_empty() {
        result.to_string()
    } else {
        chunks.join("\n")
    };
    if is_error {
        bail!("{body_text}");
    }
    Ok(body_text)
}

/// Probe the HTTP endpoint; returns the server banner when reachable.
pub async fn probe_http() -> Option<String> {
    let url = codebase_url();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .ok()?;
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    });
    let resp = client.post(&url).json(&body).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let parsed: Value = resp.json().await.ok()?;
    let count = parsed
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    Some(format!("{url} ({count} tools)"))
}

/// Build the recovery hint appended to codebase tool failures.
pub fn recovery_hint() -> String {
    format!(
        "Codebase graph unavailable. Recover with one of:\n\
         1. `mcp_manage` action=reload name=codebase-memory-mcp (hotplug reconnect, no restart).\n\
         2. `bash` -> `codebase-memory-mcp serve --http --port 7474 &` then retry (HTTP fallback at {}).\n\
         3. `index_repository` on the workspace root if the project was never indexed.",
        codebase_url()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_codebase_tools() {
        assert!(is_codebase_tool("search_graph"));
        assert!(is_codebase_tool("get_architecture"));
        assert!(!is_codebase_tool("bash"));
    }

    #[test]
    fn write_tools_are_blocked_on_http_fallback() {
        assert!(WRITE_TOOLS.contains(&"delete_project"));
    }
}
