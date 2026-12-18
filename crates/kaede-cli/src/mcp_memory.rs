use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_memory::contains_possible_secret;
use kaede_memory::types::{DeleteRequest, RecallRequest, UpdateRequest, WriteRequest};
use kaede_memory::KaedeMemory;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const PROTOCOL_VERSION: &str = "2025-06-18";

fn split_csv(val: Option<&Value>) -> Vec<String> {
    let Some(v) = val else {
        return Vec::new();
    };
    if let Some(s) = v.as_str() {
        return s
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect();
    }
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|x| x.as_str())
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect();
    }
    Vec::new()
}

fn tool_schemas(read_only: bool) -> Vec<Value> {
    let mut tools = vec![json!({
        "name": "memory-recall",
        "description": "Search long-term Kaede Memory (facts, preferences, decisions, problems, procedures, workflows, docs) backed by Qdrant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": { "type": ["string", "null"], "description": "Search query in natural words (optional if ids is set)" },
                "kinds": { "type": ["string", "null"], "description": "Comma-separated: fact,preference,profile,decision,problem,procedure,workflow,trace,doc" },
                "scope": { "type": ["string", "null"], "description": "Exact scope filter: global or project:<id>" },
                "project": { "type": ["string", "null"], "description": "Project id filter" },
                "limit": { "type": "integer", "default": 5 },
                "max_chars": { "type": "integer", "default": 3000 },
                "walk_depth": { "type": "integer", "default": 0 },
                "include_superseded": { "type": "boolean", "default": false },
                "ids": { "type": ["string", "null"], "description": "Comma-separated IDs to open directly" }
            }
        }
    })];

    if !read_only {
        tools.push(json!({
            "name": "memory-write",
            "description": "Store one durable memory or workflow in Kaede Memory. Dedupes, links, and supersedes in one call.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "description": "fact, preference, profile, decision, problem, procedure, workflow, trace, or doc" },
                    "text": { "type": "string", "description": "Self-contained memory body" },
                    "summary": { "type": ["string", "null"], "description": "One-line trigger summary" },
                    "scope": { "type": "string", "default": "global" },
                    "project": { "type": ["string", "null"] },
                    "tags": { "type": ["string", "null"], "description": "Comma-separated tags" },
                    "entities": { "type": ["string", "null"], "description": "Comma-separated aliases/entities" },
                    "links": { "type": ["string", "null"], "description": "Comma-separated edges, e.g. fixed_by:<id>" },
                    "supersedes_id": { "type": ["string", "null"] },
                    "source": { "type": ["string", "null"] }
                },
                "required": ["kind", "text"]
            }
        }));
        tools.push(json!({
            "name": "memory-update",
            "description": "Edit a stored memory in place by point_id (text, summary, tags, entities).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "point_id": { "type": "string" },
                    "text": { "type": ["string", "null"] },
                    "summary": { "type": ["string", "null"] },
                    "tags": { "type": ["string", "null"] },
                    "entities": { "type": ["string", "null"] }
                },
                "required": ["point_id"]
            }
        }));
        tools.push(json!({
            "name": "memory-delete",
            "description": "Delete a memory by exact point_id or semantic query, with dry_run support.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "point_id": { "type": ["string", "null"] },
                    "query": { "type": ["string", "null"] },
                    "limit": { "type": "integer", "default": 1 },
                    "score_threshold": { "type": ["number", "null"] },
                    "dry_run": { "type": "boolean", "default": false }
                }
            }
        }));
    }
    tools
}

async fn execute_tool(
    mem: &KaedeMemory,
    name: &str,
    args: &Value,
    read_only: bool,
) -> (String, bool) {
    if read_only && matches!(name, "memory-write" | "memory-update" | "memory-delete") {
        return (
            "Kaede Memory MCP server is running in read-only mode.".to_string(),
            true,
        );
    }

    match name {
        "memory-recall" => {
            let ids = split_csv(args.get("ids"));
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if ids.is_empty() && query.is_none() {
                return ("Provide a 'query' or comma-separated 'ids'.".to_string(), false);
            }
            let kinds = split_csv(args.get("kinds"));
            let req = RecallRequest {
                query,
                kinds: if kinds.is_empty() { None } else { Some(kinds) },
                scope: args.get("scope").and_then(|v| v.as_str()).map(str::to_string),
                project: args.get("project").and_then(|v| v.as_str()).map(str::to_string),
                limit: args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize,
                max_chars: args.get("max_chars").and_then(|v| v.as_u64()).unwrap_or(3000) as usize,
                walk_depth: args.get("walk_depth").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                include_superseded: args
                    .get("include_superseded")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                ids: if ids.is_empty() { None } else { Some(ids) },
            };
            match mem.recall(&req).await {
                Ok(text) => (text, false),
                Err(err) => (format!("memory-recall error: {err:#}"), true),
            }
        }
        "memory-write" => {
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if kind.is_empty() || text.trim().is_empty() {
                return ("'kind' and non-empty 'text' are required.".to_string(), true);
            }
            if let Some(secret_kind) = contains_possible_secret(&text) {
                return (
                    format!(
                        "Refused memory-write: detected possible plaintext secret ({secret_kind}). Store secrets inside Kaede Credential Vault instead."
                    ),
                    true,
                );
            }
            let req = WriteRequest {
                kind: kind.clone(),
                text,
                summary: args.get("summary").and_then(|v| v.as_str()).map(str::to_string),
                scope: args
                    .get("scope")
                    .and_then(|v| v.as_str())
                    .unwrap_or("global")
                    .to_string(),
                project: args.get("project").and_then(|v| v.as_str()).map(str::to_string),
                tags: split_csv(args.get("tags")),
                entities: split_csv(args.get("entities")),
                links: split_csv(args.get("links")),
                supersedes_id: args
                    .get("supersedes_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                source: args
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .or_else(|| Some("mcp".to_string())),
            };
            match mem.write_node(req).await {
                Ok(res) => {
                    let msg = if res.duplicate {
                        format!("Already stored, id={}", res.id)
                    } else {
                        format!("Stored {kind}, id={}", res.id)
                    };
                    (msg, false)
                }
                Err(err) => (format!("memory-write error: {err:#}"), true),
            }
        }
        "memory-update" => {
            let point_id = args
                .get("point_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if point_id.is_empty() {
                return ("'point_id' is required.".to_string(), true);
            }
            let text = args.get("text").and_then(|v| v.as_str()).map(str::to_string);
            if let Some(ref body) = text
                && let Some(secret_kind) = contains_possible_secret(body)
            {
                return (
                    format!(
                        "Refused memory-update: detected possible plaintext secret ({secret_kind})."
                    ),
                    true,
                );
            }
            let req = UpdateRequest {
                point_id: point_id.clone(),
                text,
                summary: args.get("summary").and_then(|v| v.as_str()).map(str::to_string),
                tags: args.get("tags").map(|v| split_csv(Some(v))),
                entities: args.get("entities").map(|v| split_csv(Some(v))),
            };
            match mem.update_node(req).await {
                Ok(Some(kind)) => (format!("Updated {kind}, id={point_id}"), false),
                Ok(None) => (format!("No memory with id '{point_id}'."), false),
                Err(err) => (format!("memory-update error: {err:#}"), true),
            }
        }
        "memory-delete" => {
            let point_id = args
                .get("point_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let dry_run = args
                .get("dry_run")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let req = DeleteRequest {
                point_id: point_id.clone(),
                query: query.clone(),
                limit: args.get("limit").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                score_threshold: args
                    .get("score_threshold")
                    .and_then(|v| v.as_f64())
                    .map(|f| f as f32),
                dry_run,
            };
            match mem.delete_nodes(req).await {
                Ok(hits) if hits.is_empty() => {
                    let target = point_id.or(query).unwrap_or_default();
                    (format!("No matching memory found for: {target}"), false)
                }
                Ok(hits) => {
                    let verb = if dry_run { "Would delete" } else { "Deleted" };
                    let mut out = vec![format!("{verb} {} memory(ies):", hits.len())];
                    for h in hits {
                        let score_s = h
                            .score
                            .map(|s| format!(" (score {s:.4})"))
                            .unwrap_or_default();
                        out.push(format!("- id {}{score_s}: {}", h.id, h.preview));
                    }
                    (out.join("\n"), false)
                }
                Err(err) => (format!("memory-delete error: {err:#}"), true),
            }
        }
        other => (format!("Unknown MCP tool '{other}'"), true),
    }
}

/// Run the stdio JSON-RPC 2.0 MCP server exposing shared Kaede Memory to external agents
/// (Claude Code, Codex, Antigravity, OpenCode, MiMo Code). Kaede Agent itself bypasses
/// MCP and calls the same Qdrant + FastEmbed engine directly via native core tools.
pub async fn run_mcp_stdio(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    read_only: bool,
) -> anyhow::Result<()> {
    let env_map = cfg.load_env_map(paths);
    let q_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
    let e_key = cfg.resolve_secret(&cfg.memory.embed_api_key, &cfg.memory.embed_api_key_env, &env_map);
    let mem = KaedeMemory::open_with_vault(
        cfg.memory.clone(),
        &paths.vault_db,
        &paths.vault_key,
        q_key,
        e_key,
    )?;

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                });
                let mut raw = serde_json::to_string(&err_resp)?;
                raw.push('\n');
                stdout.write_all(raw.as_bytes()).await?;
                stdout.flush().await?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        // JSON-RPC notifications have no id; acknowledge silently.
        if id.is_none() || method.starts_with("notifications/") {
            continue;
        }
        let id = id.unwrap();

        let response = match method {
            "initialize" => {
                let client_proto = req
                    .get("params")
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(PROTOCOL_VERSION);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": "kaede-memory-mcp",
                            "version": env!("CARGO_PKG_VERSION"),
                        }
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_schemas(read_only) }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(Value::Null);
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let (text, is_error) = execute_tool(&mem, tool_name, &args, read_only).await;
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_error,
                    }
                })
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {other}") }
            }),
        };

        let mut out = serde_json::to_string(&response)?;
        out.push('\n');
        stdout.write_all(out.as_bytes()).await?;
        stdout.flush().await?;
    }

    Ok(())
}
