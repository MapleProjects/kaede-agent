use crate::mcp::McpManager;
use crate::native::{
    JobManager, edit_file_exact, find_files_in_dir, grep_in_dir, read_file_lines, resolve_path,
    run_bash_foreground, web_fetch_url, write_file_content,
};
use anyhow::{Context, bail};
use async_trait::async_trait;
use kaede_core::config::AgentConfig;
use kaede_core::protocol::MediaDelivery;
use kaede_llm::{ToolDefinition, types::ToolFunctionSpec};
use kaede_memory::{
    DeleteRequest, KaedeMemory, RecallRequest, UpdateRequest, WriteRequest,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ToolExecutionContext {
    pub session_id: String,
    pub cwd: PathBuf,
    pub depth: usize,
}

#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub text: String,
    pub ok: bool,
    pub media: Vec<MediaDelivery>,
}

impl ToolOutput {
    fn ok(text: String) -> Self {
        Self {
            text,
            ok: true,
            media: Vec::new(),
        }
    }
    fn err(text: String) -> Self {
        Self {
            text,
            ok: false,
            media: Vec::new(),
        }
    }
}

/// Host callbacks implemented by `kaede-agentd` for subagents and scheduling.
#[async_trait]
pub trait AgentCallbacks: Send + Sync {
    async fn spawn_subagent(
        &self,
        parent_session_id: &str,
        role: &str,
        prompt: &str,
        cwd: PathBuf,
        depth: usize,
    ) -> anyhow::Result<String>;

    async fn schedule_job(
        &self,
        session_id: &str,
        prompt: &str,
        delay_secs: Option<i64>,
        interval_secs: Option<i64>,
    ) -> anyhow::Result<String>;
}

/// Combined native, Memory OS, and MCP tool registry with deterministic schema ordering.
pub struct ToolRegistry {
    cfg: AgentConfig,
    memory: Arc<KaedeMemory>,
    mcp: Arc<McpManager>,
    jobs: JobManager,
    blobs_dir: PathBuf,
    callbacks: Option<Arc<dyn AgentCallbacks>>,
}

impl ToolRegistry {
    pub fn new(
        cfg: AgentConfig,
        memory: Arc<KaedeMemory>,
        mcp: Arc<McpManager>,
        blobs_dir: PathBuf,
        callbacks: Option<Arc<dyn AgentCallbacks>>,
    ) -> Self {
        Self {
            cfg,
            memory,
            mcp,
            jobs: JobManager::default(),
            blobs_dir,
            callbacks,
        }
    }

    /// Return deterministically sorted tool schemas to preserve LLM KV prefix caching.
    pub fn tool_definitions(&self, depth: usize) -> Vec<ToolDefinition> {
        let mut defs = vec![
            tool_def(
                "bash",
                "Execute a shell command in foreground or manage background jobs (spawn/status/list/kill).",
                json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "action": { "type": "string", "enum": ["run", "spawn", "status", "list", "kill"] },
                        "job_id": { "type": "string" },
                        "timeout_secs": { "type": "integer" }
                    }
                }),
            ),
            tool_def(
                "edit_file",
                "Replace an exact target snippet inside an existing file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["path", "target", "replacement"]
                }),
            ),
            tool_def(
                "find_files",
                "List files under a workspace directory matching an optional regex.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "pattern": { "type": "string" },
                        "limit": { "type": "integer" }
                    }
                }),
            ),
            tool_def(
                "grep_search",
                "Search file contents using literal or regex pattern matching.",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "regex": { "type": "boolean" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["pattern"]
                }),
            ),
            tool_def(
                "read_file",
                "Read bounded line ranges from a text file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }),
            ),
            tool_def(
                "send_media",
                "Deliver a local file, image, or audio file to the active channel route.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "kind": { "type": "string", "enum": ["document", "photo", "audio"] },
                        "caption": { "type": "string" }
                    },
                    "required": ["path"]
                }),
            ),
            tool_def(
                "web_fetch",
                "Fetch a URL using Obscura or HTTP fallback and return cleaned text.",
                json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" }
                    },
                    "required": ["url"]
                }),
            ),
            tool_def(
                "write_file",
                "Create, overwrite, or append to a file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" },
                        "append": { "type": "boolean" }
                    },
                    "required": ["path", "content"]
                }),
            ),
        ];

        if self.cfg.memory.enabled {
            defs.extend([
                tool_def(
                    "memory_recall",
                    "Search Kaede Memory (facts, decisions, problems, procedures) with a byte budget or open specific ids.",
                    json!({
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "ids": { "type": "string", "description": "Comma separated memory ids" },
                            "kinds": { "type": "string" },
                            "scope": { "type": "string" },
                            "project": { "type": "string" },
                            "limit": { "type": "integer" },
                            "max_chars": { "type": "integer" },
                            "walk_depth": { "type": "integer" },
                            "include_superseded": { "type": "boolean" }
                        }
                    }),
                ),
                tool_def(
                    "memory_write",
                    "Store a durable memory (dedupes by hash, links relations, auto-supersedes near-duplicates).",
                    json!({
                        "type": "object",
                        "properties": {
                            "kind": { "type": "string", "enum": ["fact", "preference", "profile", "decision", "problem", "procedure", "trace", "doc"] },
                            "text": { "type": "string" },
                            "summary": { "type": "string" },
                            "scope": { "type": "string" },
                            "project": { "type": "string" },
                            "tags": { "type": "string" },
                            "entities": { "type": "string" },
                            "links": { "type": "string" },
                            "supersedes_id": { "type": "string" },
                            "source": { "type": "string" }
                        },
                        "required": ["kind", "text"]
                    }),
                ),
                tool_def(
                    "memory_update",
                    "Update an existing memory node by id.",
                    json!({
                        "type": "object",
                        "properties": {
                            "point_id": { "type": "string" },
                            "text": { "type": "string" },
                            "summary": { "type": "string" },
                            "tags": { "type": "string" },
                            "entities": { "type": "string" }
                        },
                        "required": ["point_id"]
                    }),
                ),
                tool_def(
                    "memory_delete",
                    "Delete a memory by point_id or semantic query (supports dry_run).",
                    json!({
                        "type": "object",
                        "properties": {
                            "point_id": { "type": "string" },
                            "query": { "type": "string" },
                            "limit": { "type": "integer" },
                            "score_threshold": { "type": "number" },
                            "dry_run": { "type": "boolean" }
                        }
                    }),
                ),
            ]);
        }

        for spec in self.mcp.eager_tools() {
            defs.push(tool_def(
                &spec.exposed_name,
                &spec.description,
                spec.parameters.clone(),
            ));
        }

        if self.mcp.has_deferred() {
            defs.push(tool_def(
                "tool_search",
                "Discover deferred MCP tools and inspect their JSON argument schemas.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["query"]
                }),
            ));
            defs.push(tool_def(
                "tool_call_mcp",
                "Invoke a deferred MCP tool discovered via tool_search.",
                json!({
                    "type": "object",
                    "properties": {
                        "server": { "type": "string" },
                        "tool": { "type": "string" },
                        "arguments": { "type": "object" }
                    },
                    "required": ["server", "tool", "arguments"]
                }),
            ));
        }

        if self.callbacks.is_some() && depth < 1 {
            defs.push(tool_def(
                "spawn_task",
                "Run an isolated subagent task and return only its concise summary to save context.",
                json!({
                    "type": "object",
                    "properties": {
                        "role": { "type": "string" },
                        "prompt": { "type": "string" },
                        "cwd": { "type": "string" }
                    },
                    "required": ["role", "prompt"]
                }),
            ));
            defs.push(tool_def(
                "schedule_task",
                "Schedule a one-shot delayed task or recurring interval job in the daemon.",
                json!({
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string" },
                        "delay_secs": { "type": "integer" },
                        "interval_secs": { "type": "integer" }
                    },
                    "required": ["prompt"]
                }),
            ));
        }

        defs.sort_by(|a, b| a.function.name.cmp(&b.function.name));
        defs
    }

    pub async fn execute(
        &self,
        name: &str,
        raw_args: &str,
        ctx: &ToolExecutionContext,
    ) -> ToolOutput {
        let args: Value = match serde_json::from_str(raw_args) {
            Ok(v) => v,
            Err(err) => return ToolOutput::err(format!("Invalid JSON arguments for {name}: {err}")),
        };

        let mut out = match self.dispatch(name, args, ctx).await {
            Ok(o) => o,
            Err(err) => ToolOutput::err(format!("{err:#}")),
        };
        out.text = self.cap_output(&out.text);
        out
    }

    async fn dispatch(
        &self,
        name: &str,
        args: Value,
        ctx: &ToolExecutionContext,
    ) -> anyhow::Result<ToolOutput> {
        match name {
            "read_file" => {
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                let start = args.get("start_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                let end = args.get("end_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                Ok(ToolOutput::ok(read_file_lines(&path, start, end)?))
            }
            "write_file" => {
                let raw_path = req_str(&args, "path")?;
                let content = req_str(&args, "content")?;
                let append = args.get("append").and_then(|v| v.as_bool()).unwrap_or(false);
                let path = resolve_path(raw_path, &ctx.cwd);
                Ok(ToolOutput::ok(write_file_content(&path, content, append)?))
            }
            "edit_file" => {
                let raw_path = req_str(&args, "path")?;
                let target = req_str(&args, "target")?;
                let replacement = req_str(&args, "replacement")?;
                let replace_all = args
                    .get("replace_all")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let path = resolve_path(raw_path, &ctx.cwd);
                Ok(ToolOutput::ok(edit_file_exact(
                    &path,
                    target,
                    replacement,
                    replace_all,
                )?))
            }
            "find_files" => {
                let root = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                let pattern = args.get("pattern").and_then(|v| v.as_str());
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(150) as usize;
                Ok(ToolOutput::ok(find_files_in_dir(&root, pattern, limit.clamp(1, 500))?))
            }
            "grep_search" => {
                let pattern = req_str(&args, "pattern")?;
                let root = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                let regex = args.get("regex").and_then(|v| v.as_bool()).unwrap_or(false);
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
                Ok(ToolOutput::ok(grep_in_dir(
                    &root,
                    pattern,
                    regex,
                    limit.clamp(1, 400),
                )?))
            }
            "bash" => {
                let action = args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("run");
                match action {
                    "run" => {
                        let cmd = req_str(&args, "command")?;
                        let timeout = args
                            .get("timeout_secs")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(self.cfg.tools.shell_timeout_secs);
                        Ok(ToolOutput::ok(run_bash_foreground(cmd, &ctx.cwd, timeout).await?))
                    }
                    "spawn" => {
                        let cmd = req_str(&args, "command")?;
                        let id = self.jobs.spawn(cmd, &ctx.cwd).await?;
                        Ok(ToolOutput::ok(format!("Started background job_id={id}")))
                    }
                    "status" => {
                        let id = req_str(&args, "job_id")?;
                        Ok(ToolOutput::ok(self.jobs.status(id).await?))
                    }
                    "list" => Ok(ToolOutput::ok(self.jobs.list().await)),
                    "kill" => {
                        let id = req_str(&args, "job_id")?;
                        Ok(ToolOutput::ok(self.jobs.kill(id).await?))
                    }
                    other => bail!("unknown bash action '{other}'"),
                }
            }
            "web_fetch" => {
                let url = req_str(&args, "url")?;
                Ok(ToolOutput::ok(
                    web_fetch_url(url, &self.cfg.tools.obscura_bin).await?,
                ))
            }
            "send_media" => {
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                if !path.exists() {
                    bail!("media path does not exist: {}", path.display());
                }
                let kind = args
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("document")
                    .to_string();
                let caption = args
                    .get("caption")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                Ok(ToolOutput {
                    text: format!("Queued {kind} delivery for {}", path.display()),
                    ok: true,
                    media: vec![MediaDelivery {
                        path: path.display().to_string(),
                        kind,
                        caption,
                    }],
                })
            }
            "memory_recall" => {
                let req = RecallRequest {
                    query: args.get("query").and_then(|v| v.as_str()).map(str::to_string),
                    ids: split_csv(args.get("ids").and_then(|v| v.as_str())),
                    kinds: split_csv(args.get("kinds").and_then(|v| v.as_str())),
                    scope: args.get("scope").and_then(|v| v.as_str()).map(str::to_string),
                    project: args.get("project").and_then(|v| v.as_str()).map(str::to_string),
                    limit: args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize,
                    max_chars: args.get("max_chars").and_then(|v| v.as_u64()).unwrap_or(3000) as usize,
                    walk_depth: args.get("walk_depth").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    include_superseded: args
                        .get("include_superseded")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                };
                Ok(ToolOutput::ok(self.memory.recall(&req).await?))
            }
            "memory_write" => {
                let kind = req_str(&args, "kind")?.to_string();
                let text = req_str(&args, "text")?.to_string();
                let res = self
                    .memory
                    .write_node(WriteRequest {
                        kind,
                        text,
                        summary: args.get("summary").and_then(|v| v.as_str()).map(str::to_string),
                        scope: args
                            .get("scope")
                            .and_then(|v| v.as_str())
                            .unwrap_or("global")
                            .to_string(),
                        project: args.get("project").and_then(|v| v.as_str()).map(str::to_string),
                        tags: split_csv(args.get("tags").and_then(|v| v.as_str())).unwrap_or_default(),
                        entities: split_csv(args.get("entities").and_then(|v| v.as_str()))
                            .unwrap_or_default(),
                        links: split_csv(args.get("links").and_then(|v| v.as_str())).unwrap_or_default(),
                        supersedes_id: args
                            .get("supersedes_id")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        source: args.get("source").and_then(|v| v.as_str()).map(str::to_string),
                    })
                    .await?;
                if res.duplicate {
                    Ok(ToolOutput::ok(format!("Already stored, id={}", res.id)))
                } else {
                    Ok(ToolOutput::ok(format!("Stored {}, id={}", res.kind, res.id)))
                }
            }
            "memory_update" => {
                let pid = req_str(&args, "point_id")?.to_string();
                let updated = self
                    .memory
                    .update_node(UpdateRequest {
                        point_id: pid.clone(),
                        text: args.get("text").and_then(|v| v.as_str()).map(str::to_string),
                        summary: args.get("summary").and_then(|v| v.as_str()).map(str::to_string),
                        tags: split_csv(args.get("tags").and_then(|v| v.as_str())),
                        entities: split_csv(args.get("entities").and_then(|v| v.as_str())),
                    })
                    .await?;
                match updated {
                    Some(k) => Ok(ToolOutput::ok(format!("Updated {k}, id={pid}"))),
                    None => Ok(ToolOutput::ok(format!("No memory with id '{pid}'."))),
                }
            }
            "memory_delete" => {
                let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
                let hits = self
                    .memory
                    .delete_nodes(DeleteRequest {
                        point_id: args
                            .get("point_id")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        query: args.get("query").and_then(|v| v.as_str()).map(str::to_string),
                        limit: args.get("limit").and_then(|v| v.as_u64()).unwrap_or(1) as usize,
                        score_threshold: args
                            .get("score_threshold")
                            .and_then(|v| v.as_f64())
                            .map(|v| v as f32),
                        dry_run,
                    })
                    .await?;
                if hits.is_empty() {
                    return Ok(ToolOutput::ok("No matching memory found.".to_string()));
                }
                let verb = if dry_run { "Would delete" } else { "Deleted" };
                let mut lines = vec![format!("{verb} {} memory(ies):", hits.len())];
                for h in hits {
                    let s = h
                        .score
                        .map(|v| format!(" (score {v:.4})"))
                        .unwrap_or_default();
                    lines.push(format!("- id {}{}: {}", h.id, s, h.preview));
                }
                Ok(ToolOutput::ok(lines.join("\n")))
            }
            "tool_search" => {
                let query = req_str(&args, "query")?;
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
                let hits = self.mcp.search_deferred(query, limit.clamp(1, 20));
                if hits.is_empty() {
                    return Ok(ToolOutput::ok("No deferred MCP tools matched.".to_string()));
                }
                let list: Vec<Value> = hits
                    .into_iter()
                    .map(|t| {
                        json!({
                            "server": t.server,
                            "tool": t.tool_name,
                            "description": t.description,
                            "parameters": t.parameters
                        })
                    })
                    .collect();
                Ok(ToolOutput::ok(serde_json::to_string_pretty(&list)?))
            }
            "tool_call_mcp" => {
                let server = req_str(&args, "server")?;
                let tool = req_str(&args, "tool")?;
                let call_args = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
                Ok(ToolOutput::ok(
                    self.mcp.call_direct(server, tool, call_args).await?,
                ))
            }
            "spawn_task" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let role = req_str(&args, "role")?;
                let prompt = req_str(&args, "prompt")?;
                let cwd = args
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                let res = cb
                    .spawn_subagent(&ctx.session_id, role, prompt, cwd, ctx.depth + 1)
                    .await?;
                Ok(ToolOutput::ok(res))
            }
            "schedule_task" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("scheduler disabled in this context")?;
                let prompt = req_str(&args, "prompt")?;
                let delay = args.get("delay_secs").and_then(|v| v.as_i64());
                let interval = args.get("interval_secs").and_then(|v| v.as_i64());
                let res = cb
                    .schedule_job(&ctx.session_id, prompt, delay, interval)
                    .await?;
                Ok(ToolOutput::ok(res))
            }
            other => {
                if let Some(res) = self.mcp.call_exposed(other, args).await {
                    Ok(ToolOutput::ok(res?))
                } else {
                    bail!("unknown tool '{other}'")
                }
            }
        }
    }

    fn cap_output(&self, text: &str) -> String {
        let cap = self.cfg.prompt.max_tool_output_bytes.max(1024);
        if text.len() <= cap {
            return text.to_string();
        }
        let _ = std::fs::create_dir_all(&self.blobs_dir);
        let blob_path = self.blobs_dir.join(format!("{}.txt", Uuid::new_v4()));
        let saved = std::fs::write(&blob_path, text).is_ok();

        let mut head = String::new();
        for ch in text.chars() {
            if head.len() + ch.len_utf8() > cap.saturating_sub(256) {
                break;
            }
            head.push(ch);
        }
        if saved {
            format!(
                "{head}\n\n[Truncated {} bytes -> full output saved at {}]",
                text.len(),
                blob_path.display()
            )
        } else {
            format!("{head}\n\n[Truncated {} bytes]", text.len())
        }
    }
}

fn tool_def(name: &str, description: &str, parameters: Value) -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_string(),
        function: ToolFunctionSpec {
            name: name.to_string(),
            description: description.to_string(),
            parameters,
        },
    }
}

fn req_str<'a>(val: &'a Value, key: &str) -> anyhow::Result<&'a str> {
    val.get(key)
        .and_then(|v| v.as_str())
        .with_context(|| format!("missing required string parameter '{key}'"))
}

fn split_csv(raw: Option<&str>) -> Option<Vec<String>> {
    let raw = raw?;
    let items: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if items.is_empty() { None } else { Some(items) }
}
