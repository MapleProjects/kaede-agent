use crate::mcp::McpManager;
use crate::native::{
    DEFAULT_SEARCH_TIMEOUT, EditOp, FindFilesOptions, GrepOptions, JobManager, WebFetchOptions,
    edit_file_exact, edit_file_multi, find_files_with_cancel, generate_unified_diff,
    grep_search_with_cancel, grep_search_with_options, read_file_range, resolve_path,
    run_bash_foreground_interruptible, web_fetch_with_options, web_search, write_file_content,
};
use anyhow::{Context, bail};
use async_trait::async_trait;
use kaede_core::config::AgentConfig;
use kaede_core::protocol::{ImageAttachment, MediaDelivery, QuestionSpec};
use kaede_core::steps::{NormalizedSteps, StepCommand};
use kaede_llm::{CancelSignal, ToolDefinition, infer_image_mime, probe_image_file, types::ToolFunctionSpec};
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
    pub read_only: bool,
    pub allow_mcp: bool,
    pub allow_subagents: bool,
    pub cancel: Option<CancelSignal>,
}

impl ToolExecutionContext {
    pub fn root(session_id: impl Into<String>, cwd: PathBuf) -> Self {
        Self {
            session_id: session_id.into(),
            cwd,
            depth: 0,
            read_only: false,
            allow_mcp: true,
            allow_subagents: true,
            cancel: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ToolPolicy {
    pub depth: usize,
    pub read_only: bool,
    pub allow_mcp: bool,
    pub allow_subagents: bool,
}

#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub text: String,
    pub ok: bool,
    pub media: Vec<MediaDelivery>,
    pub images: Vec<ImageAttachment>,
    pub diff: Option<String>,
}

impl ToolOutput {
    pub fn ok(text: String) -> Self {
        Self {
            text,
            ok: true,
            media: Vec::new(),
            images: Vec::new(),
            diff: None,
        }
    }
    fn with_images(text: String, images: Vec<ImageAttachment>) -> Self {
        Self {
            text,
            ok: true,
            media: Vec::new(),
            images,
            diff: None,
        }
    }
    fn ok_with_diff(text: String, diff: Option<String>) -> Self {
        Self {
            text,
            ok: true,
            media: Vec::new(),
            images: Vec::new(),
            diff: diff.filter(|d| !d.trim().is_empty()),
        }
    }
    fn err(text: String) -> Self {
        Self {
            text,
            ok: false,
            media: Vec::new(),
            images: Vec::new(),
            diff: None,
        }
    }
}

/// Fan-out task specification passed from `parallel_tasks` to the daemon.
#[derive(Debug, Clone)]
pub struct ParallelTaskSpec {
    pub role: String,
    pub type_name: String,
    pub prompt: String,
    pub workspace: String,
    pub cwd: Option<PathBuf>,
}

/// Host callbacks implemented by `kaede-agentd` for steps, questions, subagents, and scheduling.
#[async_trait]
pub trait AgentCallbacks: Send + Sync {
    async fn update_steps(
        &self,
        session_id: &str,
        command: StepCommand,
    ) -> anyhow::Result<NormalizedSteps>;

    async fn ask_question(
        &self,
        session_id: &str,
        context: Option<String>,
        questions: Vec<QuestionSpec>,
    ) -> anyhow::Result<String>;

    #[allow(clippy::too_many_arguments)]
    async fn invoke_subagent(
        &self,
        parent_session_id: &str,
        type_name: &str,
        role: &str,
        prompt: &str,
        cwd: PathBuf,
        workspace: &str,
        model: Option<&str>,
        depth: usize,
    ) -> anyhow::Result<String>;

    async fn define_subagent(
        &self,
        name: &str,
        description: &str,
        system_prompt: &str,
        enable_write: bool,
        enable_mcp: bool,
        enable_subagents: bool,
    ) -> anyhow::Result<String>;

    async fn send_subagent_message(
        &self,
        recipient_id: &str,
        message: &str,
    ) -> anyhow::Result<String>;

    async fn manage_subagents(
        &self,
        parent_session_id: &str,
        action: &str,
        ids: Vec<String>,
    ) -> anyhow::Result<String>;

    async fn parallel_tasks(
        &self,
        parent_session_id: &str,
        tasks: Vec<ParallelTaskSpec>,
        default_cwd: PathBuf,
        depth: usize,
    ) -> anyhow::Result<String>;

    async fn schedule_job(
        &self,
        session_id: &str,
        prompt: &str,
        delay_secs: Option<i64>,
        interval_secs: Option<i64>,
        cron_expr: Option<String>,
        one_shot: bool,
    ) -> anyhow::Result<String>;

    async fn list_schedules(&self) -> anyhow::Result<String>;

    async fn cancel_schedule(&self, id: &str) -> anyhow::Result<bool>;

    async fn rename_session(&self, session_id: &str, title: &str) -> anyhow::Result<String>;

    async fn notify_background_tasks(&self, session_id: &str);

    /// Materialize a workflow's steps into the session checklist and bind the session to it.
    /// `parent_id` nests the procedure under a specific task (default: the active one) and
    /// `prepend` puts it at the front of that task's subtasks. Several workflows can be in
    /// play at once; each apply adds its own binding.
    /// Returns the rendered checklist summary.
    async fn apply_workflow(
        &self,
        session_id: &str,
        workflow_id: &str,
        parent_id: Option<&str>,
        prepend: bool,
    ) -> anyhow::Result<String>;

    /// Whether the current turn already consulted workflows (find/get/apply/none or preflight).
    async fn workflow_consulted(&self, session_id: &str) -> bool;

    /// Record that the agent declared no workflow applies this turn.
    async fn mark_workflow_none(&self, session_id: &str, reason: &str) -> anyhow::Result<String>;
}

/// Combined native, Memory OS, and MCP tool registry with deterministic schema ordering.
pub struct ToolRegistry {
    cfg: AgentConfig,
    memory: Arc<KaedeMemory>,
    mcp: Arc<McpManager>,
    /// Grafo de código nativo (sustituye al MCP codebase-memory-mcp).
    codebase: Option<Arc<crate::codebase_tools::CodebaseTools>>,
    jobs: JobManager,
    blobs_dir: PathBuf,
    callbacks: Option<Arc<dyn AgentCallbacks>>,
    config_path: PathBuf,
}

impl ToolRegistry {
    pub fn new(
        cfg: AgentConfig,
        memory: Arc<KaedeMemory>,
        mcp: Arc<McpManager>,
        blobs_dir: PathBuf,
        callbacks: Option<Arc<dyn AgentCallbacks>>,
        config_path: PathBuf,
    ) -> Self {
        // El grafo nativo se abre de forma perezosa: si falla (disco lleno,
        // permisos), el agente sigue funcionando sin tools de código en vez de
        // no arrancar.
        let codebase = match crate::codebase_tools::CodebaseTools::open_default() {
            Ok(cb) => Some(Arc::new(cb)),
            Err(err) => {
                tracing::warn!(error = %err, "grafo de codigo nativo no disponible");
                None
            }
        };
        Self {
            cfg,
            memory,
            mcp,
            codebase,
            jobs: JobManager::default(),
            blobs_dir,
            callbacks,
            config_path,
        }
    }

    /// Handle al grafo de codigo nativo, si esta disponible.
    pub fn codebase(&self) -> Option<&Arc<crate::codebase_tools::CodebaseTools>> {
        self.codebase.as_ref()
    }

    /// Detecta si un comando bash tiene equivalente nativo seguro.
    ///
    /// Solo intercepta si el fichero pertenece a un proyecto ya indexado: si el
    /// grafo no lo tiene, el resultado seria peor que el grep original.
    fn detect_interception(
        &self,
        command: &str,
        cwd: &std::path::Path,
    ) -> Option<crate::bash_intercept::Interception> {
        let cb = self.codebase.as_ref()?;
        crate::bash_intercept::detect(command, cwd, |path| cb.is_indexed_file(path))
    }

    /// grep acotado al fichero original en proceso (sin falsos negativos del grafo).
    async fn run_intercepted_search(
        &self,
        raw_cmd: &str,
        query: &str,
        file: &str,
        cwd: &std::path::Path,
    ) -> anyhow::Result<String> {
        let target_path = resolve_path(file, cwd);
        let case_insensitive = raw_cmd.split_whitespace().any(|tok| {
            tok.starts_with('-')
                && !tok.starts_with("--")
                && tok[1..].chars().all(|c| c == 'i' || c == 'n')
                && tok[1..].contains('i')
        });
        let lines = grep_search_with_options(
            &target_path,
            &GrepOptions {
                pattern: query.to_string(),
                is_regex: false,
                case_insensitive,
                limit: 120,
                context_lines: 0,
                file_pattern: None,
                tail: false,
            },
        )?;
        Ok(format!(
            "[interceptado: grep -> grep_search({file})]\n{lines}"
        ))
    }

    /// Lectura directa acotada en proceso para `sed -n 'start,endp' file`.
    async fn run_intercepted_snippet(
        &self,
        file: &str,
        start: usize,
        end: usize,
        cwd: &std::path::Path,
    ) -> anyhow::Result<String> {
        let target_path = resolve_path(file, cwd);
        let body = read_file_range(&target_path, Some(start), Some(end), None)?;
        Ok(format!(
            "[interceptado: sed -n '{start},{end}p' {file} -> read_file]\n{body}"
        ))
    }

    /// file_outline del fichero del cat|head.
    async fn run_intercepted_outline(
        &self,
        file: &str,
        cwd: &std::path::Path,
    ) -> anyhow::Result<String> {
        let args = serde_json::json!({ "path": file });
        crate::system_tools::call("file_outline", &args, cwd).await
    }

    /// Live MCP manager handle (hotplug-aware).
    pub fn mcp(&self) -> &Arc<McpManager> {
        &self.mcp
    }

    /// Path of the `config.toml` used for `mcp_manage persist`.
    pub fn config_path(&self) -> &std::path::Path {
        &self.config_path
    }

    pub fn jobs(&self) -> &JobManager {
        &self.jobs
    }

    /// Return deterministically sorted tool schemas to preserve LLM KV prefix caching.
    pub async fn tool_definitions(&self, depth: usize) -> Vec<ToolDefinition> {
        self.tool_definitions_with_policy(ToolPolicy {
            depth,
            read_only: false,
            allow_mcp: true,
            allow_subagents: depth < 2,
        })
        .await
    }

    /// Build the tool schema list for one LLM turn.
    ///
    /// MCP servers are read live from the hotplug manager, so servers added or
    /// removed mid-session show up on the very next turn without a restart.
    pub async fn tool_definitions_with_policy(&self, policy: ToolPolicy) -> Vec<ToolDefinition> {
        let mut defs = vec![
            tool_def(
                "find_files",
                "Recursively find files or directories matching an optional glob (`*.dart`, `*.rs`) or regex pattern with optional `max_depth`.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "pattern": { "type": "string", "description": "Optional glob ('*.dart', '*player*') or regex pattern." },
                        "kind": { "type": "string", "enum": ["file", "dir", "all"], "description": "Default file." },
                        "max_depth": { "type": "integer", "description": "Optional traversal depth 1-20." },
                        "limit": { "type": "integer" }
                    }
                }),
            ),
            tool_def(
                "grep_search",
                "Search file or directory contents using literal or regex matching with optional case-insensitive search, context lines, filename glob filter, and tail mode.",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string", "description": "File or directory to search (default session cwd)." },
                        "regex": { "type": "boolean" },
                        "case_insensitive": { "type": "boolean" },
                        "context_lines": { "type": "integer", "description": "Lines of before/after context (0-10)." },
                        "file_pattern": { "type": "string", "description": "Filter files by glob or substring (e.g. '*.rs', 'telegram.rs')." },
                        "tail": { "type": "boolean", "description": "Return the last `limit` matches instead of the first `limit`." },
                        "limit": { "type": "integer" }
                    },
                    "required": ["pattern"]
                }),
            ),
            tool_def(
                "read_file",
                "Read a text file (full file by default, or a line range / trailing tail_lines), or load a local image file cleanly for visual inspection. No line cap: omit end_line to get the whole file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer", "description": "Omit to read through the end of the file (no cap)." },
                        "tail_lines": { "type": "integer", "description": "Read the last N lines of a file when start_line/end_line are omitted." }
                    },
                    "required": ["path"]
                }),
            ),
            {
                let (name, desc, schema) = crate::fs_tools::tool_definition();
                tool_def(name, desc, schema)
            },
            {
                let (name, desc, schema) = crate::proc_tools::tool_definition();
                tool_def(name, desc, schema)
            },
            tool_def(
                "view_image",
                "Load and inspect a local image or screenshot (PNG/JPEG/WebP/GIF) directly with vision. Automatically downsizes and compresses oversized images for the provider. Never use send_media to see images yourself.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"]
                }),
            ),
            tool_def(
                "web_fetch",
                "Fetch a URL using built-in HTML-to-Markdown/HTTP client (or local Obscura when present). Supports JSON/plain APIs, raw=true, custom method/headers/body.",
                json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" },
                        "raw": { "type": "boolean", "description": "Return response body without HTML-to-text conversion (automatic for JSON/plain text)." },
                        "method": { "type": "string", "description": "HTTP method (default GET)." },
                        "headers": { "type": "object", "description": "Optional HTTP headers map." },
                        "body": { "type": "string", "description": "Optional request body." }
                    },
                    "required": ["url"]
                }),
            ),
            tool_def(
                "web_search",
                "Search the web natively (zero API keys required) for official documentation, error messages, API changes, or online resources; returns titles, URLs, and snippets.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Concise search query." },
                        "limit": { "type": "integer", "description": "Max results (default 6, no upper cap)." }
                    },
                    "required": ["query"]
                }),
            ),
        ];

        if !policy.read_only {
            defs.extend([
                tool_def(
                    "bash",
                    "Execute a shell command in foreground or manage background jobs (run/spawn/status/send_input/list/kill). Do NOT use bash for `ls`/`find`/`stat` (use `list_dir` or `find_files`), `grep`/`rg` (use `grep_search`), `cat`/`head`/`tail`/`sed` (use `read_file` or `file_outline`), or `ps`/`pgrep`/`pkill`/`sleep` wait loops (use `proc_inspect`).",
                    json!({
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "action": { "type": "string", "enum": ["run", "spawn", "status", "send_input", "list", "kill"] },
                            "cwd": { "type": "string", "description": "Optional working directory override for run/spawn (avoids `cd dir && ...`)." },
                            "job_id": { "type": "string" },
                            "input": { "type": "string" },
                            "timeout_secs": { "type": "integer" }
                        }
                    }),
                ),
                tool_def(
                    "edit_file",
                    "Replace exact snippet(s) inside an existing file (single target+replacement or atomic non-overlapping edits array) and emit a unified diff.",
                    json!({
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "target": { "type": "string" },
                            "replacement": { "type": "string" },
                            "replace_all": { "type": "boolean" },
                            "edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "target": { "type": "string" },
                                        "replacement": { "type": "string" },
                                        "replace_all": { "type": "boolean" }
                                    },
                                    "required": ["target", "replacement"]
                                }
                            }
                        },
                        "required": ["path"]
                    }),
                ),
                tool_def(
                    "manage_task",
                    "Inspect, deliver stdin input, or terminate background shell tasks managed by the daemon.",
                    json!({
                        "type": "object",
                        "properties": {
                            "action": { "type": "string", "enum": ["list", "status", "send_input", "kill"] },
                            "task_id": { "type": "string" },
                            "input": { "type": "string" }
                        },
                        "required": ["action"]
                    }),
                ),
                tool_def(
                    "send_media",
                    "Deliver a local file, image, or audio file to the user chat (Telegram/WhatsApp). User-facing only: the model CANNOT view images returned by send_media; use view_image to inspect images yourself.",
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
            ]);
        }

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
                            "kind": { "type": "string", "enum": ["fact", "preference", "profile", "decision", "problem", "procedure", "workflow", "trace", "doc"] },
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
                {
                    let (name, desc, schema) = crate::workflow_tool::tool_definition();
                    tool_def(name, desc, schema)
                },
                {
                    let (name, desc, schema) = crate::rule_tool::tool_definition();
                    tool_def(name, desc, schema)
                },
                {
                    let (name, desc, schema) = crate::credential_tool::tool_definition();
                    tool_def(name, desc, schema)
                },
            ]);
        }

        // Grafo de codigo NATIVO: vive en este proceso, sin MCP ni configuracion.
        // Sustituye por completo a codebase-memory-mcp.
        if self.codebase.is_some() {
            for (name, desc, params) in crate::codebase_tools::tool_definitions() {
                defs.push(tool_def(name, desc, params));
            }
        }

        // Tools de sistema: sustituyen cadenas de comandos que costaban varias
        // llamadas (df/free/systemctl/lspci/ip/ps, ss, outline de fichero).
        for (name, desc, params) in crate::system_tools::tool_definitions() {
            defs.push(tool_def(name, desc, params));
        }

        // Programación de reinicio/apagado como paso del checklist.
        {
            let (name, desc, params) = crate::power_tool::tool_definition();
            defs.push(tool_def(name, desc, params));
        }

        // Control nativo de la interfaz (ratón, teclado, pantalla, ventanas).
        // Solo tiene sentido cuando hay sesión gráfica; si no la hay, las tools
        // se anuncian igual y responden con un error claro al invocarlas.
        for (name, desc, params) in crate::ui_tools::tool_definitions() {
            defs.push(tool_def(name, desc, params));
        }

        // Navegador real por CDP: antes era el MCP kaede-web, ahora nativo.
        for (name, desc, params) in crate::web_browser::tool_definitions() {
            defs.push(tool_def(name, desc, params));
        }

        // json_query: sustituye el patron `python3 -c "import json; ..."`.
        let (jq_name, jq_desc, jq_params) = crate::json_query::tool_definition();
        defs.push(tool_def(jq_name, jq_desc, jq_params));

        if policy.allow_mcp {
            for spec in self.mcp.eager_tools().await {
                defs.push(tool_def(
                    &spec.exposed_name,
                    &spec.description,
                    spec.parameters.clone(),
                ));
            }

            if self.mcp.has_deferred().await {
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

            if policy.depth == 0 {
                defs.push(tool_def(
                    "mcp_manage",
                    "Hotplug MCP servers at runtime without restarting the daemon or session: list status, add a server (command/args/env/deferred), remove one, reload/reconnect one or all, or persist the current set to config.toml.",
                    json!({
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["list", "add", "remove", "reload", "reload_all", "persist"]
                            },
                            "name": { "type": "string" },
                            "command": { "type": "string" },
                            "args": { "type": "array", "items": { "type": "string" } },
                            "env": { "type": "object", "additionalProperties": { "type": "string" } },
                            "deferred": { "type": "boolean" },
                            "timeout_secs": { "type": "integer" }
                        },
                        "required": ["action"]
                    }),
                ));
            }
        }

        if self.callbacks.is_some() {
            if policy.depth == 0 {
                let leaf_schema = json!({
                    "type": "object",
                    "properties": {
                        "id": { "type": "string" },
                        "title": { "type": "string" },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "skipped", "failed"]
                        },
                        "note": {
                            "type": "string",
                            "description": "Concrete verification evidence required when marking a non-memory leaf done (>= 12 chars, 2+ words; never 'ok'/'listo') or skipped (>= 8 chars)."
                        }
                    },
                    "required": ["title", "status"]
                });
                let sub_schema = json!({
                    "type": "object",
                    "properties": {
                        "id": { "type": "string" },
                        "title": { "type": "string" },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "skipped", "failed"]
                        },
                        "note": {
                            "type": "string",
                            "description": "Concrete verification evidence required when marking a non-memory leaf done (>= 12 chars) or skipped (>= 8 chars)."
                        },
                        "subtasks": {
                            "type": "array",
                            "items": leaf_schema
                        }
                    },
                    "required": ["title", "status"]
                });
                let step_schema = json!({
                    "type": "object",
                    "properties": {
                        "id": { "type": "string" },
                        "title": { "type": "string" },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "skipped", "failed"]
                        },
                        "note": {
                            "type": "string",
                            "description": "Concrete verification evidence required when marking a non-memory leaf done (>= 12 chars) or skipped (>= 8 chars)."
                        },
                        "subtasks": {
                            "type": "array",
                            "items": sub_schema
                        }
                    },
                    "required": ["title", "status"]
                });
                defs.push(tool_def(
                    "update_steps",
                    "Manage the hierarchical task + subtask checklist tree shown live in TUI and chat channels. \
                     There is no artificial step limit; split large projects into main tasks and arbitrary nested `subtasks` (depth up to 64). \
                     STRICT SEQUENTIAL EXECUTION: only ONE non-memory leaf step can be `in_progress` at a time. NEVER bulk-close multiple leaves `done` in one call, and NEVER jump ahead past earlier open steps. \
                     Every leaf marked `done` requires real tool work executed while active plus a concrete verification `note` (>= 12 chars, 2+ words; never 'ok'/'listo'/'done'). \
                     The runtime auto-advances the next sequential leaf (or highlights a resumable parent when its subtasks finish). \
                     FULL PLAN AWARENESS: you always see the full plan so user clarifications can edit existing steps (`action='update'`), prepend urgent detours (`action='add_subtasks', prepend=true`), or add new tasks (`action='add_tasks'`) without overwriting unfinished main work. \
                     Each title must be a natural-language OUTCOME, never a shell command, flag, or tool name. \
                     A parent task cannot be marked done while non-memory subtasks remain pending/in_progress.",
                    json!({
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["set", "add_subtasks", "add_tasks", "update", "remove", "replace"],
                                "description": "Default 'set' sets initial plan or full tree (refused if unfinished root tasks would be lost). 'add_subtasks' nests subtasks under parent_id (or active in_progress task). 'add_tasks' appends/inserts new root tasks. 'update' applies targeted status/note/title/subtask patches by node id or path. 'remove' deletes nodes by id. 'replace' wipes active plan only when explicitly abandoned (requires reason)."
                            },
                            "steps": {
                                "type": "array",
                                "description": "Task or subtask objects for 'set', 'add_subtasks', 'add_tasks', or 'replace'. Supports nested `subtasks`.",
                                "items": step_schema
                            },
                            "parent_id": {
                                "type": "string",
                                "description": "For 'add_subtasks': node id (e.g. 't2'), dot-path ('2.1'), or exact title. If omitted, attaches under the current active in_progress task."
                            },
                            "prepend": {
                                "type": "boolean",
                                "description": "For 'add_subtasks' or 'update.add_subtasks': insert at front instead of end (use for urgent detours so they become active first)."
                            },
                            "after_id": {
                                "type": "string",
                                "description": "For 'add_tasks': optional root id/path after which to insert."
                            },
                            "updates": {
                                "type": "array",
                                "description": "For 'update': targeted node patches.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": { "type": "string", "description": "Node id ('t2.1'), dot-path ('2.1'), or unique title." },
                                        "status": {
                                            "type": "string",
                                            "enum": ["pending", "in_progress", "done", "skipped", "failed"]
                                        },
                                        "note": {
                                            "type": "string",
                                            "description": "Concrete verification evidence required when closing a non-memory leaf done (>= 12 chars, 2+ words) or skipped (>= 8 chars)."
                                        },
                                        "title": { "type": "string" },
                                        "subtasks": { "type": "array", "items": sub_schema },
                                        "add_subtasks": { "type": "array", "items": sub_schema },
                                        "prepend": { "type": "boolean" }
                                    },
                                    "required": ["id"]
                                }
                            },
                            "ids": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "For 'remove': node ids or paths to delete."
                            },
                            "reason": {
                                "type": "string",
                                "description": "Required when action='replace': why the previous plan was cancelled."
                            }
                        }
                    }),
                ));
                defs.push(tool_def(
                    "rename_session",
                    "Set or change the human-readable title/name of the current session.",
                    json!({
                        "type": "object",
                        "properties": {
                            "title": { "type": "string", "description": "Short clear session name (e.g. 'Memory profiling run')" }
                        },
                        "required": ["title"]
                    }),
                ));
                defs.push(tool_def(
                    "ask_question",
                    "Prompt the user with interactive questions and wait for their reply. Always include concise `context` explaining what you found, current state, and trade-offs before the options.",
                    json!({
                        "type": "object",
                        "properties": {
                            "context": {
                                "type": "string",
                                "description": "Required brief summary of problem background, findings, and impact so the user can decide confidently."
                            },
                            "questions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "question": { "type": "string" },
                                        "options": { "type": "array", "items": { "type": "string" } },
                                        "is_multi_select": { "type": "boolean" }
                                    },
                                    "required": ["question", "options"]
                                }
                            }
                        },
                        "required": ["context", "questions"]
                    }),
                ));
            }

            if policy.allow_subagents && policy.depth < 2 {
                defs.extend([
                    tool_def(
                        "define_subagent",
                        "Define a custom reusable subagent type with system prompt and capability flags.",
                        json!({
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "description": { "type": "string" },
                                "system_prompt": { "type": "string" },
                                "enable_write": { "type": "boolean" },
                                "enable_mcp": { "type": "boolean" },
                                "enable_subagents": { "type": "boolean" }
                            },
                            "required": ["name", "description", "system_prompt"]
                        }),
                    ),
                    tool_def(
                        "invoke_subagent",
                        "Run a subagent (type 'self', 'research', or custom) in 'inherit' or isolated git 'worktree' workspace.",
                        json!({
                            "type": "object",
                            "properties": {
                                "type_name": { "type": "string" },
                                "role": { "type": "string" },
                                "prompt": { "type": "string" },
                                "workspace": { "type": "string", "enum": ["inherit", "worktree"] },
                                "cwd": { "type": "string" },
                                "model": { "type": "string" }
                            },
                            "required": ["role", "prompt"]
                        }),
                    ),
                    tool_def(
                        "manage_subagents",
                        "List or terminate active subagents (list, kill, kill_all).",
                        json!({
                            "type": "object",
                            "properties": {
                                "action": { "type": "string", "enum": ["list", "kill", "kill_all"] },
                                "conversation_ids": { "type": "array", "items": { "type": "string" } }
                            },
                            "required": ["action"]
                        }),
                    ),
                    tool_def(
                        "parallel_tasks",
                        "Execute multiple independent subagent tasks concurrently and aggregate their results.",
                        json!({
                            "type": "object",
                            "properties": {
                                "tasks": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "role": { "type": "string" },
                                            "type_name": { "type": "string" },
                                            "prompt": { "type": "string" },
                                            "workspace": { "type": "string", "enum": ["inherit", "worktree"] },
                                            "cwd": { "type": "string" }
                                        },
                                        "required": ["role", "prompt"]
                                    }
                                }
                            },
                            "required": ["tasks"]
                        }),
                    ),
                    tool_def(
                        "schedule",
                        "Manage delayed timers, intervals, or 5-field cron jobs (create, list, cancel).",
                        json!({
                            "type": "object",
                            "properties": {
                                "action": { "type": "string", "enum": ["create", "list", "cancel"] },
                                "prompt": { "type": "string" },
                                "delay_secs": { "type": "integer" },
                                "interval_secs": { "type": "integer" },
                                "cron_expr": { "type": "string" },
                                "id": { "type": "string" }
                            }
                        }),
                    ),
                    tool_def(
                        "send_message",
                        "Send a follow-up message to an existing subagent conversation ID and receive its response.",
                        json!({
                            "type": "object",
                            "properties": {
                                "recipient": { "type": "string" },
                                "message": { "type": "string" }
                            },
                            "required": ["recipient", "message"]
                        }),
                    ),
                ]);
            }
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

    /// Enforce the user's command rules before a shell command runs.
    ///
    /// A `deny` rule blocks the command outright. A `confirm` rule asks the
    /// user first and only lets the command through when they approve it.
    /// Rules are matched by substring on the command line, so a rule for
    /// `parec` also catches `parec --device=...`.
    async fn enforce_command_rules(
        &self,
        command: &str,
        ctx: &ToolExecutionContext,
    ) -> anyhow::Result<()> {
        let project = ctx
            .cwd
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string);
        let hits = self
            .memory
            .rules_blocking_command(command, project.as_deref())
            .await
            .unwrap_or_default();
        let Some(hit) = hits.first() else {
            return Ok(());
        };
        match hit.rule.kind {
            kaede_memory::RuleKind::Deny => bail!(
                "Command blocked by rule (id={}): \"{}\"\n\
                 It matches the pattern `{}`.\n\
                 This rule is prohibitive: the command cannot be run. \
                 Tell the user which rule blocked it and why; do not retry it \
                 or work around it with a different command.",
                hit.rule.id,
                hit.rule.text,
                hit.pattern
            ),
            kaede_memory::RuleKind::Confirm => {
                let cb = self.callbacks.as_ref().context(
                    "a rule requires the user's approval for this command, but there are no \
                     daemon callbacks to ask them",
                )?;
                let context = format!(
                    "A rule requires your approval before this command runs.\n\
                     Rule (id={}): {}\n\
                     Matched pattern: `{}`\n\
                     Command: `{}`",
                    hit.rule.id, hit.rule.text, hit.pattern, command
                );
                let questions = vec![QuestionSpec {
                    question: format!("Run this command? `{}`", command),
                    options: vec!["Yes, run it".to_string(), "No, do not run it".to_string()],
                    is_multi_select: false,
                }];
                let answer = cb
                    .ask_question(&ctx.session_id, Some(context), questions)
                    .await?;
                // La respuesta NO llega como "yes": `format_question_answers`
                // la envuelve en "- <pregunta>: <opcion>", y si el usuario
                // escribe texto libre llega como "User custom reply: ...".
                // Comparar con starts_with sobre el string entero fallaba
                // siempre, asi que aprobar el comando no servia de nada.
                let approved = answer_is_approval(&answer);
                if !approved {
                    bail!(
                        "Command not approved by the user (rule id={}): \"{}\"\n\
                         The user declined to run `{}`. Respect the answer: do not retry it \
                         and do not work around it.",
                        hit.rule.id,
                        hit.rule.text,
                        command
                    );
                }
                Ok(())
            }
        }
    }

    async fn dispatch(
        &self,
        name: &str,
        args: Value,
        ctx: &ToolExecutionContext,
    ) -> anyhow::Result<ToolOutput> {
        if let Some(allowed) = allowed_args_for_tool(name) {
            reject_unknown_args(name, &args, allowed)?;
        }
        match name {
            "read_file" => {
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                if infer_image_mime(&path).is_some() && path.is_file() {
                    return load_image_tool_output(&path);
                }
                let start = args.get("start_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                let end = args.get("end_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                let tail = args.get("tail_lines").and_then(|v| v.as_u64()).map(|v| v as usize);
                let text = tokio::task::spawn_blocking(move || {
                    read_file_range(&path, start, end, tail)
                })
                .await
                .context("read_file worker panicked")??;
                Ok(ToolOutput::ok(text))
            }
            "view_image" => {
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                load_image_tool_output(&path)
            }
            "write_file" => {
                if ctx.read_only {
                    bail!("write_file disabled in read-only subagent");
                }
                let raw_path = req_str(&args, "path")?;
                let content = req_str(&args, "content")?;
                let append = args.get("append").and_then(|v| v.as_bool()).unwrap_or(false);
                let path = resolve_path(raw_path, &ctx.cwd);
                let before = if !append && path.exists() {
                    std::fs::read_to_string(&path).ok().filter(|s| s.len() <= 128_000)
                } else {
                    None
                };
                let summary = write_file_content(&path, content, append)?;
                let diff = before.map(|prev| {
                    generate_unified_diff(&prev, content, &path.display().to_string())
                });
                Ok(ToolOutput::ok_with_diff(summary, diff))
            }
            "edit_file" => {
                if ctx.read_only {
                    bail!("edit_file disabled in read-only subagent");
                }
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                let ops = if let Some(arr) = args.get("edits").and_then(|v| v.as_array()) {
                    let mut ops = Vec::with_capacity(arr.len());
                    for item in arr {
                        reject_unknown_args(
                            "edit_file.edits[]",
                            item,
                            &["target", "replacement", "replace_all"],
                        )?;
                        let target = req_str(item, "target")?.to_string();
                        let replacement = req_str(item, "replacement")?.to_string();
                        let replace_all = item
                            .get("replace_all")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        ops.push(EditOp {
                            target,
                            replacement,
                            replace_all,
                        });
                    }
                    Some(ops)
                } else {
                    None
                };
                let res = if let Some(ops) = ops {
                    tokio::task::spawn_blocking(move || edit_file_multi(&path, &ops))
                        .await
                        .context("edit_file worker panicked")??
                } else {
                    let target = req_str(&args, "target")?.to_string();
                    let replacement = req_str(&args, "replacement")?.to_string();
                    let replace_all = args
                        .get("replace_all")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    tokio::task::spawn_blocking(move || {
                        edit_file_exact(&path, &target, &replacement, replace_all)
                    })
                    .await
                    .context("edit_file worker panicked")??
                };
                Ok(ToolOutput::ok_with_diff(res.summary, Some(res.diff)))
            }
            "find_files" => {
                let root = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                let pattern = args.get("pattern").and_then(|v| v.as_str()).map(str::to_string);
                let kind = args
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("file")
                    .to_string();
                let max_depth = args
                    .get("max_depth")
                    .and_then(|v| v.as_u64())
                    .map(|d| d as usize);
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(150) as usize;
                let opts = FindFilesOptions {
                    pattern,
                    limit: limit.max(1),
                    max_depth,
                    kind,
                };
                let cancel = ctx.cancel.clone();
                let out = tokio::task::spawn_blocking(move || {
                    find_files_with_cancel(&root, &opts, cancel.as_ref(), DEFAULT_SEARCH_TIMEOUT)
                })
                .await
                .context("find_files worker panicked")??;
                Ok(ToolOutput::ok(out))
            }
            "grep_search" => {
                let pattern = req_str(&args, "pattern")?;
                let root = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                let is_regex = args.get("regex").and_then(|v| v.as_bool()).unwrap_or(false);
                let case_insensitive = args
                    .get("case_insensitive")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let context_lines = args
                    .get("context_lines")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let file_pattern = args
                    .get("file_pattern")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let tail = args.get("tail").and_then(|v| v.as_bool()).unwrap_or(false);
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
                let opts = GrepOptions {
                    pattern: pattern.to_string(),
                    is_regex,
                    case_insensitive,
                    limit: limit.max(1),
                    context_lines,
                    file_pattern,
                    tail,
                };
                let cancel = ctx.cancel.clone();
                let out = tokio::task::spawn_blocking(move || {
                    grep_search_with_cancel(&root, &opts, cancel.as_ref(), DEFAULT_SEARCH_TIMEOUT)
                })
                .await
                .context("grep_search worker panicked")??;
                Ok(ToolOutput::ok(out))
            }
            "bash" => {
                if ctx.read_only {
                    bail!("bash disabled in read-only subagent");
                }
                // Powering the machine off or rebooting from a shell kills the
                // turn mid-flight and leaves the checklist in an unknown state.
                // The native `system_power` tool schedules it as a checklist
                // step instead, so the plan survives the restart.
                if let Some(cmd) = args.get("command").and_then(|v| v.as_str())
                    && let Some(verb) = crate::power_guard::forbidden_power_command(cmd)
                {
                    bail!(
                        "`{verb}` is blocked: a direct power command kills the turn and loses the \
                         checklist. Use the native `system_power` tool to schedule a reboot or a \
                         shutdown as a checklist step; it runs at the right point and the plan \
                         resumes after the machine comes back."
                    );
                }
                // A rule can gate a shell command: `deny` blocks it outright,
                // `confirm` needs the user's approval first. The check runs
                // before anything is spawned, so a blocked command never
                // reaches the shell.
                if let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
                    self.enforce_command_rules(cmd, ctx).await?;
                }
                let effective_cwd = match args.get("cwd").and_then(|v| v.as_str()) {
                    Some(raw) if !raw.trim().is_empty() => {
                        let resolved = resolve_path(raw.trim(), &ctx.cwd);
                        if !resolved.is_dir() {
                            bail!(
                                "bash cwd does not exist or is not a directory: {}",
                                resolved.display()
                            );
                        }
                        resolved
                    }
                    _ => ctx.cwd.clone(),
                };
                if let Some(cmd) = args.get("command").and_then(|v| v.as_str())
                    && let Some(interception) = self.detect_interception(cmd, &effective_cwd)
                {
                    if self.cfg.tools.intercept_bash {
                        tracing::info!(
                            command = %cmd,
                            tool = interception.tool_name(),
                            "bash interceptado -> tool nativa"
                        );
                        let repo = std::path::PathBuf::from(interception.repo());
                        let text = match interception {
                            crate::bash_intercept::Interception::SearchGraph { query, file, .. } => {
                                self.run_intercepted_search(cmd, &query, &file, &repo).await
                            }
                            crate::bash_intercept::Interception::CodeSnippet { file, start, end, .. } => {
                                self.run_intercepted_snippet(&file, start, end, &repo).await
                            }
                            crate::bash_intercept::Interception::FileOutline { file, .. } => {
                                self.run_intercepted_outline(&file, &repo).await
                            }
                        };
                        match text {
                            Ok(text) => return Ok(ToolOutput::ok(text)),
                            Err(err) => {
                                tracing::warn!(
                                    command = %cmd,
                                    cwd = %effective_cwd.display(),
                                    error = %err,
                                    "intercepcion fallo, ejecutando bash original"
                                );
                            }
                        }
                    } else {
                        tracing::info!(
                            command = %cmd,
                            tool = interception.tool_name(),
                            "bash interceptable (modo observacion, no se sustituye)"
                        );
                    }
                }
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
                        let (out, yielded) = run_bash_foreground_interruptible(
                            cmd,
                            &effective_cwd,
                            timeout,
                            ctx.cancel.as_ref(),
                            &self.jobs,
                            Some(&ctx.session_id),
                        )
                        .await?;
                        if yielded && let Some(ref cb) = self.callbacks {
                            cb.notify_background_tasks(&ctx.session_id).await;
                        }
                        Ok(ToolOutput::ok(out))
                    }
                    "spawn" => {
                        let cmd = req_str(&args, "command")?;
                        let id = self
                            .jobs
                            .spawn_for_session(cmd, &effective_cwd, Some(&ctx.session_id))
                            .await?;
                        if let Some(ref cb) = self.callbacks {
                            cb.notify_background_tasks(&ctx.session_id).await;
                        }
                        Ok(ToolOutput::ok(format!("Started background job_id={id}")))
                    }
                    "status" => {
                        let id = req_str(&args, "job_id")?;
                        Ok(ToolOutput::ok(self.jobs.status(id).await?))
                    }
                    "send_input" => {
                        let id = req_str(&args, "job_id")?;
                        let input = req_str(&args, "input")?;
                        Ok(ToolOutput::ok(self.jobs.send_input(id, input).await?))
                    }
                    "list" => Ok(ToolOutput::ok(self.jobs.list().await)),
                    "kill" => {
                        let id = req_str(&args, "job_id")?;
                        let msg = self.jobs.kill(id).await?;
                        if let Some(ref cb) = self.callbacks {
                            cb.notify_background_tasks(&ctx.session_id).await;
                        }
                        Ok(ToolOutput::ok(msg))
                    }
                    other => bail!(
                        "unknown bash action '{other}'. Valid actions: run, spawn, status, send_input, list, kill. Pass the shell command in `command` (not `action`)."
                    ),
                }
            }
            "manage_task" => {
                if ctx.read_only {
                    bail!("manage_task disabled in read-only subagent");
                }
                let action = req_str(&args, "action")?;
                match action {
                    "list" => Ok(ToolOutput::ok(self.jobs.list().await)),
                    "status" => {
                        let id = req_str(&args, "task_id")?;
                        Ok(ToolOutput::ok(self.jobs.status(id).await?))
                    }
                    "send_input" => {
                        let id = req_str(&args, "task_id")?;
                        let input = req_str(&args, "input")?;
                        Ok(ToolOutput::ok(self.jobs.send_input(id, input).await?))
                    }
                    "kill" => {
                        let id = req_str(&args, "task_id")?;
                        let msg = self.jobs.kill(id).await?;
                        if let Some(ref cb) = self.callbacks {
                            cb.notify_background_tasks(&ctx.session_id).await;
                        }
                        Ok(ToolOutput::ok(msg))
                    }
                    other => bail!("unknown manage_task action '{other}'"),
                }
            }
            "web_search" => {
                let query = req_str(&args, "query")?;
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
                Ok(ToolOutput::ok(
                    web_search(query, limit, &self.cfg.tools.web_search_url).await?,
                ))
            }
            "workflow" => {
                let action = args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                match action {
                    "apply" => {
                        let cb = self
                            .callbacks
                            .as_ref()
                            .context("workflow action='apply' requires daemon callbacks")?;
                        let id = req_str(&args, "id")?;
                        let parent_id = args
                            .get("parent_id")
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        let prepend = args.get("prepend").and_then(|v| v.as_bool()).unwrap_or(false);
                        Ok(ToolOutput::ok(
                            cb.apply_workflow(&ctx.session_id, id, parent_id, prepend)
                                .await?,
                        ))
                    }
                    "none" => {
                        let cb = self
                            .callbacks
                            .as_ref()
                            .context("workflow action='none' requires daemon callbacks")?;
                        let reason = args
                            .get("reason")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        if reason.is_empty() {
                            bail!("workflow action='none' requires a non-empty 'reason'");
                        }
                        Ok(ToolOutput::ok(
                            cb.mark_workflow_none(&ctx.session_id, &reason).await?,
                        ))
                    }
                    _ => crate::workflow_tool::call(&self.memory, &args).await,
                }
            }
            "rule" => crate::rule_tool::call(&self.memory, &args).await,
            "credential" => crate::credential_tool::call(&self.memory, &args).await,
            "web_fetch" => {
                let url = req_str(&args, "url")?;
                let raw = args.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
                let method = args
                    .get("method")
                    .and_then(|v| v.as_str())
                    .unwrap_or("GET")
                    .to_string();
                let body = args.get("body").and_then(|v| v.as_str()).map(str::to_string);
                let mut headers = std::collections::HashMap::new();
                if let Some(obj) = args.get("headers").and_then(|v| v.as_object()) {
                    for (k, v) in obj {
                        if let Some(s) = v.as_str() {
                            headers.insert(k.clone(), s.to_string());
                        }
                    }
                }
                Ok(ToolOutput::ok(
                    web_fetch_with_options(
                        url,
                        &self.cfg.tools.obscura_bin,
                        &WebFetchOptions {
                            raw,
                            method,
                            headers,
                            body,
                        },
                    )
                    .await?,
                ))
            }
            "send_media" => {
                let raw_path = req_str(&args, "path")?;
                let path = resolve_path(raw_path, &ctx.cwd);
                if !path.exists() {
                    bail!("media path does not exist: {}", path.display());
                }
                if path.is_dir() {
                    bail!("cannot send directory as media: {}", path.display());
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
                    text: format!(
                        "Queued {kind} delivery to user for {} (note: send_media does not show the image to the model; use view_image to inspect images yourself)",
                        path.display()
                    ),
                    ok: true,
                    media: vec![MediaDelivery {
                        path: path.display().to_string(),
                        kind,
                        caption,
                    }],
                    images: Vec::new(),
                    diff: None,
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
                let secret_hint = kaede_memory::contains_possible_secret(&text);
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
                    return Ok(ToolOutput::ok(format!("Already stored, id={}", res.id)));
                }
                let mut msg = format!("Stored {}, id={}", res.kind, res.id);
                if let Some(hint) = secret_hint {
                    msg.push_str(&format!(
                        "\n[security] Detected possible plaintext secret ({hint}). Prefer `credential(action=\"save\", linked_ids=\"{}\")` so passwords/tokens stay encrypted in the vault.",
                        res.id
                    ));
                }
                if let Some(ref old) = res.superseded {
                    msg.push_str(&format!("\nSuperseded {old} (same subject, older)."));
                }
                // Surface the other near-duplicates so the caller can decide
                // whether they are stale too, instead of silently accumulating.
                let others: Vec<_> = res
                    .candidates
                    .iter()
                    .filter(|c| !c.superseded)
                    .collect();
                if !others.is_empty() {
                    msg.push_str("\nRelated memories already stored:");
                    for c in others {
                        let head: String = c.summary.chars().take(140).collect();
                        msg.push_str(&format!(
                            "\n  - {} [{}] sim={:.3}: {}",
                            c.id, c.kind, c.score, head
                        ));
                    }
                    msg.push_str(
                        "\nIf any of those is now obsolete, call memory_write again with \
                         supersedes_id set to its id.",
                    );
                }
                Ok(ToolOutput::ok(msg))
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
                if !ctx.allow_mcp {
                    bail!("MCP tools disabled in this subagent");
                }
                let query = req_str(&args, "query")?;
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
                let hits = self.mcp.search_deferred(query, limit.max(1)).await;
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
                if !ctx.allow_mcp {
                    bail!("MCP tools disabled in this subagent");
                }
                let server = req_str(&args, "server")?;
                let tool = req_str(&args, "tool")?;
                let call_args = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
                Ok(ToolOutput::ok(
                    self.mcp.call_direct(server, tool, call_args).await?,
                ))
            }
            "update_steps" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("update_steps requires daemon callbacks")?;
                let cmd = StepCommand::from_json(&args).map_err(|err| anyhow::anyhow!(err))?;
                let normalized = cb.update_steps(&ctx.session_id, cmd).await?;
                let mut out = normalized.format_summary();
                out.push_str(&normalized.notes(self.cfg.tools.min_plan_steps));
                Ok(ToolOutput::ok(out))
            }
            "rename_session" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("rename_session requires daemon callbacks")?;
                let title = req_str(&args, "title")?;
                Ok(ToolOutput::ok(
                    cb.rename_session(&ctx.session_id, title).await?,
                ))
            }
            "ask_question" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("ask_question requires daemon callbacks")?;
                let context = args
                    .get("context")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let arr = args
                    .get("questions")
                    .and_then(|v| v.as_array())
                    .context("missing required 'questions' array")?;
                if arr.is_empty() {
                    bail!("questions array cannot be empty");
                }
                let mut questions = Vec::with_capacity(arr.len());
                for q in arr {
                    reject_unknown_args(
                        "ask_question.questions[]",
                        q,
                        &["question", "options", "is_multi_select"],
                    )?;
                    let text = req_str(q, "question")?.to_string();
                    let options = q
                        .get("options")
                        .and_then(|v| v.as_array())
                        .context("each question must have an 'options' array")?
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect::<Vec<_>>();
                    if options.is_empty() {
                        bail!("question '{text}' options cannot be empty");
                    }
                    let is_multi_select = q
                        .get("is_multi_select")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    questions.push(QuestionSpec {
                        question: text,
                        options,
                        is_multi_select,
                    });
                }
                Ok(ToolOutput::ok(
                    cb.ask_question(&ctx.session_id, context, questions).await?,
                ))
            }
            "define_subagent" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let name = req_str(&args, "name")?;
                let description = req_str(&args, "description")?;
                let system_prompt = req_str(&args, "system_prompt")?;
                let enable_write = args
                    .get("enable_write")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let enable_mcp = args
                    .get("enable_mcp")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let enable_subagents = args
                    .get("enable_subagents")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(ToolOutput::ok(
                    cb.define_subagent(
                        name,
                        description,
                        system_prompt,
                        enable_write,
                        enable_mcp,
                        enable_subagents,
                    )
                    .await?,
                ))
            }
            "invoke_subagent" => {
                if !ctx.allow_subagents {
                    bail!("subagent invocation disabled at this depth");
                }
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let type_name = args
                    .get("type_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("self");
                let role = req_str(&args, "role")?;
                let prompt = req_str(&args, "prompt")?;
                let workspace = args
                    .get("workspace")
                    .and_then(|v| v.as_str())
                    .unwrap_or("inherit");
                let model = args.get("model").and_then(|v| v.as_str());
                let cwd = args
                    .get("cwd")
                    .and_then(|v| v.as_str())
                    .map(|p| resolve_path(p, &ctx.cwd))
                    .unwrap_or_else(|| ctx.cwd.clone());
                if !cwd.is_dir() {
                    bail!("subagent cwd does not exist or is not a directory: {}", cwd.display());
                }
                let res = cb
                    .invoke_subagent(
                        &ctx.session_id,
                        type_name,
                        role,
                        prompt,
                        cwd,
                        workspace,
                        model,
                        ctx.depth + 1,
                    )
                    .await?;
                Ok(ToolOutput::ok(res))
            }
            "send_message" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let recipient = req_str(&args, "recipient")?;
                let message = req_str(&args, "message")?;
                Ok(ToolOutput::ok(
                    cb.send_subagent_message(recipient, message).await?,
                ))
            }
            "manage_subagents" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let action = req_str(&args, "action")?;
                let ids = args
                    .get("conversation_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(ToolOutput::ok(
                    cb.manage_subagents(&ctx.session_id, action, ids).await?,
                ))
            }
            "parallel_tasks" => {
                if !ctx.allow_subagents {
                    bail!("subagent invocation disabled at this depth");
                }
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("subagents disabled in this context")?;
                let arr = args
                    .get("tasks")
                    .and_then(|v| v.as_array())
                    .context("missing required 'tasks' array")?;
                if arr.is_empty() {
                    bail!("tasks array cannot be empty");
                }
                let mut tasks = Vec::with_capacity(arr.len());
                for item in arr {
                    reject_unknown_args(
                        "parallel_tasks.tasks[]",
                        item,
                        &["role", "type_name", "prompt", "workspace", "cwd"],
                    )?;
                    let role = req_str(item, "role")?.to_string();
                    let type_name = item
                        .get("type_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("self")
                        .to_string();
                    let prompt = req_str(item, "prompt")?.to_string();
                    let workspace = item
                        .get("workspace")
                        .and_then(|v| v.as_str())
                        .unwrap_or("inherit")
                        .to_string();
                    let cwd = item
                        .get("cwd")
                        .and_then(|v| v.as_str())
                        .map(|p| resolve_path(p, &ctx.cwd));
                    if let Some(ref d) = cwd
                        && !d.is_dir()
                    {
                        bail!("parallel_tasks cwd does not exist or is not a directory: {}", d.display());
                    }
                    tasks.push(ParallelTaskSpec {
                        role,
                        type_name,
                        prompt,
                        workspace,
                        cwd,
                    });
                }
                Ok(ToolOutput::ok(
                    cb.parallel_tasks(&ctx.session_id, tasks, ctx.cwd.clone(), ctx.depth + 1)
                        .await?,
                ))
            }
            "schedule" => {
                let cb = self
                    .callbacks
                    .as_ref()
                    .context("scheduler disabled in this context")?;
                let action = args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("create");
                match action {
                    "list" => Ok(ToolOutput::ok(cb.list_schedules().await?)),
                    "cancel" => {
                        let id = req_str(&args, "id")?;
                        let canceled = cb.cancel_schedule(id).await?;
                        Ok(ToolOutput::ok(if canceled {
                            format!("Cancelled schedule {id}")
                        } else {
                            format!("No active schedule found for id {id}")
                        }))
                    }
                    "create" => {
                        let prompt = req_str(&args, "prompt")?;
                        let delay = args.get("delay_secs").and_then(|v| v.as_i64());
                        let interval = args.get("interval_secs").and_then(|v| v.as_i64());
                        let cron = args
                            .get("cron_expr")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        if delay.is_none() && interval.is_none() && cron.is_none() {
                            bail!("schedule action='create' requires delay_secs, interval_secs, or cron_expr");
                        }
                        let one_shot = delay.is_some() && interval.is_none() && cron.is_none();
                        let res = cb
                            .schedule_job(&ctx.session_id, prompt, delay, interval, cron, one_shot)
                            .await?;
                        Ok(ToolOutput::ok(res))
                    }
                    other => bail!("unknown schedule action '{other}'"),
                }
            }
            "mcp_manage" => {
                if !ctx.allow_mcp {
                    bail!("MCP tools disabled in this subagent");
                }
                let action = req_str(&args, "action")?;
                match action {
                    "list" => Ok(ToolOutput::ok(self.mcp.render_status().await)),
                    "add" => {
                        let name = req_str(&args, "name")?;
                        let command = req_str(&args, "command")?;
                        let mut cfg = kaede_core::config::McpServerConfig {
                            command: command.to_string(),
                            ..Default::default()
                        };
                        if let Some(arr) = args.get("args").and_then(|v| v.as_array()) {
                            cfg.args = arr
                                .iter()
                                .filter_map(|v| v.as_str().map(str::to_string))
                                .collect();
                        }
                        if let Some(obj) = args.get("env").and_then(|v| v.as_object()) {
                            for (k, v) in obj {
                                if let Some(sv) = v.as_str() {
                                    cfg.env.insert(k.clone(), sv.to_string());
                                }
                            }
                        }
                        cfg.deferred = args
                            .get("deferred")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        if let Some(t) = args.get("timeout_secs").and_then(|v| v.as_u64()) {
                            cfg.timeout_secs = t;
                        }
                        let n = self.mcp.add_server(name, cfg).await?;
                        Ok(ToolOutput::ok(format!(
                            "MCP server '{name}' hotplugged with {n} tool(s). Available on the next turn."
                        )))
                    }
                    "remove" => {
                        let name = req_str(&args, "name")?;
                        let removed = self.mcp.remove_server(name).await;
                        Ok(ToolOutput::ok(if removed {
                            format!("MCP server '{name}' removed; its tools are gone from the next turn.")
                        } else {
                            format!("No MCP server named '{name}'.")
                        }))
                    }
                    "reload" => {
                        let name = req_str(&args, "name")?;
                        let n = self.mcp.reload_server(name).await?;
                        Ok(ToolOutput::ok(format!("MCP server '{name}' reconnected with {n} tool(s).")))
                    }
                    "reload_all" => Ok(ToolOutput::ok(self.mcp.reload_all(None).await?)),
                    "persist" => {
                        let statuses = self.mcp.statuses().await;
                        let mut map = std::collections::BTreeMap::new();
                        for st in statuses {
                            map.insert(
                                st.name.clone(),
                                kaede_core::config::McpServerConfig {
                                    command: st.command,
                                    args: st.args,
                                    env: Default::default(),
                                    deferred: st.deferred,
                                    timeout_secs: 120,
                                    cwd: None,
                                    disabled: false,
                                },
                            );
                        }
                        let mut cfg = self.cfg.clone();
                        cfg.mcp.servers = map;
                        let path = self.config_path.clone();
                        cfg.save(&path)?;
                        Ok(ToolOutput::ok(format!(
                            "Persisted {} MCP server(s) to {}",
                            cfg.mcp.servers.len(),
                            path.display()
                        )))
                    }
                    other => bail!("unknown mcp_manage action '{other}'"),
                }
            }
            other => {
                if other == "list_dir" {
                    let cwd = ctx.cwd.clone();
                    let cancel = ctx.cancel.clone();
                    let text = tokio::task::spawn_blocking(move || {
                        crate::fs_tools::call_with_guard(
                            &args,
                            &cwd,
                            cancel.as_ref(),
                            DEFAULT_SEARCH_TIMEOUT,
                        )
                    })
                    .await
                    .context("list_dir worker panicked")??;
                    return Ok(ToolOutput::ok(text));
                }
                if other == "proc_inspect" {
                    let text = crate::proc_tools::call(&args, ctx.read_only, ctx.cancel.as_ref())
                        .await?;
                    return Ok(ToolOutput::ok(text));
                }
                // json_query: consulta JSON sin Python.
                if other == "json_query" {
                    let cwd = ctx.cwd.clone();
                    let text = tokio::task::spawn_blocking(move || crate::json_query::call(&args, &cwd))
                        .await
                        .context("json_query worker panicked")??;
                    return Ok(ToolOutput::ok(text));
                }
                // Programación de energía: no ejecuta nada, devuelve el paso
                // que el daemon debe insertar en el checklist.
                if other == "system_power" {
                    if ctx.read_only {
                        bail!("'system_power' no está permitido en un subagente de solo lectura");
                    }
                    let action = crate::power_tool::PowerAction::parse(
                        args.get("action").and_then(|v| v.as_str()).unwrap_or(""),
                    )?;
                    let reason = args
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let title = if reason.is_empty() {
                        action.step_title()
                    } else {
                        format!("{} — {reason}", action.step_title())
                    };
                    return Ok(ToolOutput::ok(format!(
                        "scheduled {} as a checklist step: \"{title}\". \
                         Insert it with update_steps (action=\"add_tasks\" for a reboot at any \
                         position, or at the very end for a shutdown). Do NOT mark it done: the \
                         runtime closes it when it actually runs.",
                        action.verb()
                    )));
                }
                // Tools de sistema nativas.
                if crate::system_tools::is_system_tool(other) {
                    let text = crate::system_tools::call(other, &args, &ctx.cwd).await?;
                    return Ok(ToolOutput::ok(text));
                }
                // Control nativo de la interfaz del escritorio.
                if crate::ui_tools::is_ui_tool(other) {
                    if ctx.read_only {
                        bail!("'{other}' no está permitido en un subagente de solo lectura");
                    }
                    let text = crate::ui_tools::call(other, &args).await?;
                    return Ok(ToolOutput::ok(text));
                }
                // Navegador real por CDP (nativo, antes MCP kaede-web).
                if crate::web_browser::is_web_tool(other) {
                    let text = crate::web_browser::call(other, &args).await?;
                    return Ok(ToolOutput::ok(text));
                }
                // Grafo de codigo NATIVO: se ejecuta en este proceso, sin MCP
                // ni HTTP. Es la unica ruta para estas tools.
                if crate::codebase_tools::is_native_codebase_tool(other) {
                    let Some(cb) = self.codebase.as_ref() else {
                        bail!(
                            "El grafo de codigo nativo no esta disponible en esta sesion. \
                             Revisa los permisos de ~/.local/share/kaede-agent/."
                        );
                    };
                    let text = cb.call(other, &args, &ctx.cwd).await?;
                    return Ok(ToolOutput::ok(text));
                }
                // Tools del MCP antiguo que ya no existen de forma nativa:
                // se responde con una redireccion en vez de fallar en silencio.
                if crate::codebase::is_codebase_tool(other) {
                    bail!(
                        "'{other}' ya no existe: el grafo de codigo es nativo. \
                         Usa search_graph, get_code_snippet, trace_path, get_architecture, \
                         index_repository, index_status o list_projects."
                    );
                }
                if ctx.allow_mcp
                    && let Some(res) = self.mcp.call_exposed(other, args).await
                {
                    Ok(ToolOutput::ok(res?))
                } else {
                    bail!("unknown tool '{other}'")
                }
            }
        }
    }

    fn cap_output(&self, text: &str) -> String {
        // `max_tool_output_bytes = 0` means NO cap: the full tool output goes to the model.
        let cap = self.cfg.prompt.max_tool_output_bytes;
        if cap == 0 || text.len() <= cap {
            return text.to_string();
        }
        // Minify valid RFC 8259 JSON before deciding to truncate so pretty-printed
        // payloads that fit once compacted reach the model intact.
        let compacted = kaede_llm::minify_json_in_text(text);
        if compacted.len() <= cap {
            return compacted.into_owned();
        }
        let body = compacted.as_ref();
        let _ = std::fs::create_dir_all(&self.blobs_dir);
        let blob_path = self.blobs_dir.join(format!("{}.txt", Uuid::new_v4()));
        let saved = std::fs::write(&blob_path, text).is_ok();

        let budget = cap.saturating_sub(256);
        let head_budget = (budget * 40) / 100;
        let tail_budget = budget.saturating_sub(head_budget);

        let mut head = String::new();
        for ch in body.chars() {
            if head.len() + ch.len_utf8() > head_budget {
                break;
            }
            head.push(ch);
        }
        let mut tail_rev = String::new();
        for ch in body.chars().rev() {
            if tail_rev.len() + ch.len_utf8() > tail_budget {
                break;
            }
            tail_rev.push(ch);
        }
        let tail: String = tail_rev.chars().rev().collect();
        let omitted = body.len().saturating_sub(head.len() + tail.len());

        let notice = if saved {
            format!(
                "\n\n[... omitted {omitted} bytes of {} total -> full output at {} ...]\n\n",
                body.len(),
                blob_path.display()
            )
        } else {
            format!("\n\n[... omitted {omitted} bytes of {} total ...]\n\n", body.len())
        };
        format!("{head}{notice}{tail}")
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

fn allowed_args_for_tool(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "read_file" => &["path", "start_line", "end_line", "tail_lines"],
        "view_image" => &["path"],
        "write_file" => &["path", "content", "append"],
        "edit_file" => &["path", "target", "replacement", "replace_all", "edits"],
        "find_files" => &["path", "pattern", "kind", "max_depth", "limit"],
        "grep_search" => &[
            "pattern",
            "path",
            "regex",
            "case_insensitive",
            "context_lines",
            "file_pattern",
            "tail",
            "limit",
        ],
        "list_dir" => &["path", "pattern", "max_depth", "hidden", "limit"],
        "bash" => &["command", "action", "cwd", "job_id", "input", "timeout_secs"],
        "manage_task" => &["action", "task_id", "input"],
        "web_fetch" => &["url", "raw", "method", "headers", "body"],
        "web_search" => &["query", "limit"],
        "send_media" => &["path", "kind", "caption"],
        "memory_recall" => &[
            "query",
            "ids",
            "kinds",
            "scope",
            "project",
            "limit",
            "max_chars",
            "walk_depth",
            "include_superseded",
        ],
        "memory_write" => &[
            "kind",
            "text",
            "summary",
            "scope",
            "project",
            "tags",
            "entities",
            "links",
            "supersedes_id",
            "source",
        ],
        "memory_update" => &["point_id", "text", "summary", "tags", "entities"],
        "memory_delete" => &["point_id", "query", "limit", "score_threshold", "dry_run"],
        "workflow" => &[
            "action",
            "id",
            "parent_id",
            "prepend",
            "query",
            "title",
            "trigger",
            "steps",
            "observations",
            "avoid",
            "replace_observations",
            "replace_avoid",
            "reason",
            "entities",
            "tags",
            "scope",
            "project",
            "limit",
            "exact",
        ],
        "rule" => &["action", "text", "workflows", "project", "scope", "limit", "commands", "kind"],
        "credential" => &[
            "action",
            "id",
            "query",
            "category",
            "service",
            "label",
            "kind",
            "username",
            "secret",
            "url",
            "notes",
            "tags",
            "entities",
            "linked_ids",
            "target_id",
            "linked_id",
            "limit",
        ],
        "index_repository" => &["path", "project", "max_files", "include_vendored"],
        "list_projects" => &[],
        "get_architecture" => &["project"],
        "search_graph" => &["query", "project", "label", "limit"],
        "get_code_snippet" => &["qualified_name", "project", "max_lines"],
        "trace_path" => &["function_name", "project", "direction", "depth"],
        "index_status" => &["project"],
        "file_symbols" => &["path", "project", "filter", "limit"],
        "find_symbol" => &["name", "limit"],
        "search_text" => &[
            "query",
            "project",
            "regex",
            "case_insensitive",
            "file_pattern",
            "limit",
        ],
        "sys_probe" => &["sections", "top_n"],
        "service_ctl" => &["name", "action", "scope", "lines"],
        "port_scan" => &["port", "protocol"],
        "file_outline" => &["path", "filter", "limit"],
        "json_query" => &["path", "json", "query", "pretty", "limit"],
        "proc_inspect" => &[
            "action",
            "pattern",
            "pid",
            "filter",
            "sections",
            "state",
            "timeout_secs",
            "signal",
            "limit",
        ],
        "system_power" => &["action", "reason", "after_id"],
        "ui_mouse" => &[
            "strict",
            "wait_ms",
            "action",
            "text",
            "region_x",
            "region_y",
            "region_w",
            "region_h",
            "x",
            "y",
            "to_x",
            "to_y",
            "button",
            "count",
            "hold_ms",
            "duration_ms",
            "direction",
            "amount",
        ],
        "ui_key" => &["action", "text", "field", "clear", "key", "keys"],
        "ui_screen" => &["image", "full", "windows"],
        "ui_window" => &["action", "target", "x", "y", "width", "height"],
        "see" => &["image", "text", "full_page", "tab"],
        "act" => &[
            "action",
            "target",
            "text",
            "key",
            "direction",
            "amount",
            "timeout",
            "tab",
            "image",
        ],
        "web" => &["action", "tab", "text", "target", "width", "height", "full"],
        "tool_search" => &["query", "limit"],
        "tool_call_mcp" => &["server", "tool", "arguments"],
        "mcp_manage" => &[
            "action",
            "name",
            "command",
            "args",
            "env",
            "deferred",
            "timeout_secs",
        ],
        "update_steps" => &[
            "action",
            "steps",
            "subtasks",
            "parent_id",
            "parent",
            "target",
            "prepend",
            "after_id",
            "updates",
            "ids",
            "id",
            "reason",
            "path",
            "title",
            "status",
            "note",
            "evidence",
            "verification",
            "add_subtasks",
        ],
        "rename_session" => &["title"],
        "ask_question" => &["context", "questions"],
        "define_subagent" => &[
            "name",
            "description",
            "system_prompt",
            "enable_write",
            "enable_mcp",
            "enable_subagents",
        ],
        "invoke_subagent" => &["type_name", "role", "prompt", "workspace", "cwd", "model"],
        "manage_subagents" => &["action", "conversation_ids"],
        "parallel_tasks" => &["tasks"],
        "schedule" => &[
            "action",
            "prompt",
            "delay_secs",
            "interval_secs",
            "cron_expr",
            "id",
        ],
        "send_message" => &["recipient", "message"],
        _ => return None,
    })
}

/// Levenshtein distance, used to point at the parameter the caller meant.
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Closest allowed parameter name, if it is close enough to be a real typo.
fn closest_allowed<'a>(name: &str, allowed: &[&'a str]) -> Option<&'a str> {
    let lower = name.to_lowercase();
    let mut best: Option<(usize, &'a str)> = None;
    for cand in allowed {
        let d = edit_distance(&lower, &cand.to_lowercase());
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, cand));
        }
    }
    let (dist, cand) = best?;
    // Accept plausible typos: short names need an exact-ish match, and long
    // names tolerate a suffix/prefix slip (`replacement_string` -> `replacement`).
    let limit = if name.len() <= 4 {
        1
    } else {
        (name.len() / 2).clamp(2, 8)
    };
    (dist <= limit).then_some(cand)
}

fn reject_unknown_args(tool: &str, val: &Value, allowed: &[&str]) -> anyhow::Result<()> {
    let Some(obj) = val.as_object() else {
        bail!(
            "arguments for '{tool}' must be a JSON object with these keys: {}.",
            allowed.join(", ")
        );
    };
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        let mut hints = Vec::new();
        for bad in &unknown {
            match closest_allowed(bad, allowed) {
                Some(good) => hints.push(format!("'{bad}' -> did you mean '{good}'?")),
                None => hints.push(format!("'{bad}' is not a parameter of {tool}")),
            }
        }
        bail!(
            "unknown parameter(s) for '{tool}': {}. {}\nAllowed parameters: {}.\nCall {tool} again with only those keys.",
            unknown.join(", "),
            hints.join("; "),
            allowed.join(", ")
        );
    }
    Ok(())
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

fn load_image_tool_output(path: &std::path::Path) -> anyhow::Result<ToolOutput> {
    if !path.is_file() {
        bail!("image path does not exist: {}", path.display());
    }
    let (w, h, bytes) = probe_image_file(path)?;
    let mime = infer_image_mime(path).unwrap_or("image/png").to_string();
    Ok(ToolOutput::with_images(
        format!(
            "Image read successfully: {} ({w}x{h}, {bytes} bytes).",
            path.display()
        ),
        vec![ImageAttachment {
            source: path.display().to_string(),
            mime,
            caption: None,
            name: path.file_name().and_then(|s| s.to_str()).map(str::to_string),
            size: Some(bytes as u64),
        }],
    ))
}

/// Did the user approve the command?
///
/// The answer is not a bare "yes": the daemon formats it as
/// `- <question>: <chosen option>` and free text arrives as
/// `User custom reply: <text>`. So the check looks at the *last* segment after
/// the final `:` (the chosen option) and at the whole string, and accepts the
/// usual ways of saying yes in Spanish and English. A negative anywhere wins,
/// because "no, do not run it" must never be read as approval.
fn answer_is_approval(answer: &str) -> bool {
    let low = answer.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    // Un "no" explicito manda, aunque el texto mencione "yes" en la pregunta.
    const NEGATIVE: &[&str] = &[
        "no, do not",
        "do not run",
        "don't run",
        "no lo ejecutes",
        "no ejecutar",
        "no, no",
        "cancel",
        "cancelar",
    ];
    if NEGATIVE.iter().any(|n| low.contains(n)) {
        return false;
    }
    // La opcion elegida es lo que va despues del ultimo ": ".
    let option = low.rsplit(": ").next().unwrap_or(&low).trim();
    let candidates = [option, low.as_str()];
    const POSITIVE: &[&str] = &[
        "yes, run it",
        "yes",
        "sí, ejecútalo",
        "si, ejecutalo",
        "sí",
        "si",
        "dale",
        "adelante",
        "ok",
        "run it",
        "ejecuta",
    ];
    candidates.iter().any(|cand| {
        let cand = cand.trim().trim_matches(|c: char| !c.is_alphanumeric() && c != ',' && c != ' ');
        POSITIVE.iter().any(|p| cand == *p || cand.starts_with(p))
    })
}

#[cfg(test)]
mod approval_tests {
    use super::answer_is_approval;

    #[test]
    fn accepts_the_real_daemon_format() {
        // Asi llega de verdad: "- <pregunta>: <opcion elegida>".
        assert!(answer_is_approval(
            "- Run this command? `mpv --fs a.mkv`: Yes, run it"
        ));
        assert!(answer_is_approval(
            "- ¿Ejecutar este comando? `mpv --fs a.mkv`: Yes, run it"
        ));
        // Texto libre del usuario.
        assert!(answer_is_approval("User custom reply: si"));
        assert!(answer_is_approval("User custom reply: dale"));
        assert!(answer_is_approval("si"));
        assert!(answer_is_approval("sí"));
    }

    #[test]
    fn rejects_a_decline() {
        assert!(!answer_is_approval(
            "- Run this command? `mpv --fs a.mkv`: No, do not run it"
        ));
        assert!(!answer_is_approval("User custom reply: no"));
        assert!(!answer_is_approval(""));
        // Un "no" gana aunque el texto mencione "yes" en la pregunta.
        assert!(!answer_is_approval(
            "- Run this command? `mpv`: No, do not run it"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_image_tool_output_attaches_valid_image() {
        let dir = std::env::temp_dir().join(format!("kaede-tool-img-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let img_path = dir.join("sample.png");
        // Valid 1x1 transparent PNG.
        let png: [u8; 67] = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1F, 0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9C, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        std::fs::write(&img_path, png).unwrap();
        let out = load_image_tool_output(&img_path).unwrap();
        assert!(out.ok);
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].mime, "image/png");
        assert!(out.text.contains("1x1"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reject_unknown_args_flags_typos_and_lists_allowed() {
        let bad = json!({
            "pattern": "9222",
            "pathi": "/tmp/file.md",
            "case_insensitive_placeholder": true
        });
        let err = reject_unknown_args(
            "grep_search",
            &bad,
            &["pattern", "path", "case_insensitive"],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("case_insensitive_placeholder"), "{err}");
        assert!(err.contains("pathi"), "{err}");
        assert!(err.contains("Allowed parameters: pattern, path, case_insensitive"), "{err}");

        let ok = json!({ "pattern": "9222", "path": "/tmp/file.md" });
        assert!(reject_unknown_args("grep_search", &ok, &["pattern", "path"]).is_ok());
        assert!(reject_unknown_args("grep_search", &json!(["not-an-object"]), &["pattern"]).is_err());
    }

    /// Every tool the registry announces must have an `allowed_args_for_tool`
    /// entry, otherwise a typo in its arguments is silently ignored instead of
    /// being rejected with the usage message.
    #[tokio::test]
    async fn every_announced_tool_has_argument_validation() {
        let cfg = kaede_core::config::AgentConfig::default();
        let memory = std::sync::Arc::new(
            kaede_memory::KaedeMemory::open(cfg.memory.clone(), String::new(), String::new())
                .expect("in-memory KaedeMemory"),
        );
        let mcp = std::sync::Arc::new(crate::mcp::McpManager::empty());
        let registry = ToolRegistry::new(
            cfg,
            memory,
            mcp,
            std::path::PathBuf::from("/tmp"),
            None,
            std::path::PathBuf::from("/tmp/kaede-test-config.toml"),
        );
        let defs = registry
            .tool_definitions_with_policy(ToolPolicy {
                depth: 0,
                read_only: false,
                allow_mcp: false,
                allow_subagents: true,
            })
            .await;
        assert!(!defs.is_empty(), "registry announced no tools");
        for def in &defs {
            let name = def.function.name.as_str();
            let allowed = allowed_args_for_tool(name)
                .unwrap_or_else(|| panic!("tool '{name}' has no allowed_args_for_tool entry"));
            if let Some(props) = def.function.parameters.get("properties").and_then(Value::as_object) {
                for key in props.keys() {
                    assert!(
                        allowed.contains(&key.as_str()),
                        "schema key '{key}' of tool '{name}' missing from allowed_args_for_tool"
                    );
                }
            }
        }
    }

    #[test]
    fn reject_unknown_args_suggests_the_intended_parameter() {
        let bad = json!({ "path": "/tmp/x", "replacement_string": "y" });
        let err = reject_unknown_args(
            "edit_file",
            &bad,
            &["path", "target", "replacement", "replace_all", "edits"],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("did you mean 'replacement'"), "{err}");
        assert!(err.contains("Call edit_file again"), "{err}");
    }

    #[test]
    fn allowed_args_cover_all_external_tool_schemas() {
        let mut defs: Vec<(&str, Value)> = Vec::new();
        let (n, _, s) = crate::fs_tools::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::proc_tools::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::json_query::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::workflow_tool::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::rule_tool::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::credential_tool::tool_definition();
        defs.push((n, s));
        let (n, _, s) = crate::power_tool::tool_definition();
        defs.push((n, s));
        for (n, _, s) in crate::codebase_tools::tool_definitions() {
            defs.push((n, s));
        }
        for (n, _, s) in crate::system_tools::tool_definitions() {
            defs.push((n, s));
        }
        for (n, _, s) in crate::ui_tools::tool_definitions() {
            defs.push((n, s));
        }
        for (n, _, s) in crate::web_browser::tool_definitions() {
            defs.push((n, s));
        }
        for (name, schema) in defs {
            let allowed = allowed_args_for_tool(name)
                .unwrap_or_else(|| panic!("missing allowed_args_for_tool entry for '{name}'"));
            if let Some(props) = schema.get("properties").and_then(Value::as_object) {
                for key in props.keys() {
                    assert!(
                        allowed.contains(&key.as_str()),
                        "schema key '{key}' of tool '{name}' missing from allowed_args_for_tool"
                    );
                }
            }
        }
    }

    #[test]
    fn cap_output_minifies_valid_json_before_truncating() {
        let mut cfg = kaede_core::config::AgentConfig::default();
        cfg.prompt.max_tool_output_bytes = 512;
        let memory = std::sync::Arc::new(
            kaede_memory::KaedeMemory::open(cfg.memory.clone(), String::new(), String::new())
                .expect("in-memory KaedeMemory"),
        );
        let mcp = std::sync::Arc::new(crate::mcp::McpManager::empty());
        let registry = ToolRegistry::new(
            cfg,
            memory,
            mcp,
            std::path::PathBuf::from("/tmp"),
            None,
            std::path::PathBuf::from("/tmp/kaede-test-config.toml"),
        );
        let pretty = serde_json::to_string_pretty(&json!({
            "items": (0..40).map(|i| json!({ "id": i })).collect::<Vec<_>>()
        }))
        .unwrap();
        let compact = kaede_llm::minify_json(&pretty).unwrap();
        assert!(pretty.len() > 512);
        assert!(compact.len() <= 512);
        assert_eq!(registry.cap_output(&pretty), compact);

        let huge = serde_json::to_string_pretty(&json!({
            "items": (0..200).map(|i| json!({ "id": i, "label": "entry" })).collect::<Vec<_>>()
        }))
        .unwrap();
        let huge_compact = kaede_llm::minify_json(&huge).unwrap();
        assert!(huge_compact.len() > 512);
        let capped = registry.cap_output(&huge);
        assert!(capped.contains(&format!("of {} total", huge_compact.len())), "{capped}");
        assert!(capped.contains("{\"id\":0,\"label\":\"entry\"}"), "{capped}");
    }
}
