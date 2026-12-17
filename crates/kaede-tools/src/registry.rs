use crate::mcp::McpManager;
use crate::native::{
    EditOp, JobManager, edit_file_exact, edit_file_multi, find_files_in_dir,
    generate_unified_diff, grep_in_dir, read_file_lines, resolve_path,
    run_bash_foreground_interruptible, web_fetch_url, write_file_content,
};
use anyhow::{Context, bail};
use async_trait::async_trait;
use kaede_core::config::AgentConfig;
use kaede_core::protocol::{ImageAttachment, MediaDelivery, QuestionSpec, StepItem, StepStatus};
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
    fn ok(text: String) -> Self {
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
        steps: Vec<StepItem>,
    ) -> anyhow::Result<String>;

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

    /// search_graph acotado al fichero del grep original.
    async fn run_intercepted_search(
        &self,
        query: &str,
        file: &str,
        cwd: &std::path::Path,
    ) -> anyhow::Result<String> {
        let cb = self.codebase.as_ref().context("grafo no disponible")?;
        // `project` explicito: la raiz del repo del comando, no el cwd de la
        // sesion. Sin esto, con varios proyectos indexados la resolucion
        // fallaba con "No pude determinar el proyecto".
        let args = serde_json::json!({
            "query": query,
            "limit": 40,
            "project": cwd.display().to_string()
        });
        let raw = cb.call("search_graph", &args, cwd).await?;
        // Filtrar al fichero que pidio el grep, para no devolver ruido de otros.
        let filtered: Vec<&str> = raw
            .lines()
            .filter(|l| l.contains(file) || l.trim_start().starts_with("crates/") || l.trim_start().starts_with("src/"))
            .collect();
        if filtered.is_empty() {
            return Ok(raw);
        }
        Ok(filtered.join("\n"))
    }

    /// get_code_snippet del simbolo que cubre el rango del sed.
    async fn run_intercepted_snippet(
        &self,
        file: &str,
        start: usize,
        end: usize,
        cwd: &std::path::Path,
    ) -> anyhow::Result<String> {
        let cb = self.codebase.as_ref().context("grafo no disponible")?;
        // Buscar el simbolo del fichero que contiene la linea `start`.
        //
        // `file_outline` es una tool de SISTEMA (system_tools), no del grafo:
        // pedirsela a `cb.call` devolvia "tool de grafo desconocida" y el
        // comando caia al bash original, ensuciando el log en cada lectura.
        let args = serde_json::json!({ "path": file });
        let outline = crate::system_tools::call("file_outline", &args, cwd).await?;
        for line in outline.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3
                && let Ok(ln) = parts[0].parse::<usize>()
                && ln <= start
            {
                let name = parts[2];
                let snip_args = serde_json::json!({
                    "qualified_name": name,
                    "project": cwd.display().to_string()
                });
                if let Ok(body) = cb.call("get_code_snippet", &snip_args, cwd).await {
                    return Ok(format!(
                        "[interceptado: sed -n '{start},{end}p' {file} -> get_code_snippet({name})]\n{body}"
                    ));
                }
            }
        }
        anyhow::bail!("no se encontro simbolo que cubra la linea {start}")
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
                "Read bounded line ranges from a text file, or load a local image file cleanly for visual inspection.",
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
                "Fetch a URL using Obscura or HTTP fallback and return cleaned text.",
                json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" }
                    },
                    "required": ["url"]
                }),
            ),
        ];

        if !policy.read_only {
            defs.extend([
                tool_def(
                    "bash",
                    "Execute a shell command in foreground or manage background jobs (run/spawn/status/send_input/list/kill).",
                    json!({
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" },
                            "action": { "type": "string", "enum": ["run", "spawn", "status", "send_input", "list", "kill"] },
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
                defs.push(tool_def(
                    "update_steps",
                    "Show or update the live graphical task checklist shown to the user.",
                    json!({
                        "type": "object",
                        "properties": {
                            "steps": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "title": { "type": "string" },
                                        "status": {
                                            "type": "string",
                                            "enum": ["pending", "in_progress", "done", "skipped", "failed"]
                                        }
                                    },
                                    "required": ["title", "status"]
                                }
                            }
                        },
                        "required": ["steps"]
                    }),
                ));
                defs.push(tool_def(
                    "rename_session",
                    "Set or change the human-readable title/name of the current session.",
                    json!({
                        "type": "object",
                        "properties": {
                            "title": { "type": "string", "description": "Short clear session name (e.g. 'AniMaple RAM profiling')" }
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
                if infer_image_mime(&path).is_some() && path.is_file() {
                    return load_image_tool_output(&path);
                }
                let start = args.get("start_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                let end = args.get("end_line").and_then(|v| v.as_u64()).map(|v| v as usize);
                Ok(ToolOutput::ok(read_file_lines(&path, start, end)?))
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
                let res = if let Some(arr) = args.get("edits").and_then(|v| v.as_array()) {
                    let mut ops = Vec::with_capacity(arr.len());
                    for item in arr {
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
                    edit_file_multi(&path, &ops)?
                } else {
                    let target = req_str(&args, "target")?;
                    let replacement = req_str(&args, "replacement")?;
                    let replace_all = args
                        .get("replace_all")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    edit_file_exact(&path, target, replacement, replace_all)?
                };
                Ok(ToolOutput::ok_with_diff(res.summary, Some(res.diff)))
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
                if ctx.read_only {
                    bail!("bash disabled in read-only subagent");
                }
                // Intercepcion conservadora: si el comando es un patron
                // inequivoco con equivalente nativo Y el fichero pertenece a un
                // proyecto indexado, se ejecuta la tool nativa. En modo
                // observacion solo se registra, sin sustituir.
                if let Some(cmd) = args.get("command").and_then(|v| v.as_str())
                    && let Some(interception) = self.detect_interception(cmd, &ctx.cwd)
                {
                    if self.cfg.tools.intercept_bash {
                        tracing::info!(
                            command = %cmd,
                            tool = interception.tool_name(),
                            "bash interceptado -> tool nativa"
                        );
                        // El repo sale del prefijo `cd X &&` del propio comando,
                        // no del cwd de la sesion: el agente suele trabajar desde
                        // $HOME y apuntar al repo en el comando.
                        let repo = std::path::PathBuf::from(interception.repo());
                        let text = match interception {
                            crate::bash_intercept::Interception::SearchGraph { query, file, .. } => {
                                self.run_intercepted_search(&query, &file, &repo).await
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
                                // Si la tool nativa falla, se cae al bash original.
                                tracing::warn!(
                                    command = %cmd,
                                    cwd = %ctx.cwd.display(),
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
                            &ctx.cwd,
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
                            .spawn_for_session(cmd, &ctx.cwd, Some(&ctx.session_id))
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
                    other => bail!("unknown bash action '{other}'"),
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
                let hits = self.mcp.search_deferred(query, limit.clamp(1, 20)).await;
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
                let arr = args
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .context("missing required 'steps' array")?;
                if arr.len() > 12 {
                    bail!("maximum 12 steps allowed, got {}", arr.len());
                }
                let mut steps = Vec::with_capacity(arr.len());
                for item in arr {
                    let title = req_str(item, "title")?.to_string();
                    let status = match item
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("pending")
                    {
                        "pending" => StepStatus::Pending,
                        "in_progress" => StepStatus::InProgress,
                        "done" => StepStatus::Done,
                        "skipped" => StepStatus::Skipped,
                        "failed" => StepStatus::Failed,
                        other => bail!("invalid step status '{other}'"),
                    };
                    steps.push(StepItem { title, status });
                }
                Ok(ToolOutput::ok(cb.update_steps(&ctx.session_id, steps).await?))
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
                // json_query: consulta JSON sin Python.
                if other == "json_query" {
                    let text = crate::json_query::call(&args, &ctx.cwd)?;
                    return Ok(ToolOutput::ok(text));
                }
                // Tools de sistema nativas.
                if crate::system_tools::is_system_tool(other) {
                    let text = crate::system_tools::call(other, &args, &ctx.cwd).await?;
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
}
