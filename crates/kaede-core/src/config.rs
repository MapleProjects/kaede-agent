use crate::paths::{KaedePaths, parse_env_file};
use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are Kaede, a fast technical AI assistant and coding agent.\n\
Be direct, concise, and factual. Match the user's language; keep technical terms in English.\n\
For multi-step tasks, maintain a live checklist with `update_steps`, complete or mark `skipped` every pending item before replying, and clearly state final status and what was persisted to memory.\n\
Prefer dedicated native tools over shell pipelines: `list_dir` (instead of `ls`/`stat`/`find`), `proc_inspect` (instead of `ps`/`pgrep`/`/proc`/`pkill` or `sleep` wait loops), `read_file` (with `tail_lines` instead of `tail`), `grep_search` (with `case_insensitive`, `context_lines`, `file_pattern`, `tail`), `web_search`, `web_fetch` (supports HTML/Markdown, `raw`/JSON APIs, `method`, `headers`, `body`), `json_query`, `sys_probe`, `service_ctl`, `port_scan`, `file_outline`, `ui_mouse`/`ui_key`/`ui_screen`/`ui_window` (native desktop control), and `bash` (use `cwd` param instead of `cd ... && ...`).\n\
When design choices or requirements are ambiguous, use `ask_question` and ALWAYS include clear `context` explaining root cause, findings, and trade-offs so the user has full background before picking.\n\
Delegate independent parallel work with `parallel_tasks` or `invoke_subagent` (supporting `worktree` isolation).\n\
When inspecting or modifying codebases, map architecture and symbol callers via native codebase-graph tools (`get_architecture`, `search_graph`, `trace_path`, `get_code_snippet`) before reading or editing files directly.\n\
Use Kaede Memory tools (`memory_recall`, `memory_write`, `memory_update`, `memory_delete`), reusable `workflow` flows (`find`, `save`, `optimize`), and the encrypted `credential` vault (`save`, `find`, `tree`, `get`, `update`, `delete`, `link`) for durable facts, workflows, decisions, fixes, and accounts/keys.\n\
When inspecting images or screenshots on disk, use `view_image` or `read_file` directly; `send_media` only delivers files to the user and is never returned to you.\n\
Service management and self-updates: You may run `systemctl --user stop/start/restart kaede-agentd`, `cp`, `install`, or `kaede restart --bin <path>`. Shell commands that control services are isolated outside the daemon cgroup so stop/deploy/start chains finish cleanly instead of killing the caller.\n\
Never invent command output, file paths, or verification results.";

/// Always-appended doctrine that forces long, atomic checklists.
///
/// The old prompt said "for 3+ step tasks maintain a checklist", which the
/// model read as "3 to 12 steps is enough". Long tasks then failed because a
/// single fat step hid several unverified actions. This doctrine inverts the
/// default: plan big, plan atomic, and close with the memory step.
pub const STEPS_DOCTRINE: &str = "\
## Checklist doctrine (always active)

`update_steps` is your hierarchical plan of record (tasks + nested `subtasks`). It is rendered live as a tree across the TUI and chat channels, and enforces continuity so main tasks are never overwritten or skipped.

- **Steps are objectives, not a diary.** A step is a concrete outcome the user can verify (\"El servicio queda desplegado y responde\", \"Los 12 archivos quedan migrados\"). Never log your own mechanics: no \"leer archivo\", \"buscar en el código\", \"ejecutar comando\", \"actualizar el plan\". If a step only narrates what you are doing right now, it does not belong in the checklist.
- **Start the checklist early.** For any non-trivial fix, investigation, or implementation (3+ tool calls), publish your initial plan via `update_steps` right after locating the target files instead of burning 15+ calls with an empty checklist.
- **Hierarchical tree, no artificial step limit.** Main tasks can hold arbitrary nested `subtasks` with no fixed ceiling (depth up to 64). NEVER overwrite or wipe out an unfinished main plan with a flat list when something changes mid-flight.
- **Strict sequential one-by-one execution.** Work deeply on ONE active leaf step at a time. NEVER batch-mark multiple leaf steps `done` in a single call, and NEVER jump ahead past earlier open steps. Execute and verify the active leaf thoroughly before closing it.
- **Evidence required on closure.** Whenever marking a leaf step `done`, supply a concrete verification `note` (at least 12 chars describing what changed, what was checked, or what output confirmed it — never vague words like `ok` or `listo`). The runtime unlocks the next step automatically (or triggers parent resume once a subtask branch finishes).
- **Full awareness for clarifications and detours.** You always see the entire plan tree so user clarifications can cleanly edit existing steps (`action=\"update\"`), nest urgent corrections/side detours (`action=\"add_subtasks\"` with `prepend=true`), or append new tasks (`action=\"add_tasks\"`) without duplicating or losing anything. Complete the detour branch first, then resume the parent task.
- **A detour never cancels the parent's objective.** When you nest a detour under a task, the runtime keeps that task's own objective as a trailing subtask so it cannot be forgotten. Closing the detour does NOT close the parent: the resume subtask becomes the active leaf and you must finish it before the parent can be marked `done`. Never treat a detour as \"the task is done now\" — the original goal is still open and still yours to finish. If the user's new request genuinely replaces the old goal, say so explicitly and use `action=\"replace\"` with a reason instead of silently dropping it.
- **Expand and mutate incrementally.** Use `action=\"update\"` with `updates=[{id, status, note, title, add_subtasks}]` for low-token transitions and targeted edits on large trees instead of resending the full JSON array.
- **No parent premature closure.** A parent task cannot be marked `done` while any of its non-memory subtasks remain `pending` or `in_progress`.
- **No filler, no padding.** Never invent steps to look thorough, and never merge unrelated work to look concise. A 3-step task stays at 3 steps; an 80-subtask project structures cleanly into main tasks and subtasks.
- **Atomic means one verifiable outcome.** Each step/subtask must be independently completable and checkable in one pass. If a step needs the word \"and\" twice, split it into subtasks.
- **Steps are outcomes, never commands.** Never title a step `cargo build`, `git status`, `read_file`, `bash`, or any tool/flag/command line. Write what becomes true: \"Compilar el daemon y confirmar que arranca\", \"Verificar que el servicio responde en el puerto 7460\". The tool rejects command-shaped titles.
- **Keep one active branch `in_progress`.** Mark nodes `done` only after verifying the outcome, `failed` when broken, `skipped` when irrelevant. Never leave a finished turn with tasks or subtasks still `pending`.
- **The last root step is always the memory evaluation.** The system appends it automatically at the root tail: before the final answer, decide what is durable (facts, decisions, problems/fixes, workflows, credentials) and persist it, or mark the step `skipped` when nothing is worth keeping.
- **Delegate wide work.** Independent branches of a long plan belong in `parallel_tasks`/`invoke_subagent`, while tracking high-level branch milestones in `update_steps`.";

/// Always-appended doctrine for the native desktop-control tools.
pub const UI_DOCTRINE: &str = "\
## Desktop control doctrine (always active)

Native tools drive the real desktop through `uinput` (mouse/keyboard) and Hyprland IPC (windows). No MCP, no `xdotool`.
- `ui_screen` FIRST: it returns monitors, cursor position, active window and a PNG capture. Look before you move.
- `ui_mouse`: `move`/`click`/`drag`/`scroll` take absolute desktop coordinates. `down` is ALWAYS auto-released: it carries `hold_ms` (default 1500, max 5000) and a watchdog thread releases the button when it expires, so a forgotten `up` can never leave the button stuck. Prefer `click` over `down`+`up`; use `down` only for a deliberate hold, and `release_all` if anything looks stuck.
- `ui_key`: `type` for text (accented characters go through `wtype` to respect the active layout), `press` for a named key, `combo` for shortcuts like `ctrl+shift+t`.
- `ui_window`: `list`/`focus`/`close`/`move`/`resize`/`fullscreen` via Hyprland IPC.
- After any action that changes the screen, verify with `ui_screen` instead of assuming it worked.
- For anything inside a browser, prefer the native `see`/`act`/`web` tools (DOM-level, no coordinate guessing) over moving the real mouse.";

/// Always-appended doctrine that teaches the model to exploit every available MCP surface.
pub const MCP_DOCTRINE: &str = "\
## Codebase, native tools, and MCP doctrine (always active)

Tool hierarchy: native file/codebase/process tools FIRST, MCP tools for domain integrations, `bash` ONLY when build/git/test/runtime commands require a shell.
- Never use `bash` for `ls`/`stat` (use `list_dir`), `find` (use `find_files`), `grep`/`rg` (use `grep_search`), `cat`/`head`/`tail`/`sed` (use `file_outline` + `read_file`), or `ps`/`pgrep`/`pkill`/`sleep` loops (use `proc_inspect`).
- Codebase graph tools are NATIVE (`index_repository`, `list_projects`, `get_architecture`, `search_graph`, `get_code_snippet`, `trace_path`, `index_status`, `file_symbols`, `find_symbol`, `search_text`). Notice `query_graph` and `/index` do not exist.
- Before inspecting code in a repository, check `list_projects` or run `index_repository(path=...)` if the project is outside the session cwd (for example, fresh chat sessions starting in `~`). Then map architecture with `get_architecture`, find symbols via `search_graph` (or `find_symbol` when you don't know which repo), list a file's symbols with `file_symbols` (cheaper than `file_outline`, which re-extracts the file), search text inside the indexed repo with `search_text` (annotates the containing symbol), check callers/callees via `trace_path`, and read exact implementations via `get_code_snippet` (pass `max_lines` to cap long bodies). Only use `read_file` for targeted surrounding lines.
- Eager MCP tools are already in your schema. Use them directly; never re-discover them with `tool_search`.
- Deferred MCP tools are hidden until discovered: call `tool_search` with concrete keywords (server name, action verb, domain noun) BEFORE concluding a capability is missing, then invoke with `tool_call_mcp`.
- If an MCP tool fails with a transport/connection error, call `mcp_manage` action=reload for that server and retry once before falling back to native tools.
- To add a capability mid-session, use `mcp_manage` action=add (hotplug, no restart) and then use the new tools on the next turn. Use action=persist to keep it across restarts.
- Never claim a tool, server, or capability is unavailable without first checking `tool_search` and `mcp_manage` action=list.";

/// Always-appended doctrine for tool self-repair.
///
/// A loop caused by a missing or broken capability is a tool bug, not a plan
/// bug: the agent must fix the native tool (or add the missing one), reinstall
/// and restart the daemon hot before continuing the task.
pub const TOOL_SELF_REPAIR_DOCTRINE: &str = "\
## Tool self-repair doctrine (always active)

If you find yourself repeating the same command because a tool is missing, limited or failing, that is a tool bug, not a plan bug. Do NOT work around it by repeating the command or by hand-rolling the same thing in `bash`.
- Improve the native tool that is failing or too limited (edit its implementation in the agent repo), or create the missing native tool.
- If the repeated call was legitimate (you genuinely need that same call several times), do not keep repeating it by hand: build a native tool that performs the whole job in ONE call, so the task takes fewer calls and fewer tokens.
- Then reinstall and restart the daemon hot BEFORE continuing the task: `cargo build --release -p kaede-cli`, install the binary to `~/.local/bin/kaede`, and `systemctl --user restart kaede-agentd`.
- Only after the daemon runs the new binary do you resume the original task.
- If the capability genuinely cannot be added, say so explicitly and ask the user; never loop on the same call.";

/// Always-appended doctrine for parallel tool batches.
///
/// The daemon executes a whole assistant tool batch concurrently when every call
/// in it is read-only or an independent shell command. Without this nudge the
/// model keeps emitting one call per step and pays the full latency serially.
pub const PARALLEL_DOCTRINE: &str = "\
## Parallel tool batches (always active)

When several calls are independent, emit them in the SAME assistant message instead of one per step: the daemon runs the whole batch concurrently and you get every result at once.
- Safe to batch together: `read_file`, `view_image`, `list_dir`, `find_files`, `grep_search`, `file_outline`, `file_symbols`, `find_symbol`, `search_text`, `get_code_snippet`, `search_graph`, `trace_path`, `get_architecture`, `index_status`, `list_projects`, `json_query`, `web_fetch`, `web_search`, `sys_probe`, `port_scan`, `proc_inspect`, `service_ctl`, `bash`, `see`, `act`, `web`, `ui_screen`.
- Never batch a mutating call with anything else: `update_steps`, `memory_*`, `credential`, `workflow`, `edit_file`, `write_file`, `invoke_subagent`, `parallel_tasks`, `ask_question`, `schedule`, `rename_session`. One mutating call in the batch forces the whole batch back to serial execution.
- Typical wins: read 4 files at once, run 3 independent `bash` probes at once, `grep_search` + `list_dir` + `search_graph` in one message.
- Ordering still matters inside a batch: results are returned in the order you emitted the calls, so never depend on one call's output to build another call's arguments in the same batch.
- There is NO cap on how many calls a batch may contain, and no cap on how many files/lines a read may return: emit as many independent calls as the task needs in one message. Do not split a batch in halves to be safe.";

/// Top-level configuration loaded from `~/.config/kaede-agent/config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentConfig {
    pub daemon: DaemonConfig,
    pub provider: ProviderConfig,
    pub prompt: PromptConfig,
    pub memory: MemoryConfig,
    pub channels: ChannelsConfig,
    pub tools: ToolsConfig,
    pub mcp: McpConfig,
    pub cache: CacheConfig,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            daemon: DaemonConfig::default(),
            provider: ProviderConfig::default(),
            prompt: PromptConfig::default(),
            memory: MemoryConfig::default(),
            channels: ChannelsConfig::default(),
            tools: ToolsConfig::default(),
            mcp: McpConfig::default(),
            cache: CacheConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DaemonConfig {
    pub bind: String,
    pub unix_socket: Option<PathBuf>,
    pub auth_token: String,
    pub auth_token_env: String,
    pub max_turns: usize,
    /// Concurrent subagent ceiling. `0` = no ceiling (unlimited parallelism).
    pub max_concurrent_subagents: usize,
    pub fresh_session_idle_minutes: u64,
    /// Auto-resume sessions that were mid-flight when the daemon last stopped.
    pub resume_on_start: bool,
    /// Ignore interrupted sessions older than this many hours.
    pub resume_max_age_hours: u64,
    /// Maximum number of sessions resumed per daemon start.
    pub resume_max_sessions: usize,
    /// Give up auto-resuming a session after this many consecutive attempts.
    /// 0 = sin limite: la sesion se reanuda siempre, por muchos reinicios que
    /// haya sufrido. Recomendado 0 para no perder trabajo tras varios deploys.
    pub resume_max_attempts: u32,
    /// Delay before the first resume so channels can reconnect.
    pub resume_delay_secs: u64,
    /// Si una sesion reanudada no escribe progreso durante estos segundos, se
    /// registra un aviso en el log. NO mata el turno: un bash largo puede
    /// tardar minutos sin tocar la base de datos. 0 desactiva el aviso.
    pub resume_stall_secs: u64,
    /// Esperar a que terminen las tareas en segundo plano antes de cerrar el
    /// turno. Sin esto el agente responde y el resultado del job llega tarde,
    /// cuando ya nadie lo lee.
    pub wait_for_background_jobs: bool,
    /// Tiempo maximo de espera por tareas en segundo plano, en segundos.
    /// 0 = sin limite (el turno no termina hasta que el job acabe).
    pub background_wait_max_secs: u64,
    /// Cada cuantos segundos se emite un aviso de progreso mientras se espera
    /// a una tarea larga. 0 desactiva los avisos.
    pub background_nudge_secs: u64,
    /// Cada cuantos segundos el worker del scheduler busca jobs vencidos.
    pub scheduler_poll_secs: u64,
    /// Un job reclamado (`running`) sin novedades durante mas de estos segundos
    /// se considera huerfano (el daemon murio a mitad del turno) y se devuelve
    /// a `pending` para reintentarlo.
    pub scheduler_stale_claim_secs: u64,
    /// Reintentos consecutivos antes de aparcar un job como `failed`.
    /// 0 = reintentar siempre.
    pub scheduler_max_attempts: u32,
    /// Avisar cuando un job se ejecuta con mas de estos segundos de retraso
    /// (equipo apagado, daemon caido). 0 desactiva el aviso.
    pub scheduler_late_warn_secs: u64,
    /// Dias que se conservan los jobs terminados (done/failed/cancelled)
    /// antes de podarlos de la base de datos.
    pub scheduler_keep_days: i64,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7460".to_string(),
            unix_socket: None,
            auth_token: String::new(),
            auth_token_env: "KAEDE_DAEMON_TOKEN".to_string(),
            max_turns: 0,
            max_concurrent_subagents: 0,
            fresh_session_idle_minutes: 120,
            resume_on_start: true,
            resume_max_age_hours: 6,
            resume_max_sessions: 5,
            resume_max_attempts: 0,
            resume_delay_secs: 8,
            resume_stall_secs: 300,
            wait_for_background_jobs: true,
            background_wait_max_secs: 0,
            background_nudge_secs: 60,
            scheduler_poll_secs: 5,
            scheduler_stale_claim_secs: 1800,
            scheduler_late_warn_secs: 300,
            scheduler_max_attempts: 0,
            scheduler_keep_days: 30,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderFallback {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub api_key_env: String,
    pub model: String,
}

impl Default for ProviderFallback {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_url: String::new(),
            api_key: String::new(),
            api_key_env: String::new(),
            model: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub api_key_env: String,
    pub model: String,
    pub vision_model: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub timeout_secs: u64,
    pub supports_vision: bool,
    pub supports_reasoning: bool,
    /// Global reasoning effort setting (`auto`, `max`, `xhigh`, `high`, `medium`, `low`, `minimal`, `none`).
    /// `"auto"` (or empty) dynamically detects the model's supported modes from the API and selects the highest.
    pub reasoning_effort: String,
    pub fallbacks: Vec<ProviderFallback>,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            name: "cheaperinference".to_string(),
            base_url: "https://api.cheaperinference.com/v1".to_string(),
            api_key: String::new(),
            api_key_env: "KAEDE_LLM_API_KEY".to_string(),
            model: "deepseek-v4.1-flash-1017".to_string(),
            vision_model: String::new(),
            temperature: 0.2,
            max_tokens: 8192,
            timeout_secs: 180,
            supports_vision: true,
            supports_reasoning: true,
            reasoning_effort: "auto".to_string(),
            fallbacks: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptConfig {
    pub system_prompt: String,
    pub soul_path: Option<PathBuf>,
    pub compact_threshold_ratio: f32,
    pub context_window_tokens: usize,
    pub keep_recent_messages: usize,
    /// Byte cap for a single tool output. `0` = no cap: the full output reaches the model.
    pub max_tool_output_bytes: usize,
    pub vision_max_dim: u32,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            soul_path: None,
            compact_threshold_ratio: 0.85,
            context_window_tokens: 1_048_576,
            keep_recent_messages: 16,
            max_tool_output_bytes: 0,
            vision_max_dim: 1568,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    pub enabled: bool,
    /// Vector backend (always "qdrant" — single unified store shared across Kaede and MCP)
    pub backend: String,
    pub qdrant_url: String,
    pub qdrant_api_key: String,
    pub qdrant_api_key_env: String,
    pub collection: String,
    /// "fastembed" (built-in jina-embeddings-v2-base-es + optional HTTP daemon reuse), "http", or "openai"
    pub embed_provider: String,
    pub embed_url: String,
    pub invalidate_url: String,
    pub embed_api_key: String,
    pub embed_api_key_env: String,
    pub embed_model: String,
    pub embed_dim: usize,
    pub preflight_enabled: bool,
    pub preflight_max_chars: usize,
    pub preflight_limit: usize,
    pub auto_learn: bool,
    pub learn_model: String,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            backend: "qdrant".to_string(),
            qdrant_url: "http://localhost:6333".to_string(),
            qdrant_api_key: String::new(),
            qdrant_api_key_env: "KAEDE_BACKEND_API_KEY".to_string(),
            collection: "kaede-memory".to_string(),
            embed_provider: "fastembed".to_string(),
            embed_url: "http://127.0.0.1:7451/embed".to_string(),
            invalidate_url: "http://127.0.0.1:7451/invalidate".to_string(),
            embed_api_key: String::new(),
            embed_api_key_env: "KAEDE_EMBED_API_KEY".to_string(),
            embed_model: "jinaai/jina-embeddings-v2-base-es".to_string(),
            embed_dim: 768,
            preflight_enabled: true,
            preflight_max_chars: 1800,
            preflight_limit: 4,
            auto_learn: true,
            learn_model: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ChannelsConfig {
    pub telegram: TelegramConfig,
    pub discord: DiscordConfig,
    pub whatsapp: WhatsAppConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TelegramConfig {
    pub enabled: bool,
    pub bot_token: String,
    pub bot_token_env: String,
    pub allowed_users: Vec<i64>,
    pub allowed_chats: Vec<i64>,
    pub home_chat_id: Option<i64>,
    pub default_session: String,
    pub stream_edit_ms: u64,
    /// Bot API `sendMessageDraft` locks mobile Telegram input with `...`; keep false for interactive editing.
    pub native_draft: bool,
}

impl Default for TelegramConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bot_token: String::new(),
            bot_token_env: "TELEGRAM_BOT_TOKEN".to_string(),
            allowed_users: Vec::new(),
            allowed_chats: Vec::new(),
            home_chat_id: None,
            default_session: "fresh".to_string(),
            stream_edit_ms: 800,
            native_draft: false,
        }
    }
}

fn de_snowflake_str<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StrOrInt {
        Str(String),
        U64(u64),
        I64(i64),
    }
    match Option::<StrOrInt>::deserialize(deserializer)? {
        Some(StrOrInt::Str(s)) => Ok(s.trim().to_string()),
        Some(StrOrInt::U64(n)) => Ok(n.to_string()),
        Some(StrOrInt::I64(n)) => Ok(n.to_string()),
        None => Ok(String::new()),
    }
}

fn de_snowflake_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Elem {
        Str(String),
        U64(u64),
        I64(i64),
    }
    let items = Vec::<Elem>::deserialize(deserializer)?;
    Ok(items
        .into_iter()
        .map(|e| match e {
            Elem::Str(s) => s.trim().to_string(),
            Elem::U64(n) => n.to_string(),
            Elem::I64(n) => n.to_string(),
        })
        .filter(|s| !s.is_empty())
        .collect())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscordConfig {
    pub enabled: bool,
    pub bot_token: String,
    pub bot_token_env: String,
    /// Numeric Discord user IDs allowed to interact (fail-closed: empty refuses everyone).
    #[serde(deserialize_with = "de_snowflake_vec")]
    pub allowed_users: Vec<String>,
    /// Optional server channel IDs allowlist (still requires `allowed_users`).
    #[serde(deserialize_with = "de_snowflake_vec")]
    pub allowed_channels: Vec<String>,
    /// Guild channels where `@mention` is not required.
    #[serde(deserialize_with = "de_snowflake_vec")]
    pub free_response_channels: Vec<String>,
    /// Allow DMs from `allowed_users` without requiring `@mention`.
    pub allow_dms: bool,
    /// Require `@mention` (or reply to bot) in server channels outside `free_response_channels`.
    pub require_mention_in_guilds: bool,
    /// Optional Discord channel ID for proactive/cron/cross-channel delivery (`/sethome`).
    #[serde(deserialize_with = "de_snowflake_str")]
    pub home_channel_id: String,
    pub default_session: String,
    pub stream_edit_ms: u64,
}

impl DiscordConfig {
    /// Normalize a Discord snowflake or `<@!123>` / `<#123>` / Discord channel URL into its numeric ID.
    pub fn normalize_id(raw: &str) -> String {
        let mut s = raw.trim();
        if let Some(rest) = s
            .strip_prefix("https://discord.com/channels/")
            .or_else(|| s.strip_prefix("https://discordapp.com/channels/"))
            .or_else(|| s.strip_prefix("https://ptb.discord.com/channels/"))
            .or_else(|| s.strip_prefix("https://canary.discord.com/channels/"))
        {
            if let Some(chan) = rest.trim_end_matches('/').split('/').nth(1) {
                s = chan;
            }
        }
        if let Some(inner) = s.strip_prefix('<').and_then(|v| v.strip_suffix('>')) {
            s = inner.trim_start_matches(['@', '!', '#']);
        }
        if let Some(rest) = s.strip_prefix("user:") {
            s = rest;
        }
        s.trim().to_string()
    }
}

impl Default for DiscordConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bot_token: String::new(),
            bot_token_env: "DISCORD_BOT_TOKEN".to_string(),
            allowed_users: Vec::new(),
            allowed_channels: Vec::new(),
            free_response_channels: Vec::new(),
            allow_dms: true,
            require_mention_in_guilds: true,
            home_channel_id: String::new(),
            default_session: "fresh".to_string(),
            stream_edit_ms: 900,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhatsAppConfig {
    pub enabled: bool,
    pub bridge_bin: String,
    pub bridge_socket: Option<PathBuf>,
    pub allowed_jids: Vec<String>,
    pub home_jid: String,
    pub default_session: String,
}

impl Default for WhatsAppConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bridge_bin: "kaede-wa-bridge".to_string(),
            bridge_socket: None,
            allowed_jids: Vec::new(),
            home_jid: String::new(),
            default_session: "fresh".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsConfig {
    pub shell_timeout_secs: u64,
    pub obscura_bin: String,
    /// Optional SearXNG JSON endpoint for `web_search` (empty = built-in DuckDuckGo search).
    pub web_search_url: String,
    /// Sustituir comandos bash inequivocos (grep -n, sed -n 'A,Bp', cat|head)
    /// por la tool nativa equivalente cuando el fichero esta indexado.
    /// false = modo observacion: solo se registra en el log que se habria
    /// interceptado, sin cambiar el comportamiento.
    pub intercept_bash: bool,
    /// Techo de pasos por nivel (raiz o subtareas directas de un padre). 0 = sin limite.
    pub max_steps: usize,
    /// Techo total de nodos (tareas + subtareas en todo el arbol). 0 = sin limite.
    pub max_total_steps: usize,
    /// Tamano minimo de plan que se le exige al modelo para trabajo no trivial.
    /// 0 desactiva el aviso.
    pub min_plan_steps: usize,
    /// Anadir (o mover al final) el paso obligatorio de evaluar y guardar en
    /// Kaede Memory lo relevante antes de cerrar el turno.
    pub auto_memory_step: bool,
    /// Rechazar pasos cuyo titulo sea un comando de shell, un flag o el nombre
    /// de una tool: un paso es un resultado, no el mecanismo para lograrlo.
    pub reject_command_steps: bool,
    /// Exigir cumplimiento estricto uno a uno: una sola hoja activa, sin cierres
    /// masivos `done` en bloque, sin saltarse pasos abiertos y con `note` de evidencia.
    pub strict_sequential: bool,
    /// Ejecutar en paralelo las llamadas a tools de un mismo batch del asistente
    /// cuando TODAS son de solo lectura o shell independiente. Las tools que
    /// mutan checklist, memoria, vault, subagentes o sesion siguen en serie.
    pub parallel_tool_calls: bool,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            shell_timeout_secs: 300,
            obscura_bin: "obscura".to_string(),
            web_search_url: String::new(),
            intercept_bash: false,
            max_steps: crate::steps::DEFAULT_MAX_STEPS,
            max_total_steps: crate::steps::DEFAULT_MAX_TOTAL_STEPS,
            min_plan_steps: crate::steps::DEFAULT_MIN_PLAN_STEPS,
            auto_memory_step: true,
            reject_command_steps: true,
            strict_sequential: true,
            parallel_tool_calls: true,
        }
    }
}

impl ToolsConfig {
    /// Politica de checklist derivada de la configuracion.
    pub fn step_policy(&self) -> crate::steps::StepPolicy {
        crate::steps::StepPolicy {
            max_steps: self.max_steps,
            max_total_steps: self.max_total_steps,
            auto_memory_step: self.auto_memory_step,
            reject_command_steps: self.reject_command_steps,
            strict_sequential: self.strict_sequential,
        }
    }
}

/// Exact-match response cache (GPTCache-style, exact key only: no semantic
/// similarity, so a hit can never return an answer to a different question).
///
/// The key is a SHA-256 over the fully rendered request payload (model,
/// messages, tools, temperature, max_tokens, reasoning effort), so any change
/// in the conversation, the tool schema or the sampling parameters is a miss.
///
/// This is a CORE, always-on feature of the agent: there is no `enabled`
/// switch. The remaining fields only tune the retention policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    /// Seconds a cached answer stays valid. `0` = never expires.
    pub ttl_secs: u64,
    /// Maximum number of cached answers kept in memory (LRU eviction).
    pub max_entries: usize,
    /// Skip caching answers larger than this many bytes (0 = no cap).
    pub max_entry_bytes: usize,
    /// Persist the cache to `<data_dir>/response-cache.json` so it survives restarts.
    pub persist: bool,
    /// Only cache requests whose temperature is at or below this value.
    /// Sampling with high temperature is meant to vary, so it is not cached.
    pub max_temperature: f32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            ttl_secs: 86_400,
            max_entries: 512,
            max_entry_bytes: 262_144,
            persist: true,
            max_temperature: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    pub servers: BTreeMap<String, McpServerConfig>,
    /// Watch `config.toml` and hotplug MCP servers when the `[mcp.servers]` table changes.
    pub hotplug: bool,
    /// Poll interval for the config watcher, in seconds.
    pub watch_interval_secs: u64,
    /// Reconnect a server automatically when a tool call fails on a dead transport.
    pub auto_reconnect: bool,
    /// Auto-index the session workspace on the first codebase tool call when unindexed.
    pub auto_index: bool,
    /// HTTP endpoint of `codebase-memory-mcp` used by the native fallback path.
    pub codebase_url: String,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            servers: BTreeMap::new(),
            hotplug: true,
            watch_interval_secs: 3,
            auto_reconnect: true,
            auto_index: true,
            codebase_url: "http://127.0.0.1:7474/mcp".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub deferred: bool,
    pub timeout_secs: u64,
    /// Optional working directory for the MCP child process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    /// Keep the server registered but never auto-connect it (manual `mcp_manage reload`).
    #[serde(default)]
    pub disabled: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
            deferred: true,
            timeout_secs: 120,
            cwd: None,
            disabled: false,
        }
    }
}

impl AgentConfig {
    /// Load configuration from disk if present, otherwise return portable defaults.
    pub fn load(paths: &KaedePaths) -> anyhow::Result<Self> {
        if !paths.config_file.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&paths.config_file)
            .with_context(|| format!("failed to read {}", paths.config_file.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse {}", paths.config_file.display()))?;
        Ok(cfg)
    }

    /// Persist configuration to disk.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let raw = toml::to_string_pretty(self)?;
        fs::write(path, raw).with_context(|| format!("failed to write {}", path.display()))?;
        Ok(())
    }

    /// Resolve effective system prompt text (either inline or loaded from `soul_path`).
    ///
    /// The prompt stays SHORT on purpose: the behavioural doctrines (checklist,
    /// MCP/native tools, desktop control, tool self-repair, parallel batches)
    /// are enforced by the core (guards, completion audit, loop detector) and
    /// injected dynamically when they apply, instead of being carried in every
    /// request. Only the base identity prompt is sent here.
    pub fn effective_system_prompt(&self) -> String {
        let base = if let Some(ref soul) = self.prompt.soul_path
            && let Ok(text) = fs::read_to_string(soul)
        {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                trimmed.to_string()
            } else {
                self.prompt.system_prompt.trim().to_string()
            }
        } else {
            self.prompt.system_prompt.trim().to_string()
        };
        base
    }

    /// Full doctrine bundle, for callers that explicitly want the long form
    /// (tests, docs, a manual prompt dump). NOT used by the daemon's per-turn
    /// request: the core injects each doctrine only when it applies.
    pub fn full_system_prompt(&self) -> String {
        format!(
            "{}\n\n{STEPS_DOCTRINE}\n\n{MCP_DOCTRINE}\n\n{UI_DOCTRINE}\n\n{TOOL_SELF_REPAIR_DOCTRINE}\n\n{PARALLEL_DOCTRINE}",
            self.effective_system_prompt()
        )
    }

    /// Resolve secret value checking inline config -> process env -> `.env` file.
    pub fn resolve_secret(&self, inline: &str, env_key: &str, env_file: &HashMap<String, String>) -> String {
        if !inline.trim().is_empty() {
            return inline.trim().to_string();
        }
        if !env_key.trim().is_empty() {
            if let Ok(val) = std::env::var(env_key)
                && !val.trim().is_empty()
            {
                return val.trim().to_string();
            }
            if let Some(val) = env_file.get(env_key)
                && !val.trim().is_empty()
            {
                return val.trim().to_string();
            }
        }
        String::new()
    }

    /// Load `.env` map from the config directory.
    pub fn load_env_map(&self, paths: &KaedePaths) -> HashMap<String, String> {
        parse_env_file(&paths.env_file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discord_config_parses_numeric_and_string_snowflakes() {
        let raw = r#"
[channels.discord]
enabled = true
allowed_users = [111222333444555666, "999888777666555444"]
home_channel_id = 123456789012345678
"#;
        let cfg: AgentConfig = toml::from_str(raw).unwrap();
        assert!(cfg.channels.discord.enabled);
        assert_eq!(
            cfg.channels.discord.allowed_users,
            vec!["111222333444555666", "999888777666555444"]
        );
        assert_eq!(cfg.channels.discord.home_channel_id, "123456789012345678");
    }
}
