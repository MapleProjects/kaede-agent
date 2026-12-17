use crate::paths::{KaedePaths, parse_env_file};
use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are Kaede, a fast technical AI assistant and coding agent.\n\
Be direct, concise, and factual. Match the user's language; keep technical terms in English.\n\
For multi-step tasks (3+ steps), maintain a live checklist with `update_steps`.\n\
When design choices or requirements are ambiguous, use `ask_question` and ALWAYS include clear `context` explaining root cause, findings, and trade-offs so the user has full background before picking.\n\
Delegate independent parallel work with `parallel_tasks` or `invoke_subagent` (supporting `worktree` isolation).\n\
When inspecting or modifying codebases, map architecture and symbol callers via codebase-memory tools before reading or editing files directly.\n\
Use Kaede Memory tools (`memory_recall`, `memory_write`, `memory_update`, `memory_delete`) for durable facts, procedures, decisions, and fixes.\n\
When inspecting images or screenshots on disk, use `view_image` or `read_file` directly; `send_media` only delivers files to the user and is never returned to you.\n\
Service management and self-updates: You may run `systemctl --user stop/start/restart kaede-agentd`, `cp`, `install`, or `kaede restart --bin <path>`. Shell commands that control `kaede-agentd` are automatically isolated in an external transient systemd scope so stop/deploy/start chains finish cleanly instead of killing the caller.\n\
Never invent command output, file paths, or verification results.";

/// Always-appended doctrine that teaches the model to exploit every available MCP surface.
pub const MCP_DOCTRINE: &str = "\
## MCP and codebase doctrine (always active)

Tool surface: native tools, Kaede Memory, codebase graph tools, eager MCP tools, and deferred MCP tools.
- Eager MCP tools are already in your schema. Use them directly; never re-discover them with `tool_search`.
- Deferred MCP tools are hidden until discovered: call `tool_search` with concrete keywords (server name, action verb, domain noun) BEFORE concluding a capability is missing, then invoke with `tool_call_mcp`.
- Prefer a specialized MCP tool over a generic shell command whenever one exists (browser automation, Android control, graph queries, memory). Shell is the fallback, not the default.
- If an MCP tool fails with a transport/connection error, call `mcp_manage` action=reload for that server and retry once before falling back to native tools.
- To add a capability mid-session, use `mcp_manage` action=add (hotplug, no restart) and then use the new tools on the next turn. Use action=persist to keep it across restarts.
- Codebase graph: for ANY code task, first `get_architecture` (or `list_projects`), then `search_graph`/`query_graph` to locate symbols, `trace_path` for callers/callees, and `get_code_snippet` to read exact bodies. Only after that use `read_file`/`grep_search` for line-level detail.
- If the graph is empty or stale, run `index_repository` on the workspace root (or `/index`) before answering code questions.
- Never claim a tool, server, or capability is unavailable without first checking `tool_search` and `mcp_manage` action=list.";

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
            max_concurrent_subagents: 6,
            fresh_session_idle_minutes: 120,
            resume_on_start: true,
            resume_max_age_hours: 6,
            resume_max_sessions: 5,
            resume_max_attempts: 0,
            resume_delay_secs: 8,
            wait_for_background_jobs: true,
            background_wait_max_secs: 0,
            background_nudge_secs: 60,
            scheduler_poll_secs: 5,
            scheduler_stale_claim_secs: 1800,
            scheduler_max_attempts: 3,
            scheduler_late_warn_secs: 300,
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
            max_tool_output_bytes: 12_000,
            vision_max_dim: 1568,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    pub enabled: bool,
    /// "qdrant" or "embedded"
    pub backend: String,
    pub qdrant_url: String,
    pub qdrant_api_key: String,
    pub qdrant_api_key_env: String,
    pub collection: String,
    /// "http", "openai", or "lexical"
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
            embed_provider: "http".to_string(),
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
    /// Sustituir comandos bash inequivocos (grep -n, sed -n 'A,Bp', cat|head)
    /// por la tool nativa equivalente cuando el fichero esta indexado.
    /// false = modo observacion: solo se registra en el log que se habria
    /// interceptado, sin cambiar el comportamiento.
    pub intercept_bash: bool,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            shell_timeout_secs: 300,
            obscura_bin: "obscura".to_string(),
            intercept_bash: false,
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
        format!("{base}\n\n{}", MCP_DOCTRINE)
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
