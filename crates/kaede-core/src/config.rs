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
Never invent command output, file paths, or verification results.";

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
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            shell_timeout_secs: 300,
            obscura_bin: "obscura".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct McpConfig {
    pub servers: BTreeMap<String, McpServerConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub deferred: bool,
    pub timeout_secs: u64,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            args: Vec::new(),
            env: BTreeMap::new(),
            deferred: true,
            timeout_secs: 120,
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
        if let Some(ref soul) = self.prompt.soul_path
            && let Ok(text) = fs::read_to_string(soul)
        {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
        self.prompt.system_prompt.trim().to_string()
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
