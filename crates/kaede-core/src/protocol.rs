use serde::{Deserialize, Serialize};

/// Origin or delivery channel for a session turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelKind {
    Tui,
    Cli,
    Telegram,
    WhatsApp,
    Cron,
    Subagent,
    System,
}

impl ChannelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tui => "tui",
            Self::Cli => "cli",
            Self::Telegram => "telegram",
            Self::WhatsApp => "whatsapp",
            Self::Cron => "cron",
            Self::Subagent => "subagent",
            Self::System => "system",
        }
    }
}

impl std::fmt::Display for ChannelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live response delivery policy for a shared session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RouteTarget {
    /// Deliver to all connected UIs and configured messaging channels bound to this session.
    All,
    /// Deliver only to live TUI subscribers plus the channel that originated the message.
    OriginPlusTui,
    /// Deliver exclusively to explicit channels.
    Channels { channels: Vec<ChannelKind> },
    /// Live TUI only, suppress messaging notifications.
    TuiOnly,
}

impl Default for RouteTarget {
    fn default() -> Self {
        Self::All
    }
}

/// Image input attached by any channel (Telegram photo, WhatsApp media, or local CLI path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageAttachment {
    /// Local file path or data URL (`data:image/...;base64,...`).
    pub source: String,
    pub mime: String,
    #[serde(default)]
    pub caption: Option<String>,
}

/// Outgoing file or media artifact emitted during a turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaDelivery {
    pub path: String,
    pub kind: String,
    #[serde(default)]
    pub caption: Option<String>,
}

/// Tool call recorded in persistent session history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Token and prefix-cache telemetry reported by the LLM provider.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageMetrics {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub reasoning_tokens: u64,
}

impl UsageMetrics {
    pub fn merge(&mut self, other: &Self) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
    }

    pub fn cache_hit_ratio(&self) -> f64 {
        let total = self.input_tokens + self.cache_read_tokens;
        if total == 0 {
            0.0
        } else {
            self.cache_read_tokens as f64 / total as f64
        }
    }
}

/// Persistent session metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub cwd: String,
    pub model: String,
    pub route: RouteTarget,
    pub message_count: usize,
    pub usage: UsageMetrics,
    pub updated_at: String,
}

/// Persistent message stored in SQLite WAL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: i64,
    pub session_id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallRecord>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub images: Vec<ImageAttachment>,
    #[serde(default)]
    pub preflight_context: Option<String>,
    pub source_channel: ChannelKind,
    pub created_at: String,
}

/// Hot control commands accepted from any channel (`/session`, `/route`, `/cwd`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlCommand {
    SwitchSession { session_id: String },
    NewSession { session_id: Option<String>, cwd: Option<String> },
    SetRoute { route: RouteTarget },
    SetCwd { cwd: String },
    SetModel { model: String },
    Compact,
    Abort,
}

/// Frames sent from clients (`kaede` TUI/CLI, channel bridges) to `kaede-agentd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientFrame {
    Auth { token: String },
    Subscribe { session_id: String },
    SendMessage {
        session_id: String,
        text: String,
        #[serde(default)]
        images: Vec<ImageAttachment>,
        channel: ChannelKind,
        #[serde(default)]
        cwd: Option<String>,
    },
    Command {
        session_id: String,
        command: ControlCommand,
        channel: ChannelKind,
    },
    ListSessions,
    GetHistory { session_id: String, limit: usize },
    Status,
}

/// Real-time events broadcast from `kaede-agentd` to all subscribed clients and channel adapters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Snapshot {
        session: SessionSummary,
        messages: Vec<StoredMessage>,
        running: bool,
    },
    SessionsList {
        sessions: Vec<SessionSummary>,
    },
    TurnStart {
        session_id: String,
        run_id: String,
        channel: ChannelKind,
        user_text: String,
        timestamp: String,
    },
    MemoryPreflight {
        session_id: String,
        run_id: String,
        top_score: f32,
        entities: Vec<String>,
        injected_chars: usize,
    },
    ReasoningDelta {
        session_id: String,
        run_id: String,
        delta: String,
    },
    TextDelta {
        session_id: String,
        run_id: String,
        delta: String,
    },
    ToolStart {
        session_id: String,
        run_id: String,
        call_id: String,
        name: String,
        preview: String,
    },
    ToolResult {
        session_id: String,
        run_id: String,
        call_id: String,
        name: String,
        ok: bool,
        preview: String,
        bytes: usize,
    },
    TurnComplete {
        session_id: String,
        run_id: String,
        source_channel: ChannelKind,
        route: RouteTarget,
        final_text: String,
        media: Vec<MediaDelivery>,
        usage: UsageMetrics,
    },
    SessionUpdated {
        session: SessionSummary,
    },
    Notice {
        session_id: String,
        level: String,
        message: String,
    },
    Error {
        session_id: String,
        message: String,
    },
    StatusReport {
        active_runs: usize,
        sessions_count: usize,
        memory_backend: String,
        model: String,
    },
}
