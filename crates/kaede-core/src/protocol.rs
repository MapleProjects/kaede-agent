use serde::{Deserialize, Serialize};

/// Origin or delivery channel for a session turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelKind {
    Tui,
    Cli,
    Telegram,
    Discord,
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
            Self::Discord => "discord",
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

/// Image input attached by any channel (Telegram photo, Discord upload, WhatsApp media, or CLI path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageAttachment {
    /// Local file path or data URL (`data:image/...;base64,...`).
    pub source: String,
    pub mime: String,
    #[serde(default)]
    pub caption: Option<String>,
    /// Original file name as sent by the user (Telegram `document.file_name`, WhatsApp media name).
    #[serde(default)]
    pub name: Option<String>,
    /// Size in bytes when known by the channel.
    #[serde(default)]
    pub size: Option<u64>,
}

impl ImageAttachment {
    /// Build an attachment from a local path, inferring MIME from magic bytes/extension.
    pub fn from_path(path: impl Into<String>, mime: impl Into<String>) -> Self {
        Self {
            source: path.into(),
            mime: mime.into(),
            caption: None,
            name: None,
            size: None,
        }
    }

    /// True when the attachment is a raster image the vision pipeline can inline.
    pub fn is_raster_image(&self) -> bool {
        matches!(
            self.mime.as_str(),
            "image/png" | "image/jpeg" | "image/jpg" | "image/webp" | "image/gif"
        )
    }

    /// Human-readable label: original file name when known, otherwise the local path.
    pub fn label(&self) -> &str {
        self.name.as_deref().unwrap_or(self.source.as_str())
    }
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
    #[serde(default)]
    pub last_prompt_tokens: u64,
    #[serde(default)]
    pub last_cache_read_tokens: u64,
    #[serde(default)]
    pub last_context_tokens: u64,
}

impl UsageMetrics {
    pub fn merge(&mut self, other: &Self) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        let other_prompt = if other.last_prompt_tokens > 0 {
            other.last_prompt_tokens
        } else {
            other.input_tokens + other.cache_read_tokens
        };
        if other_prompt > 0 {
            self.last_prompt_tokens = other_prompt;
            self.last_cache_read_tokens = if other.last_cache_read_tokens > 0 {
                other.last_cache_read_tokens.min(other_prompt)
            } else {
                other.cache_read_tokens.min(other_prompt)
            };
            self.last_context_tokens = if other.last_context_tokens > 0 {
                other.last_context_tokens
            } else {
                other_prompt + other.output_tokens
            };
        }
    }

    pub fn total_prompt_tokens(&self) -> u64 {
        self.input_tokens + self.cache_read_tokens
    }

    pub fn cache_hit_ratio(&self) -> f64 {
        let total = self.total_prompt_tokens();
        if total == 0 {
            0.0
        } else {
            (self.cache_read_tokens as f64 / total as f64).clamp(0.0, 1.0)
        }
    }

    pub fn last_cache_hit_ratio(&self) -> f64 {
        if self.last_prompt_tokens == 0 {
            self.cache_hit_ratio()
        } else {
            (self.last_cache_read_tokens as f64 / self.last_prompt_tokens as f64).clamp(0.0, 1.0)
        }
    }

    pub fn active_context_tokens(&self) -> u64 {
        if self.last_context_tokens > 0 {
            self.last_context_tokens
        } else if self.last_prompt_tokens > 0 {
            self.last_prompt_tokens
        } else {
            self.total_prompt_tokens()
        }
    }
}

/// Persistent session metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    #[default]
    Pending,
    InProgress,
    Done,
    Skipped,
    Failed,
}

impl StepStatus {
    pub fn symbol(&self) -> &'static str {
        match self {
            Self::Pending => "○",
            Self::InProgress => "◐",
            Self::Done => "✓",
            Self::Skipped => "–",
            Self::Failed => "✗",
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Done => "done",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
        }
    }
}

/// Live checklist item displayed in TUI and channel summaries.
///
/// Supports arbitrary hierarchical nesting (`subtasks`) so main tasks are never
/// overwritten or lost when mid-task issues, expansions, or topic detours arise.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepItem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub status: StepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subtasks: Vec<StepItem>,
}

impl StepItem {
    /// Create a leaf checklist step without subtasks.
    pub fn new(title: impl Into<String>, status: StepStatus) -> Self {
        Self {
            id: None,
            title: title.into(),
            status,
            note: None,
            subtasks: Vec::new(),
        }
    }

    /// Create a checklist step pre-populated with child subtasks.
    pub fn with_subtasks(
        title: impl Into<String>,
        status: StepStatus,
        subtasks: Vec<StepItem>,
    ) -> Self {
        Self {
            id: None,
            title: title.into(),
            status,
            note: None,
            subtasks,
        }
    }
}

/// Execution mode for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    #[default]
    Build,
    Plan,
}

impl SessionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Plan => "plan",
        }
    }
}

/// Subagent execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Running,
    Waiting,
    Completed,
    Failed,
    Killed,
}

/// Active or recently finished subagent metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentInfo {
    pub id: String,
    pub parent_session_id: String,
    pub session_id: String,
    pub role: String,
    pub type_name: String,
    pub status: SubagentStatus,
    pub workspace: String,
    pub workdir: String,
    pub started_at: String,
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
}

/// Background shell task status tracked by the daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackgroundTaskInfo {
    pub id: String,
    #[serde(default)]
    pub session_id: Option<String>,
    pub command: String,
    pub cwd: String,
    pub running: bool,
    #[serde(default)]
    pub exit_code: Option<i32>,
    pub started_at: String,
    pub elapsed_secs: u64,
}

/// Session that was mid-flight when the daemon stopped, detected at startup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterruptedSession {
    pub session_id: String,
    pub title: String,
    pub cwd: String,
    /// Why the session is considered interrupted (turn cut, tool calls pending, steps open).
    pub reason: String,
    /// Role of the last persisted message (`user`, `tool`, `assistant`).
    pub last_role: String,
    /// Steps still marked `in_progress` or `pending`.
    #[serde(default)]
    pub pending_steps: Vec<StepItem>,
    /// How many times this session was already auto-resumed after a restart.
    #[serde(default)]
    pub resume_attempts: u32,
    pub updated_at: String,
}

/// Multiple-choice prompt specification sent via `ask_question`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionSpec {
    pub question: String,
    pub options: Vec<String>,
    #[serde(default)]
    pub is_multi_select: bool,
}

/// Interactive question awaiting user selection across connected channels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingQuestion {
    pub id: String,
    pub session_id: String,
    #[serde(default)]
    pub context: Option<String>,
    pub questions: Vec<QuestionSpec>,
    pub created_at: String,
}

/// Persistent session metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub cwd: String,
    pub model: String,
    pub route: RouteTarget,
    #[serde(default)]
    pub mode: SessionMode,
    #[serde(default)]
    pub steps: Vec<StepItem>,
    pub message_count: usize,
    pub usage: UsageMetrics,
    #[serde(default)]
    pub created_at: String,
    pub updated_at: String,
}

/// Real-time in-memory state of an in-flight turn for seamless `/resume` hydration across platforms.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ActiveRunSnapshot {
    pub run_id: String,
    pub started_at: String,
    #[serde(default)]
    pub origin_channel: Option<ChannelKind>,
    #[serde(default)]
    pub active_tool_name: Option<String>,
    #[serde(default)]
    pub active_tool_command: Option<String>,
    #[serde(default)]
    pub active_tool_started_at: Option<String>,
    #[serde(default)]
    pub live_text: String,
    #[serde(default)]
    pub live_reasoning: String,
    #[serde(default)]
    pub recent_actions: Vec<(String, usize)>,
    #[serde(default)]
    pub tool_count: usize,
    #[serde(default)]
    pub status_title: Option<String>,
    #[serde(default)]
    pub retry_note: Option<String>,
}

/// Lightweight live summary of a currently running session in the daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveRunInfo {
    pub session_id: String,
    pub run_id: String,
    pub title: String,
    pub origin_channel: ChannelKind,
    pub active_channel: ChannelKind,
    pub done_steps: usize,
    pub total_steps: usize,
    #[serde(default)]
    pub active_step_title: Option<String>,
    #[serde(default)]
    pub active_tool: Option<String>,
    pub started_at: String,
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

/// Hot control commands accepted from any channel (`/resume`, `/route`, `/cwd`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlCommand {
    SwitchSession { session_id: String },
    NewSession { session_id: Option<String>, cwd: Option<String> },
    Rewind { turns: usize },
    SetRoute { route: RouteTarget },
    SetCwd { cwd: String },
    SetModel { model: String },
    /// Global hot reasoning effort control (`None` = inspect, `Some("auto")` = highest detected, `Some("detect")` = re-probe API, or explicit level).
    SetReasoning {
        #[serde(default)]
        effort: Option<String>,
    },
    SetMode { mode: SessionMode },
    RenameSession { title: String },
    BindChannel { channel: ChannelKind, peer_id: String },
    UnbindChannel { channel: ChannelKind, peer_id: String },
    AnswerQuestion {
        question_id: String,
        answers: Vec<Vec<usize>>,
        #[serde(default)]
        custom_text: Option<String>,
    },
    Compact,
    Abort,
    /// List MCP servers with live connection status and tool counts.
    McpList,
    /// Hotplug a new MCP server at runtime (no daemon restart).
    McpAdd {
        name: String,
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: std::collections::BTreeMap<String, String>,
        #[serde(default)]
        deferred: Option<bool>,
        #[serde(default)]
        timeout_secs: Option<u64>,
        /// Persist the server into `config.toml` so it survives restarts.
        #[serde(default)]
        persist: bool,
    },
    /// Remove an MCP server at runtime.
    McpRemove {
        name: String,
        #[serde(default)]
        persist: bool,
    },
    /// Reconnect one MCP server (`name`) or every server (`name` empty).
    McpReload {
        #[serde(default)]
        name: String,
    },
    /// Index the session workspace into the codebase graph.
    CodebaseIndex {
        #[serde(default)]
        path: Option<String>,
    },
    /// List scheduled jobs (pending/running by default, `all` includes terminal ones).
    ScheduleList {
        #[serde(default)]
        all: bool,
    },
    /// Cancel a scheduled job by id.
    ScheduleCancel { id: String },
}

/// Frames sent from clients (`kaede` TUI/CLI, channel bridges) to `kaede-agentd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientFrame {
    Auth { token: String },
    Subscribe { session_id: String },
    CreateSession {
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        channel: Option<ChannelKind>,
    },
    SendMessage {
        session_id: String,
        text: String,
        #[serde(default)]
        images: Vec<ImageAttachment>,
        channel: ChannelKind,
        #[serde(default)]
        cwd: Option<String>,
    },
    Btw {
        session_id: String,
        prompt: String,
    },
    KillTask {
        session_id: String,
        kind: String,
        id: String,
    },
    Command {
        session_id: String,
        command: ControlCommand,
        channel: ChannelKind,
    },
    AnswerQuestion {
        session_id: String,
        question_id: String,
        answers: Vec<Vec<usize>>,
        #[serde(default)]
        custom_text: Option<String>,
    },
    ListSessions,
    ListTasks { session_id: String },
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
        #[serde(default)]
        subagents: Vec<SubagentInfo>,
        #[serde(default)]
        background_tasks: Vec<BackgroundTaskInfo>,
        #[serde(default)]
        pending_question: Option<PendingQuestion>,
        #[serde(default)]
        active_run: Option<ActiveRunSnapshot>,
        #[serde(default)]
        active_runs: Vec<ActiveRunInfo>,
    },
    ActiveRunsUpdated {
        runs: Vec<ActiveRunInfo>,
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
        /// Adjuntos que el usuario envio con este mensaje, para que cada
        /// superficie muestre el mensaje tal como se envio.
        #[serde(default)]
        images: Vec<ImageAttachment>,
    },
    TurnRedirected {
        session_id: String,
        run_id: String,
        channel: ChannelKind,
        user_text: String,
        timestamp: String,
        #[serde(default)]
        images: Vec<ImageAttachment>,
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
    StepMessage {
        session_id: String,
        run_id: String,
        source_channel: ChannelKind,
        route: RouteTarget,
        text: String,
        #[serde(default)]
        interim: bool,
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
        #[serde(default)]
        diff: Option<String>,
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
    StepsUpdated {
        session_id: String,
        steps: Vec<StepItem>,
    },
    SubagentUpdated {
        session_id: String,
        subagents: Vec<SubagentInfo>,
    },
    BackgroundTaskUpdated {
        session_id: String,
        tasks: Vec<BackgroundTaskInfo>,
    },
    QuestionPrompt {
        session_id: String,
        question: PendingQuestion,
    },
    QuestionResolved {
        session_id: String,
        question_id: String,
        answer_summary: String,
    },
    TasksReport {
        session_id: String,
        steps: Vec<StepItem>,
        subagents: Vec<SubagentInfo>,
        background_tasks: Vec<BackgroundTaskInfo>,
    },
    BtwReply {
        session_id: String,
        question: String,
        answer: String,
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
    /// Active scheduled jobs (pending or running), broadcast whenever one is
    /// created, claimed, finished, failed or cancelled.
    SchedulesUpdated {
        jobs: Vec<crate::store::ScheduledJob>,
    },
}
