use crate::markdown::{render_diff, render_markdown};
use anyhow::{Context, bail};
use crossterm::event::{Event, EventStream, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures::{SinkExt, StreamExt};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    BackgroundTaskInfo, ChannelKind, ClientFrame, ControlCommand, ImageAttachment, PendingQuestion,
    RouteTarget, ServerEvent, SessionMode, SessionSummary, StepItem, StepStatus, SubagentInfo,
    SubagentStatus,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, List, ListItem, Paragraph, Wrap};
use std::io::{self, Write as _};
use std::path::Path;
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMsg};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

const SLASH_HINTS: &[(&str, &str)] = &[
    ("/resume", "View session messages & tasks or resume another (/resume <id>)"),
    ("/new", "Start a fresh clean session (/clear)"),
    ("/clear", "Reset conversation view into a clean session"),
    ("/rewind", "Roll back the last N turns (/rewind [n])"),
    ("/plan", "Switch to Plan mode or submit a planning task"),
    ("/mode", "Toggle execution mode (build | plan)"),
    ("/diff", "Open interactive workspace git diff viewer"),
    ("/tasks", "Open Task & Subagent Manager overlay"),
    ("/agents", "Inspect active and waiting subagents"),
    ("/context", "Show context window and prefix-cache telemetry"),
    ("/btw", "Ask a quick side question without mutating session"),
    ("/copy", "Copy the latest Kaede response to clipboard"),
    ("/model", "Switch active model (/model <id>)"),
    ("/cwd", "Change workspace directory (/cwd <dir>)"),
    ("/rename", "Rename current session (/rename <title>)"),
    ("/route", "all | origin | telegram | discord | whatsapp | tui"),
    ("/mcp", "MCP servers: list | add <name> <cmd> [args] | remove <name> | reload [name]"),
    ("/index", "Index the workspace into the codebase graph (/index [path])"),
    ("/compact", "Summarize older turns preserving cache tail"),
    ("/abort", "Stop current generation immediately (Esc / Ctrl+X)"),
    ("/help", "Show all commands and keybindings"),
    ("/exit", "Exit terminal UI (/quit)"),
];

/// How `kaede` CLI launches its initial session.
#[derive(Debug, Clone)]
pub enum TuiStartup {
    /// Start in a brand-new clean session with no stale context.
    Fresh,
    /// Attach to the most recently updated non-empty session (`kaede -c`).
    Latest,
    /// Attach explicitly to a named session (`kaede -r <id>` / `kaede attach <id>`).
    Attach(String),
}

/// Startup overrides passed from Agy-compatible CLI flags (`-i`, `--mode`, `--model`).
#[derive(Debug, Clone)]
pub struct TuiOptions {
    pub startup: TuiStartup,
    pub ws_url: Option<String>,
    pub autostart: bool,
    pub initial_prompt: Option<String>,
    pub initial_mode: Option<SessionMode>,
    pub initial_model: Option<String>,
    pub context_window_tokens: u64,
}

enum EntryKind {
    User { channel: ChannelKind, images: usize },
    Preflight,
    ToolStart { name: String, call_id: String },
    ToolResult {
        name: String,
        call_id: String,
        ok: bool,
        diff: Option<String>,
    },
    Reasoning,
    Assistant,
    Btw { question: String },
    Notice { level: String },
    Usage,
}

struct UiEntry {
    kind: EntryKind,
    body: String,
}

struct ContextModalState;

struct SessionPickerState {
    sessions: Vec<SessionSummary>,
    filter: String,
    selected: usize,
}

impl SessionPickerState {
    fn filtered(&self) -> Vec<&SessionSummary> {
        let q = self.filter.trim().to_lowercase();
        self.sessions
            .iter()
            .filter(|s| {
                q.is_empty()
                    || s.id.to_lowercase().contains(&q)
                    || s.title.to_lowercase().contains(&q)
                    || s.cwd.to_lowercase().contains(&q)
            })
            .collect()
    }
}

struct DiffModalState {
    diff_text: String,
    scroll: u16,
}

struct TasksModalState {
    cursor: usize,
}

struct QuestionModalState {
    question: PendingQuestion,
    q_idx: usize,
    cursor: usize,
    selected: Vec<Vec<usize>>,
    custom_mode: bool,
    custom_text: String,
}

struct TuiState {
    session: Option<SessionSummary>,
    running: bool,
    active_tool: Option<String>,
    spinner_tick: usize,
    entries: Vec<UiEntry>,
    live_reasoning: String,
    live_text: String,
    show_reasoning: bool,
    show_tasks_panel: bool,
    steps: Vec<StepItem>,
    subagents: Vec<SubagentInfo>,
    background_tasks: Vec<BackgroundTaskInfo>,
    input: String,
    cursor: usize,
    slash_idx: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    scroll_from_bottom: u16,
    last_ctrl_c: Option<Instant>,
    last_esc: Option<Instant>,
    context_window_tokens: u64,
    context_modal: Option<ContextModalState>,
    picker: Option<SessionPickerState>,
    diff_modal: Option<DiffModalState>,
    tasks_modal: Option<TasksModalState>,
    question_modal: Option<QuestionModalState>,
}

impl TuiState {
    fn new(context_window_tokens: u64) -> Self {
        Self {
            session: None,
            running: false,
            active_tool: None,
            spinner_tick: 0,
            entries: Vec::new(),
            live_reasoning: String::new(),
            live_text: String::new(),
            show_reasoning: false,
            show_tasks_panel: true,
            steps: Vec::new(),
            subagents: Vec::new(),
            background_tasks: Vec::new(),
            input: String::new(),
            cursor: 0,
            slash_idx: 0,
            history: Vec::new(),
            history_idx: None,
            scroll_from_bottom: 0,
            last_ctrl_c: None,
            last_esc: None,
            context_window_tokens: context_window_tokens.max(1024),
            context_modal: None,
            picker: None,
            diff_modal: None,
            tasks_modal: None,
            question_modal: None,
        }
    }

    fn insert_char(&mut self, c: char) {
        let byte_idx = char_to_byte_idx(&self.input, self.cursor);
        self.input.insert(byte_idx, c);
        self.cursor += 1;
        self.slash_idx = 0;
    }

    fn backspace_char(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.cursor - 1;
        let start = char_to_byte_idx(&self.input, prev);
        let end = char_to_byte_idx(&self.input, self.cursor);
        self.input.replace_range(start..end, "");
        self.cursor = prev;
        self.slash_idx = 0;
    }

    fn delete_char_at_cursor(&mut self) {
        let len_chars = self.input.chars().count();
        if self.cursor >= len_chars {
            return;
        }
        let start = char_to_byte_idx(&self.input, self.cursor);
        let end = char_to_byte_idx(&self.input, self.cursor + 1);
        self.input.replace_range(start..end, "");
    }

    fn delete_prev_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let mut p = self.cursor;
        while p > 0 && chars[p - 1].is_whitespace() {
            p -= 1;
        }
        while p > 0 && !chars[p - 1].is_whitespace() {
            p -= 1;
        }
        let start = char_to_byte_idx(&self.input, p);
        let end = char_to_byte_idx(&self.input, self.cursor);
        self.input.replace_range(start..end, "");
        self.cursor = p;
    }

    fn set_input(&mut self, val: String) {
        self.cursor = val.chars().count();
        self.input = val;
        self.slash_idx = 0;
    }

    fn clear_input(&mut self) {
        self.input.clear();
        self.cursor = 0;
        self.slash_idx = 0;
        self.history_idx = None;
    }

    fn push(&mut self, kind: EntryKind, body: impl Into<String>) {
        self.entries.push(UiEntry {
            kind,
            body: body.into(),
        });
        if self.entries.len() > 600 {
            let drain = self.entries.len() - 600;
            self.entries.drain(..drain);
        }
    }

    fn last_assistant_text(&self) -> Option<&str> {
        self.entries.iter().rev().find_map(|e| match e.kind {
            EntryKind::Assistant => Some(e.body.as_str()),
            _ => None,
        })
    }

    fn apply_event(&mut self, ev: ServerEvent, current_session: &mut String, open_picker: &mut bool) {
        match ev {
            ServerEvent::Snapshot {
                session,
                messages,
                running,
                subagents,
                background_tasks,
                pending_question,
            } => {
                *current_session = session.id.clone();
                self.steps = session.steps.clone();
                self.session = Some(session);
                self.running = running;
                self.active_tool = None;
                self.subagents = subagents;
                self.background_tasks = background_tasks;
                self.question_modal = pending_question.map(QuestionModalState::new);
                self.entries.clear();
                self.live_reasoning.clear();
                self.live_text.clear();

                for m in messages {
                    match m.role.as_str() {
                        "user" => {
                            if let Some(ref pf) = m.preflight_context
                                && !pf.trim().is_empty()
                            {
                                self.push(
                                    EntryKind::Preflight,
                                    format!("{} chars recalled", pf.len()),
                                );
                            }
                            if !m.content.trim().is_empty() {
                                self.push(
                                    EntryKind::User {
                                        channel: m.source_channel,
                                        images: m.images.len(),
                                    },
                                    m.content,
                                );
                            }
                        }
                        "assistant" => {
                            if !m.reasoning.trim().is_empty() {
                                self.push(EntryKind::Reasoning, m.reasoning);
                            }
                            if !m.content.trim().is_empty() {
                                self.push(EntryKind::Assistant, m.content);
                            }
                            for tc in m.tool_calls {
                                self.push(
                                    EntryKind::ToolStart {
                                        name: tc.name.clone(),
                                        call_id: tc.id,
                                    },
                                    format_tool_arg_brief(&tc.name, &tc.arguments),
                                );
                            }
                        }
                        "tool" => {
                            let name = m.tool_name.unwrap_or_else(|| "tool".into());
                            let call_id = m.tool_call_id.unwrap_or_default();
                            let ok = !m.content.starts_with("Invalid")
                                && !m.content.starts_with("Error")
                                && !m.content.starts_with("Skipped duplicate");
                            self.push(
                                EntryKind::ToolResult {
                                    name,
                                    call_id,
                                    ok,
                                    diff: None,
                                },
                                format_bytes(m.content.len()),
                            );
                        }
                        _ => {}
                    }
                }
            }
            ServerEvent::SessionUpdated { session } => {
                if session.id == *current_session {
                    self.steps = session.steps.clone();
                    self.session = Some(session);
                }
            }
            ServerEvent::StepsUpdated { session_id, steps } => {
                if session_id == *current_session {
                    self.steps = steps;
                }
            }
            ServerEvent::SubagentUpdated {
                session_id,
                subagents,
            } => {
                if session_id == *current_session {
                    self.subagents = subagents;
                }
            }
            ServerEvent::BackgroundTaskUpdated { session_id, tasks } => {
                if session_id == *current_session {
                    self.background_tasks = tasks;
                }
            }
            ServerEvent::TasksReport {
                session_id,
                steps,
                subagents,
                background_tasks,
            } => {
                if session_id == *current_session {
                    self.steps = steps;
                    self.subagents = subagents;
                    self.background_tasks = background_tasks;
                    self.tasks_modal = Some(TasksModalState { cursor: 0 });
                }
            }
            ServerEvent::BtwReply {
                session_id,
                question,
                answer,
            } => {
                if session_id == *current_session {
                    self.push(EntryKind::Btw { question }, answer);
                }
            }
            ServerEvent::QuestionPrompt {
                session_id,
                question,
            } => {
                if session_id == *current_session {
                    self.question_modal = Some(QuestionModalState::new(question));
                }
            }
            ServerEvent::QuestionResolved { session_id, .. } => {
                if session_id == *current_session {
                    self.question_modal = None;
                }
            }
            ServerEvent::TurnStart {
                channel, user_text, ..
            } => {
                self.running = true;
                self.active_tool = None;
                self.live_reasoning.clear();
                self.live_text.clear();
                self.push(EntryKind::User { channel, images: 0 }, user_text);
            }
            ServerEvent::TurnRedirected {
                channel, user_text, ..
            } => {
                self.running = true;
                self.active_tool = None;
                self.live_reasoning.clear();
                self.live_text.clear();
                self.push(EntryKind::User { channel, images: 0 }, user_text);
            }
            ServerEvent::MemoryPreflight {
                top_score,
                entities,
                injected_chars,
                ..
            } => {
                self.push(
                    EntryKind::Preflight,
                    format!(
                        "score={top_score:.3} • {injected_chars} chars • [{}]",
                        entities.join(", ")
                    ),
                );
            }
            ServerEvent::ReasoningDelta { delta, .. } => {
                self.live_reasoning.push_str(&delta);
            }
            ServerEvent::TextDelta { delta, .. } => {
                self.live_text.push_str(&delta);
            }
            ServerEvent::ToolStart {
                call_id,
                name,
                preview,
                ..
            } => {
                self.active_tool = Some(name.clone());
                self.push(
                    EntryKind::ToolStart {
                        name: name.clone(),
                        call_id,
                    },
                    format_tool_arg_brief(&name, &preview),
                );
            }
            ServerEvent::ToolResult {
                call_id,
                name,
                ok,
                bytes,
                diff,
                ..
            } => {
                self.active_tool = None;
                let mark = if ok {
                    format_bytes(bytes)
                } else {
                    format!("err ({})", format_bytes(bytes))
                };
                self.push(
                    EntryKind::ToolResult {
                        name,
                        call_id,
                        ok,
                        diff,
                    },
                    mark,
                );
            }
            ServerEvent::StepMessage { text, .. } => {
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if !r.trim().is_empty() {
                    self.push(EntryKind::Reasoning, r);
                }
                if !text.trim().is_empty() {
                    self.push(EntryKind::Assistant, text);
                }
            }
            ServerEvent::TurnComplete {
                final_text, usage, ..
            } => {
                self.running = false;
                self.active_tool = None;
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if !r.trim().is_empty() {
                    self.push(EntryKind::Reasoning, r);
                }
                if !final_text.trim().is_empty() {
                    self.push(EntryKind::Assistant, final_text);
                }
                self.push(
                    EntryKind::Usage,
                    format!(
                        "prompt={} (cached={} {:.1}%, new={}) · ctx={} · out={}",
                        format_tokens(usage.total_prompt_tokens()),
                        format_tokens(usage.cache_read_tokens),
                        usage.cache_hit_ratio() * 100.0,
                        format_tokens(usage.input_tokens),
                        format_tokens(usage.active_context_tokens()),
                        format_tokens(usage.output_tokens),
                    ),
                );
            }
            ServerEvent::Notice { level, message, .. } => {
                self.push(EntryKind::Notice { level }, message);
            }
            ServerEvent::Error { message, .. } => {
                self.running = false;
                self.active_tool = None;
                self.push(
                    EntryKind::Notice {
                        level: "error".into(),
                    },
                    message,
                );
            }
            ServerEvent::SessionsList { sessions } => {
                if *open_picker {
                    *open_picker = false;
                    let selected = sessions
                        .iter()
                        .position(|s| s.id == *current_session)
                        .unwrap_or(0);
                    self.picker = Some(SessionPickerState {
                        sessions,
                        filter: String::new(),
                        selected,
                    });
                } else {
                    let lines: Vec<String> = sessions
                        .into_iter()
                        .map(|s| format!("{} | msgs={} | {}", s.id, s.message_count, s.cwd))
                        .collect();
                    self.push(
                        EntryKind::Notice {
                            level: "info".into(),
                        },
                        lines.join("\n"),
                    );
                }
            }
            ServerEvent::StatusReport {
                active_runs,
                sessions_count,
                memory_backend,
                model,
            } => {
                self.push(
                    EntryKind::Notice {
                        level: "info".into(),
                    },
                    format!("runs={active_runs} sessions={sessions_count} memory={memory_backend} model={model}"),
                );
            }
        }
    }
}

impl QuestionModalState {
    fn new(question: PendingQuestion) -> Self {
        let selected = vec![Vec::new(); question.questions.len()];
        Self {
            question,
            q_idx: 0,
            cursor: 0,
            selected,
            custom_mode: false,
            custom_text: String::new(),
        }
    }
}

pub async fn connect_or_autostart(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    autostart: bool,
) -> anyhow::Result<UnixStream> {
    let sock = cfg
        .daemon
        .unix_socket
        .clone()
        .unwrap_or_else(|| paths.daemon_socket.clone());

    if let Ok(stream) = UnixStream::connect(&sock).await {
        return Ok(stream);
    }
    if !autostart {
        bail!("daemon socket not reachable at {}", sock.display());
    }

    let exe = std::env::current_exe().context("cannot resolve current kaede binary")?;
    StdCommand::new(exe)
        .arg("daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to auto-start kaede daemon")?;

    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(120)).await;
        if let Ok(stream) = UnixStream::connect(&sock).await {
            return Ok(stream);
        }
    }
    bail!("timed out waiting for kaede daemon socket at {}", sock.display())
}

pub async fn run_tui(cfg: &AgentConfig, paths: &KaedePaths, opts: TuiOptions) -> anyhow::Result<()> {
    let (tx_out, mut rx_out) = mpsc::unbounded_channel::<ClientFrame>();
    let (tx_in, mut rx_in) = mpsc::unbounded_channel::<ServerEvent>();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    let (init_frame, initial_session) = match opts.startup {
        TuiStartup::Fresh => (
            ClientFrame::CreateSession {
                title: None,
                cwd: Some(cwd.clone()),
                model: opts.initial_model.clone(),
                channel: Some(ChannelKind::Tui),
            },
            String::new(),
        ),
        TuiStartup::Latest => (
            ClientFrame::Subscribe {
                session_id: "__latest__".to_string(),
            },
            "__latest__".to_string(),
        ),
        TuiStartup::Attach(id) => (
            ClientFrame::Subscribe {
                session_id: id.clone(),
            },
            id,
        ),
    };

    if let Some(url) = opts.ws_url {
        let env_map = cfg.load_env_map(paths);
        let token = cfg.resolve_secret(&cfg.daemon.auth_token, &cfg.daemon.auth_token_env, &env_map);
        let (ws_stream, _) = connect_async(&url)
            .await
            .with_context(|| format!("failed to connect WebSocket {url}"))?;
        let (mut ws_tx, mut ws_rx) = ws_stream.split();
        if !token.is_empty() {
            let raw = serde_json::to_string(&ClientFrame::Auth { token })?;
            ws_tx.send(WsMsg::Text(raw.into())).await?;
        }
        let sub = serde_json::to_string(&init_frame)?;
        ws_tx.send(WsMsg::Text(sub.into())).await?;

        tokio::spawn(async move {
            while let Some(frame) = rx_out.recv().await {
                if let Ok(raw) = serde_json::to_string(&frame)
                    && ws_tx.send(WsMsg::Text(raw.into())).await.is_err()
                {
                    break;
                }
            }
        });
        tokio::spawn(async move {
            while let Some(Ok(WsMsg::Text(raw))) = ws_rx.next().await {
                if let Ok(ev) = serde_json::from_str::<ServerEvent>(&raw) {
                    let _ = tx_in.send(ev);
                }
            }
        });
    } else {
        let stream = connect_or_autostart(cfg, paths, opts.autostart).await?;
        let (reader, mut writer) = stream.into_split();
        let sub = serde_json::to_string(&init_frame)?;
        writer.write_all(format!("{sub}\n").as_bytes()).await?;

        tokio::spawn(async move {
            while let Some(frame) = rx_out.recv().await {
                if let Ok(mut raw) = serde_json::to_string(&frame) {
                    raw.push('\n');
                    if writer.write_all(raw.as_bytes()).await.is_err() {
                        break;
                    }
                }
            }
        });
        tokio::spawn(async move {
            let mut lines = BufReader::new(reader).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if let Ok(ev) = serde_json::from_str::<ServerEvent>(&line) {
                    let _ = tx_in.send(ev);
                }
            }
        });
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = tui_loop(
        &mut terminal,
        &tx_out,
        &mut rx_in,
        initial_session,
        cwd,
        opts.initial_prompt,
        opts.initial_mode,
        opts.initial_model,
        opts.context_window_tokens,
    )
    .await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    res
}

#[allow(clippy::too_many_arguments)]
async fn tui_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    tx_out: &mpsc::UnboundedSender<ClientFrame>,
    rx_in: &mut mpsc::UnboundedReceiver<ServerEvent>,
    mut current_session: String,
    cwd: String,
    mut pending_initial_prompt: Option<String>,
    mut pending_mode: Option<SessionMode>,
    mut pending_model: Option<String>,
    context_window_tokens: u64,
) -> anyhow::Result<()> {
    let mut state = TuiState::new(context_window_tokens);
    let mut term_events = EventStream::new();
    let mut spinner_interval = tokio::time::interval(Duration::from_millis(90));
    let mut open_picker_next = false;

    loop {
        terminal.draw(|f| render_ui(f, &state, &current_session))?;

        tokio::select! {
            _ = spinner_interval.tick() => {
                if state.running
                    || state.steps.iter().any(|s| s.status == StepStatus::InProgress)
                    || state.subagents.iter().any(|s| s.status == SubagentStatus::Running)
                    || state.background_tasks.iter().any(|j| j.running)
                {
                    state.spinner_tick = state.spinner_tick.wrapping_add(1);
                }
            }
            Some(ev) = rx_in.recv() => {
                state.apply_event(ev, &mut current_session, &mut open_picker_next);
                if !current_session.is_empty() {
                    if let Some(m) = pending_mode.take() {
                        let _ = tx_out.send(ClientFrame::Command {
                            session_id: current_session.clone(),
                            command: ControlCommand::SetMode { mode: m },
                            channel: ChannelKind::Tui,
                        });
                    }
                    if let Some(mdl) = pending_model.take() {
                        let _ = tx_out.send(ClientFrame::Command {
                            session_id: current_session.clone(),
                            command: ControlCommand::SetModel { model: mdl },
                            channel: ChannelKind::Tui,
                        });
                    }
                    if let Some(p) = pending_initial_prompt.take() {
                        let (clean, images) = extract_at_images(&p, Path::new(&cwd));
                        let _ = tx_out.send(ClientFrame::SendMessage {
                            session_id: current_session.clone(),
                            text: clean,
                            images,
                            channel: ChannelKind::Tui,
                            cwd: Some(cwd.clone()),
                        });
                    }
                }
            }
            maybe_term = term_events.next() => {
                let Some(Ok(term_ev)) = maybe_term else {
                    break;
                };
                if let Event::Key(key) = term_ev {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }

                    // Global Ctrl+C: interrupt active generation or double-press to exit.
                    if (key.code, key.modifiers) == (KeyCode::Char('c'), KeyModifiers::CONTROL) {
                        if state.running {
                            let _ = tx_out.send(ClientFrame::Command {
                                session_id: current_session.clone(),
                                command: ControlCommand::Abort,
                                channel: ChannelKind::Tui,
                            });
                            state.last_ctrl_c = Some(Instant::now());
                            continue;
                        }
                        if state
                            .last_ctrl_c
                            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
                        {
                            break;
                        }
                        state.last_ctrl_c = Some(Instant::now());
                        state.push(
                            EntryKind::Notice {
                                level: "info".into(),
                            },
                            "Press Ctrl+C again to exit (or Ctrl+D / /exit).",
                        );
                        continue;
                    }

                    // Question modal takes highest priority.
                    if let Some(ref mut qm) = state.question_modal {
                        let cur_opts_len = qm.question.questions[qm.q_idx].options.len();
                        let multi = qm.question.questions[qm.q_idx].is_multi_select;
                        if qm.custom_mode {
                            match key.code {
                                KeyCode::Esc | KeyCode::Tab => qm.custom_mode = false,
                                KeyCode::Backspace => {
                                    qm.custom_text.pop();
                                }
                                KeyCode::Enter => {
                                    let qid = qm.question.id.clone();
                                    let answers = qm.selected.clone();
                                    let custom = (!qm.custom_text.trim().is_empty())
                                        .then(|| qm.custom_text.clone());
                                    state.question_modal = None;
                                    let _ = tx_out.send(ClientFrame::AnswerQuestion {
                                        session_id: current_session.clone(),
                                        question_id: qid,
                                        answers,
                                        custom_text: custom,
                                    });
                                }
                                KeyCode::Char(c) => qm.custom_text.push(c),
                                _ => {}
                            }
                            continue;
                        }
                        match key.code {
                            KeyCode::Up => qm.cursor = qm.cursor.saturating_sub(1),
                            KeyCode::Down => {
                                if qm.cursor + 1 < cur_opts_len {
                                    qm.cursor += 1;
                                }
                            }
                            KeyCode::Char(' ') => {
                                let sel = &mut qm.selected[qm.q_idx];
                                if multi {
                                    if let Some(pos) = sel.iter().position(|&x| x == qm.cursor) {
                                        sel.remove(pos);
                                    } else {
                                        sel.push(qm.cursor);
                                    }
                                } else {
                                    *sel = vec![qm.cursor];
                                }
                            }
                            KeyCode::Char(d @ '1'..='9') => {
                                let idx = (d as u8 - b'1') as usize;
                                if idx < cur_opts_len {
                                    qm.cursor = idx;
                                    let sel = &mut qm.selected[qm.q_idx];
                                    if multi {
                                        if let Some(pos) = sel.iter().position(|&x| x == idx) {
                                            sel.remove(pos);
                                        } else {
                                            sel.push(idx);
                                        }
                                    } else {
                                        *sel = vec![idx];
                                    }
                                }
                            }
                            KeyCode::Tab => qm.custom_mode = true,
                            KeyCode::Enter => {
                                if qm.selected[qm.q_idx].is_empty() && cur_opts_len > 0 {
                                    qm.selected[qm.q_idx] = vec![qm.cursor];
                                }
                                if qm.q_idx + 1 < qm.question.questions.len() {
                                    qm.q_idx += 1;
                                    qm.cursor = 0;
                                } else {
                                    let qid = qm.question.id.clone();
                                    let answers = qm.selected.clone();
                                    state.question_modal = None;
                                    let _ = tx_out.send(ClientFrame::AnswerQuestion {
                                        session_id: current_session.clone(),
                                        question_id: qid,
                                        answers,
                                        custom_text: None,
                                    });
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }

                    // Context modal handling
                    if state.context_modal.is_some() {
                        if matches!(key.code, KeyCode::Esc | KeyCode::Char('q')) {
                            state.context_modal = None;
                        }
                        continue;
                    }

                    // Diff modal handling
                    if let Some(ref mut dm) = state.diff_modal {
                        match key.code {
                            KeyCode::Esc | KeyCode::Char('q') => state.diff_modal = None,
                            KeyCode::Up => dm.scroll = dm.scroll.saturating_sub(2),
                            KeyCode::Down => dm.scroll = dm.scroll.saturating_add(2),
                            KeyCode::PageUp => dm.scroll = dm.scroll.saturating_sub(15),
                            KeyCode::PageDown => dm.scroll = dm.scroll.saturating_add(15),
                            _ => {}
                        }
                        continue;
                    }

                    // Tasks & Agents Manager modal handling
                    if let Some(ref mut tm) = state.tasks_modal {
                        let total_items = state.subagents.len() + state.background_tasks.len();
                        match key.code {
                            KeyCode::Esc | KeyCode::Char('q') => state.tasks_modal = None,
                            KeyCode::Up => tm.cursor = tm.cursor.saturating_sub(1),
                            KeyCode::Down => {
                                if tm.cursor + 1 < total_items {
                                    tm.cursor += 1;
                                }
                            }
                            KeyCode::Char('k') | KeyCode::Char('K') => {
                                let idx = tm.cursor;
                                if idx < state.subagents.len() {
                                    let sub_id = state.subagents[idx].id.clone();
                                    let _ = tx_out.send(ClientFrame::KillTask {
                                        session_id: current_session.clone(),
                                        kind: "subagent".to_string(),
                                        id: sub_id,
                                    });
                                } else if idx - state.subagents.len() < state.background_tasks.len() {
                                    let job_id = state.background_tasks[idx - state.subagents.len()].id.clone();
                                    let _ = tx_out.send(ClientFrame::KillTask {
                                        session_id: current_session.clone(),
                                        kind: "job".to_string(),
                                        id: job_id,
                                    });
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }

                    // `/resume` Session Picker modal handling
                    if let Some(ref mut picker) = state.picker {
                        let filtered_ids: Vec<String> = picker
                            .filtered()
                            .into_iter()
                            .map(|s| s.id.clone())
                            .collect();
                        match key.code {
                            KeyCode::Esc => state.picker = None,
                            KeyCode::Up => picker.selected = picker.selected.saturating_sub(1),
                            KeyCode::Down => {
                                if picker.selected + 1 < filtered_ids.len() {
                                    picker.selected += 1;
                                }
                            }
                            KeyCode::Backspace => {
                                picker.filter.pop();
                                picker.selected = 0;
                            }
                            KeyCode::Char('n') | KeyCode::Char('N') if picker.filter.is_empty() => {
                                state.picker = None;
                                let _ = tx_out.send(ClientFrame::CreateSession {
                                    title: None,
                                    cwd: Some(cwd.clone()),
                                    model: None,
                                    channel: Some(ChannelKind::Tui),
                                });
                            }
                            KeyCode::Enter => {
                                if let Some(target_id) = filtered_ids.get(picker.selected).cloned() {
                                    current_session = target_id.clone();
                                    state.picker = None;
                                    let _ = tx_out.send(ClientFrame::Subscribe {
                                        session_id: target_id,
                                    });
                                }
                            }
                            KeyCode::Char(c) => {
                                picker.filter.push(c);
                                picker.selected = 0;
                            }
                            _ => {}
                        }
                        continue;
                    }

                    // Main composer & Agy global/prompt shortcuts
                    let slash_matches = matching_slash_hints(&state.input);
                    match (key.code, key.modifiers) {
                        (KeyCode::Esc, _) => {
                            if state.running {
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::Abort,
                                    channel: ChannelKind::Tui,
                                });
                            } else if !state.input.is_empty() {
                                state.clear_input();
                            } else if state
                                .last_esc
                                .is_some_and(|t| t.elapsed() < Duration::from_millis(600))
                            {
                                state.last_esc = None;
                                open_picker_next = true;
                                let _ = tx_out.send(ClientFrame::ListSessions);
                            } else {
                                state.last_esc = Some(Instant::now());
                            }
                        }
                        (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                            if state.input.is_empty() {
                                break;
                            } else {
                                state.delete_char_at_cursor();
                            }
                        }
                        (KeyCode::Char('l'), KeyModifiers::CONTROL) => {
                            let _ = terminal.clear();
                        }
                        (KeyCode::Char('r'), KeyModifiers::CONTROL)
                        | (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
                            state.show_reasoning = !state.show_reasoning;
                        }
                        (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
                            state.show_tasks_panel = !state.show_tasks_panel;
                        }
                        (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
                            open_picker_next = true;
                            let _ = tx_out.send(ClientFrame::ListSessions);
                        }
                        (KeyCode::Char('n'), KeyModifiers::CONTROL) => {
                            let _ = tx_out.send(ClientFrame::CreateSession {
                                title: None,
                                cwd: Some(cwd.clone()),
                                model: None,
                                channel: Some(ChannelKind::Tui),
                            });
                        }
                        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
                            let _ = tx_out.send(ClientFrame::Command {
                                session_id: current_session.clone(),
                                command: ControlCommand::Abort,
                                channel: ChannelKind::Tui,
                            });
                        }
                        (KeyCode::Char('a'), KeyModifiers::CONTROL) | (KeyCode::Home, _) => {
                            state.cursor = 0;
                        }
                        (KeyCode::Char('e'), KeyModifiers::CONTROL) | (KeyCode::End, _) => {
                            state.cursor = state.input.chars().count();
                        }
                        (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                            let byte_idx = char_to_byte_idx(&state.input, state.cursor);
                            state.input.replace_range(..byte_idx, "");
                            state.cursor = 0;
                        }
                        (KeyCode::Char('w'), KeyModifiers::CONTROL) => {
                            state.delete_prev_word();
                        }
                        (KeyCode::Left, _) => {
                            state.cursor = state.cursor.saturating_sub(1);
                        }
                        (KeyCode::Right, _) => {
                            let max_c = state.input.chars().count();
                            if state.cursor < max_c {
                                state.cursor += 1;
                            }
                        }
                        (KeyCode::BackTab, _) => {
                            if !current_session.is_empty() {
                                let next_mode = match state.session.as_ref().map(|s| s.mode) {
                                    Some(SessionMode::Plan) => SessionMode::Build,
                                    _ => SessionMode::Plan,
                                };
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode { mode: next_mode },
                                    channel: ChannelKind::Tui,
                                });
                            }
                        }
                        (KeyCode::Tab, KeyModifiers::NONE) => {
                            if !slash_matches.is_empty() {
                                if let Some((cmd, _)) = slash_matches.get(state.slash_idx) {
                                    let needs_arg = matches!(
                                        *cmd,
                                        "/resume" | "/plan" | "/mode" | "/cwd" | "/model" | "/rename" | "/route" | "/btw" | "/rewind"
                                    );
                                    state.set_input(if needs_arg {
                                        format!("{cmd} ")
                                    } else {
                                        (*cmd).to_string()
                                    });
                                }
                            } else if !current_session.is_empty() {
                                let next_mode = match state.session.as_ref().map(|s| s.mode) {
                                    Some(SessionMode::Plan) => SessionMode::Build,
                                    _ => SessionMode::Plan,
                                };
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode { mode: next_mode },
                                    channel: ChannelKind::Tui,
                                });
                            }
                        }
                        (KeyCode::Up, _) => {
                            if !slash_matches.is_empty() {
                                state.slash_idx = state.slash_idx.saturating_sub(1);
                            } else if !state.history.is_empty() {
                                let next_idx = match state.history_idx {
                                    None => state.history.len() - 1,
                                    Some(i) => i.saturating_sub(1),
                                };
                                state.history_idx = Some(next_idx);
                                state.set_input(state.history[next_idx].clone());
                            }
                        }
                        (KeyCode::Down, _) => {
                            if !slash_matches.is_empty() {
                                if state.slash_idx + 1 < slash_matches.len() {
                                    state.slash_idx += 1;
                                }
                            } else if let Some(idx) = state.history_idx {
                                if idx + 1 < state.history.len() {
                                    let next_idx = idx + 1;
                                    state.history_idx = Some(next_idx);
                                    state.set_input(state.history[next_idx].clone());
                                } else {
                                    state.clear_input();
                                }
                            }
                        }
                        (KeyCode::PageUp, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_add(6);
                        }
                        (KeyCode::PageDown, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_sub(6);
                        }
                        (KeyCode::Backspace, _) => {
                            state.backspace_char();
                        }
                        (KeyCode::Delete, _) => {
                            state.delete_char_at_cursor();
                        }
                        (KeyCode::Enter, KeyModifiers::SHIFT)
                        | (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
                            state.insert_char('\n');
                        }
                        (KeyCode::Enter, _) => {
                            let msg = state.input.trim().to_string();
                            state.clear_input();
                            if msg.is_empty() {
                                continue;
                            }
                            if state.history.last().is_none_or(|h| h != &msg) {
                                state.history.push(msg.clone());
                            }
                            if msg == "/quit" || msg == "/exit" {
                                break;
                            }
                            if msg == "/help" {
                                let help_text = SLASH_HINTS
                                    .iter()
                                    .map(|(k, v)| format!("{k:16} {v}"))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                state.push(
                                    EntryKind::Notice {
                                        level: "info".into(),
                                    },
                                    format!(
                                        "{help_text}\n\nShortcuts: Shift+Tab mode • Ctrl+S /resume picker • Ctrl+N clean session • Ctrl+O reasoning • Ctrl+T tasks • Ctrl+L clear view • Esc/Ctrl+X abort • Double Ctrl+C / Ctrl+D exit"
                                    ),
                                );
                                continue;
                            }
                            if msg == "/resume" || msg == "/sessions" {
                                open_picker_next = true;
                                let _ = tx_out.send(ClientFrame::ListSessions);
                                continue;
                            }
                            if msg == "/tasks" || msg == "/agents" {
                                if !current_session.is_empty() {
                                    let _ = tx_out.send(ClientFrame::ListTasks {
                                        session_id: current_session.clone(),
                                    });
                                }
                                continue;
                            }
                            if msg == "/diff" {
                                let active_cwd = state
                                    .session
                                    .as_ref()
                                    .map(|s| s.cwd.as_str())
                                    .unwrap_or(cwd.as_str());
                                let diff_txt = collect_workspace_diff(active_cwd);
                                state.diff_modal = Some(DiffModalState {
                                    diff_text: diff_txt,
                                    scroll: 0,
                                });
                                continue;
                            }
                            if msg == "/context" || msg == "/status" {
                                state.context_modal = Some(ContextModalState);
                                let _ = tx_out.send(ClientFrame::Status);
                                continue;
                            }
                            if msg == "/copy" {
                                if let Some(last) = state.last_assistant_text() {
                                    let msg_out = match copy_to_clipboard(last) {
                                        Ok(tool) => format!("Copied latest response ({} chars) via {tool}", last.len()),
                                        Err(err) => format!("Clipboard unavailable: {err:#}"),
                                    };
                                    state.push(
                                        EntryKind::Notice {
                                            level: "info".into(),
                                        },
                                        msg_out,
                                    );
                                } else {
                                    state.push(
                                        EntryKind::Notice {
                                            level: "warn".into(),
                                        },
                                        "No assistant response yet to copy.",
                                    );
                                }
                                continue;
                            }
                            if let Some(btw_q) = msg.strip_prefix("/btw ") {
                                let q = btw_q.trim();
                                if !q.is_empty() && !current_session.is_empty() {
                                    let _ = tx_out.send(ClientFrame::Btw {
                                        session_id: current_session.clone(),
                                        prompt: q.to_string(),
                                    });
                                }
                                continue;
                            }
                            if let Some(plan_rest) = msg.strip_prefix("/plan") {
                                let trimmed_task = plan_rest.trim();
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: ControlCommand::SetMode {
                                        mode: SessionMode::Plan,
                                    },
                                    channel: ChannelKind::Tui,
                                });
                                if !trimmed_task.is_empty() && !current_session.is_empty() {
                                    let active_cwd = state
                                        .session
                                        .as_ref()
                                        .map(|s| s.cwd.clone())
                                        .unwrap_or_else(|| cwd.clone());
                                    let (clean_msg, images) =
                                        extract_at_images(trimmed_task, Path::new(&active_cwd));
                                    let _ = tx_out.send(ClientFrame::SendMessage {
                                        session_id: current_session.clone(),
                                        text: clean_msg,
                                        images,
                                        channel: ChannelKind::Tui,
                                        cwd: Some(active_cwd),
                                    });
                                }
                                continue;
                            }
                            if let Some(cmd) = parse_tui_command(&msg, &mut current_session) {
                                let _ = tx_out.send(ClientFrame::Command {
                                    session_id: current_session.clone(),
                                    command: cmd,
                                    channel: ChannelKind::Tui,
                                });
                                continue;
                            }
                            if current_session.is_empty() {
                                state.push(
                                    EntryKind::Notice {
                                        level: "warn".into(),
                                    },
                                    "Connecting session... try again in a moment.",
                                );
                                continue;
                            }
                            state.scroll_from_bottom = 0;
                            let active_cwd = state
                                .session
                                .as_ref()
                                .map(|s| s.cwd.clone())
                                .unwrap_or_else(|| cwd.clone());
                            let (clean_msg, images) =
                                extract_at_images(&msg, Path::new(&active_cwd));
                            let _ = tx_out.send(ClientFrame::SendMessage {
                                session_id: current_session.clone(),
                                text: clean_msg,
                                images,
                                channel: ChannelKind::Tui,
                                cwd: Some(active_cwd),
                            });
                        }
                        (KeyCode::Char(c), mods) if !mods.contains(KeyModifiers::CONTROL) => {
                            state.insert_char(c);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
}

fn matching_slash_hints(input: &str) -> Vec<(&'static str, &'static str)> {
    if !input.starts_with('/') || input.contains(' ') || input.contains('\n') {
        return Vec::new();
    }
    SLASH_HINTS
        .iter()
        .copied()
        .filter(|(c, _)| c.starts_with(input))
        .take(7)
        .collect()
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

fn collect_workspace_diff(cwd: &str) -> String {
    let status = StdCommand::new("git")
        .args(["status", "--short"])
        .current_dir(cwd)
        .output();
    let diff = StdCommand::new("git")
        .args(["diff", "--no-color"])
        .current_dir(cwd)
        .output();
    let mut out = String::new();
    if let Ok(s) = status {
        let txt = String::from_utf8_lossy(&s.stdout).trim().to_string();
        if !txt.is_empty() {
            out.push_str("=== git status ===\n");
            out.push_str(&txt);
            out.push_str("\n\n");
        }
    }
    if let Ok(d) = diff {
        let txt = String::from_utf8_lossy(&d.stdout).trim().to_string();
        if !txt.is_empty() {
            out.push_str(&txt);
        }
    }
    if out.trim().is_empty() {
        "No modified tracked or untracked changes in workspace.".to_string()
    } else {
        out
    }
}

fn copy_to_clipboard(text: &str) -> anyhow::Result<&'static str> {
    for (bin, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("xsel", &["-b"][..]),
    ] {
        if let Ok(mut child) = StdCommand::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|st| st.success()) {
                return Ok(bin);
            }
        }
    }
    bail!("neither wl-copy, xclip, nor xsel succeeded")
}

fn extract_at_images(input: &str, cwd: &Path) -> (String, Vec<ImageAttachment>) {
    let mut images = Vec::new();
    let mut kept_tokens = Vec::new();
    for tok in input.split_whitespace() {
        if let Some(raw_path) = tok.strip_prefix('@') {
            let expanded = if let Some(rest) = raw_path.strip_prefix("~/") {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(rest))
                    .unwrap_or_else(|| std::path::PathBuf::from(raw_path))
            } else {
                let p = Path::new(raw_path);
                if p.is_absolute() {
                    p.to_path_buf()
                } else {
                    cwd.join(p)
                }
            };
            if expanded.is_file() {
                let ext = expanded
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if let Some(mime) = match ext.as_str() {
                    "png" => Some("image/png"),
                    "jpg" | "jpeg" => Some("image/jpeg"),
                    "webp" => Some("image/webp"),
                    "gif" => Some("image/gif"),
                    _ => None,
                } {
                    images.push(ImageAttachment {
                        source: expanded.display().to_string(),
                        mime: mime.to_string(),
                        caption: None,
                        name: expanded.file_name().and_then(|s| s.to_str()).map(str::to_string),
                        size: std::fs::metadata(&expanded).ok().map(|m| m.len()),
                    });
                    continue;
                }
            }
        }
        kept_tokens.push(tok);
    }
    let clean = if kept_tokens.is_empty() && !images.is_empty() {
        "Inspect the attached image.".to_string()
    } else {
        input.to_string()
    };
    (clean, images)
}

fn parse_tui_command(text: &str, current_session: &mut String) -> Option<ControlCommand> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");
    match cmd.as_str() {
        "/resume" | "/switch" | "/session" | "/attach" | "/bind" if !arg.is_empty() => {
            *current_session = arg.to_string();
            Some(ControlCommand::SwitchSession {
                session_id: arg.to_string(),
            })
        }
        "/new" | "/clear" => {
            let sid = if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            };
            if let Some(ref s) = sid {
                *current_session = s.clone();
            }
            Some(ControlCommand::NewSession {
                session_id: sid,
                cwd: None,
            })
        }
        "/rewind" | "/undo" => {
            let turns = arg.parse::<usize>().unwrap_or(1).max(1);
            Some(ControlCommand::Rewind { turns })
        }
        "/cwd" if !arg.is_empty() => Some(ControlCommand::SetCwd {
            cwd: arg.to_string(),
        }),
        "/model" if !arg.is_empty() => Some(ControlCommand::SetModel {
            model: arg.to_string(),
        }),
        "/mode" => {
            let mode = match arg.to_lowercase().as_str() {
                "plan" | "readonly" | "ro" => SessionMode::Plan,
                "build" | "auto" | "rw" | "edit" => SessionMode::Build,
                _ => return None,
            };
            Some(ControlCommand::SetMode { mode })
        }
        "/rename" | "/title" if !arg.is_empty() => Some(ControlCommand::RenameSession {
            title: arg.to_string(),
        }),
        "/route" => {
            let route = match arg.to_lowercase().as_str() {
                "all" => RouteTarget::All,
                "origin" => RouteTarget::OriginPlusTui,
                "tui" | "mute" => RouteTarget::TuiOnly,
                "telegram" | "tg" => RouteTarget::Channels {
                    channels: vec![ChannelKind::Telegram, ChannelKind::Tui],
                },
                "discord" | "dc" => RouteTarget::Channels {
                    channels: vec![ChannelKind::Discord, ChannelKind::Tui],
                },
                "whatsapp" | "wa" => RouteTarget::Channels {
                    channels: vec![ChannelKind::WhatsApp, ChannelKind::Tui],
                },
                _ => return None,
            };
            Some(ControlCommand::SetRoute { route })
        }
        "/abort" | "/stop" => Some(ControlCommand::Abort),
        "/compact" => Some(ControlCommand::Compact),
        "/mcp" => Some(kaede_agentd::channels::parse_mcp_command(arg)),
        "/index" | "/codebase" => Some(ControlCommand::CodebaseIndex {
            path: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
        }),
        _ => None,
    }
}

fn render_ui(f: &mut ratatui::Frame, state: &TuiState, active_session: &str) {
    let area = f.area();
    let slash_matches = if state.picker.is_none()
        && state.question_modal.is_none()
        && state.diff_modal.is_none()
        && state.tasks_modal.is_none()
    {
        matching_slash_hints(&state.input)
    } else {
        Vec::new()
    };

    let input_lines = state.input.lines().count().clamp(1, 5) as u16;
    let composer_h = input_lines + 2;
    let show_active_strip = !state.steps.is_empty()
        || !state.subagents.is_empty()
        || !state.background_tasks.is_empty();

    let mut root_constraints = vec![Constraint::Length(2), Constraint::Min(6)];
    if !slash_matches.is_empty() {
        root_constraints.push(Constraint::Length((slash_matches.len() + 2) as u16));
    }
    root_constraints.push(Constraint::Length(composer_h));
    root_constraints.push(Constraint::Length(1));

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints(root_constraints)
        .split(area);

    render_header(f, root[0], state, active_session);

    let body_area = root[1];
    let show_side_panel = state.show_tasks_panel && (show_active_strip || body_area.width >= 104);

    if show_side_panel && body_area.width >= 96 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(54), Constraint::Length(38)])
            .split(body_area);
        render_feed(f, cols[0], state);
        render_tasks_panel(f, cols[1], state);
    } else if show_side_panel && show_active_strip {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(8), Constraint::Min(5)])
            .split(body_area);
        render_tasks_panel(f, rows[0], state);
        render_feed(f, rows[1], state);
    } else {
        render_feed(f, body_area, state);
    }

    let mut next_slot = 2usize;
    if !slash_matches.is_empty() {
        let items: Vec<ListItem> = slash_matches
            .iter()
            .enumerate()
            .map(|(idx, (cmd, desc))| {
                let is_sel = idx == state.slash_idx;
                let cmd_style = if is_sel {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!(" {cmd:<14} "), cmd_style),
                    Span::styled(format!(" {desc}"), Style::default().fg(Color::Gray)),
                ]))
            })
            .collect();
        let popup = List::new(items).block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(" Commands (↑/↓ select • Tab complete) "),
        );
        f.render_widget(popup, root[next_slot]);
        next_slot += 1;
    }

    render_composer(f, root[next_slot], state);
    next_slot += 1;
    render_bottom_statusline(f, root[next_slot], state);

    if state.context_modal.is_some() {
        render_context_modal(f, area, state);
    }
    if let Some(ref picker) = state.picker {
        render_session_picker(f, area, picker, active_session);
    }
    if let Some(ref dm) = state.diff_modal {
        render_diff_modal(f, area, dm);
    }
    if let Some(ref tm) = state.tasks_modal {
        render_tasks_modal(f, area, state, tm);
    }
    if let Some(ref qm) = state.question_modal {
        render_question_modal(f, area, qm);
    }
}

fn render_header(f: &mut ratatui::Frame, area: Rect, state: &TuiState, active_session: &str) {
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let (mode_label, mode_color, cwd, model, title) = if let Some(ref s) = state.session {
        let m = match s.mode {
            SessionMode::Plan => ("Plan", Color::Magenta),
            SessionMode::Build => ("Build", Color::Cyan),
        };
        (
            m.0,
            m.1,
            s.cwd.as_str(),
            s.model.as_str(),
            s.title.as_str(),
        )
    } else {
        ("Build", Color::Cyan, ".", "...", "")
    };

    let status_span = if state.running {
        let what = state
            .active_tool
            .as_deref()
            .map(|t| format!("{spin} {}", short_tool_name(t)))
            .unwrap_or_else(|| format!("{spin} thinking"));
        Span::styled(
            what,
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled("● ready", Style::default().fg(Color::Green))
    };

    let dir_short = Path::new(cwd)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(cwd);

    let session_label = if !title.is_empty() && !title.ends_with(&format!("({active_session})")) {
        if active_session.is_empty() {
            title.to_string()
        } else {
            format!("{title} ({active_session})")
        }
    } else if !active_session.is_empty() {
        active_session.to_string()
    } else {
        "session".to_string()
    };

    let mut spans = vec![
        Span::styled(
            " ✦ Kaede ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            dir_short,
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(model, Style::default().fg(Color::Gray)),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("[{mode_label}]"),
            Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        status_span,
    ];
    if !session_label.is_empty() && session_label != dir_short {
        spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        spans.push(Span::styled(
            session_label,
            Style::default().fg(Color::LightCyan),
        ));
    }

    let hdr = Paragraph::new(Line::from(spans)).block(
        Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(hdr, area);
}

fn render_feed(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];

    if state.entries.is_empty() && state.live_text.is_empty() && state.live_reasoning.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  ✦ ", Style::default().fg(Color::Cyan)),
            Span::styled(
                "Clean session ready.",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "  /resume sessions & tasks · /diff review · /context window · /help",
                Style::default().fg(Color::DarkGray),
            ),
        ]));
    }

    let mut i = 0usize;
    let total_entries = state.entries.len();
    while i < total_entries {
        let entry = &state.entries[i];
        match &entry.kind {
            EntryKind::User { channel, images } => {
                lines.push(Line::from(""));
                let img_badge = if *images > 0 {
                    format!(" [+{images} img]")
                } else {
                    String::new()
                };
                let (pill_label, pill_bg, msg_fg) = match channel {
                    ChannelKind::Telegram => (" TG ", Color::Rgb(24, 118, 180), Color::LightCyan),
                    ChannelKind::Discord => (" DC ", Color::Rgb(88, 101, 242), Color::LightBlue),
                    ChannelKind::WhatsApp => (" WA ", Color::Rgb(24, 138, 72), Color::LightGreen),
                    ChannelKind::Cron => (" CRON ", Color::Rgb(120, 72, 150), Color::LightMagenta),
                    ChannelKind::System | ChannelKind::Subagent => {
                        (" SYS ", Color::Rgb(95, 70, 40), Color::Yellow)
                    }
                    ChannelKind::Tui | ChannelKind::Cli => {
                        (" YOU ", Color::Rgb(42, 48, 60), Color::White)
                    }
                };
                let mut header = vec![
                    Span::styled(
                        pill_label,
                        Style::default()
                            .fg(Color::White)
                            .bg(pill_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(" "),
                ];
                if !img_badge.is_empty() {
                    header.push(Span::styled(img_badge, Style::default().fg(Color::Magenta)));
                    header.push(Span::raw(" "));
                }
                header.push(Span::styled(
                    entry.body.clone(),
                    Style::default()
                        .fg(msg_fg)
                        .add_modifier(Modifier::BOLD),
                ));
                lines.push(Line::from(header));
                i += 1;
            }
            EntryKind::Assistant => {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "◆ Kaede",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.extend(render_markdown(&entry.body));
                i += 1;
            }
            EntryKind::Btw { question } => {
                lines.push(Line::from(""));
                lines.push(Line::from(vec![
                    Span::styled(
                        "  💬 /btw ",
                        Style::default()
                            .fg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(question.clone(), Style::default().fg(Color::Gray)),
                ]));
                lines.extend(render_markdown(&entry.body));
                i += 1;
            }
            EntryKind::Notice { level } => {
                let col = match level.as_str() {
                    "error" => Color::Red,
                    "warn" => Color::Yellow,
                    _ => Color::LightBlue,
                };
                for l in entry.body.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("  • ", Style::default().fg(col)),
                        Span::styled(l.to_string(), Style::default().fg(col)),
                    ]));
                }
                i += 1;
            }
            // Trajectory entries: Preflight, ToolStart, ToolResult, Reasoning, Usage
            EntryKind::Preflight
            | EntryKind::ToolStart { .. }
            | EntryKind::ToolResult { .. }
            | EntryKind::Reasoning
            | EntryKind::Usage => {
                let start = i;
                while i < total_entries
                    && matches!(
                        state.entries[i].kind,
                        EntryKind::Preflight
                            | EntryKind::ToolStart { .. }
                            | EntryKind::ToolResult { .. }
                            | EntryKind::Reasoning
                            | EntryKind::Usage
                    )
                {
                    i += 1;
                }
                let slice = &state.entries[start..i];
                let is_live_tail = state.running && i == total_entries;
                if state.show_reasoning {
                    render_expanded_trajectory(&mut lines, slice);
                } else {
                    render_compressed_trajectory(&mut lines, slice, &state.steps, is_live_tail, spin);
                }
            }
        }
    }

    if state.running && !state.live_reasoning.is_empty() && state.show_reasoning {
        for l in state.live_reasoning.lines() {
            lines.push(Line::from(vec![
                Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                Span::styled(
                    l.to_string(),
                    Style::default()
                        .fg(Color::DarkGray)
                        .add_modifier(Modifier::ITALIC),
                ),
            ]));
        }
    }

    if !state.live_text.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!("{spin} Kaede"),
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
        lines.extend(render_markdown(&format!("{} ▉", state.live_text)));
    } else if state.running && state.active_tool.is_none() {
        let thinking_label = if !state.live_reasoning.is_empty() {
            format!("  {spin} Thinking (Ctrl+O to view)...")
        } else {
            format!("  {spin} Working...")
        };
        lines.push(Line::from(Span::styled(
            thinking_label,
            Style::default().fg(Color::Yellow),
        )));
    }

    let inner_height = area.height.saturating_sub(2);
    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let wrapped_lines: usize = lines
        .iter()
        .map(|l| l.width().div_ceil(inner_width).max(1))
        .sum();
    let scroll_y = (wrapped_lines as u16)
        .saturating_sub(inner_height)
        .saturating_sub(state.scroll_from_bottom);

    let feed = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray)),
        );
    f.render_widget(feed, area);
}

fn render_tasks_panel(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];

    if !state.steps.is_empty() {
        let total = state.steps.len();
        let done = state
            .steps
            .iter()
            .filter(|s| matches!(s.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        let pct = (done * 100) / total.max(1);
        let bar_w = area.width.saturating_sub(14).clamp(6, 22) as usize;
        let filled = (done * bar_w) / total.max(1);
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(bar_w - filled));

        lines.push(Line::from(vec![
            Span::styled("[", Style::default().fg(Color::DarkGray)),
            Span::styled(bar, Style::default().fg(Color::Cyan)),
            Span::styled(
                format!("] {done}/{total} ({pct}%)"),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(""));

        for st in &state.steps {
            let (icon, col, txt_style) = match st.status {
                StepStatus::Done => (
                    "✓".to_string(),
                    Color::Green,
                    Style::default().fg(Color::Gray),
                ),
                StepStatus::InProgress => (
                    spin.to_string(),
                    Color::Yellow,
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
                StepStatus::Pending => (
                    "○".to_string(),
                    Color::DarkGray,
                    Style::default().fg(Color::DarkGray),
                ),
                StepStatus::Skipped => (
                    "–".to_string(),
                    Color::DarkGray,
                    Style::default().fg(Color::DarkGray),
                ),
                StepStatus::Failed => (
                    "✗".to_string(),
                    Color::Red,
                    Style::default().fg(Color::Red),
                ),
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!(" {icon} "),
                    Style::default().fg(col).add_modifier(Modifier::BOLD),
                ),
                Span::styled(st.title.clone(), txt_style),
            ]));
        }
    }

    if !state.subagents.is_empty() {
        if !lines.is_empty() {
            lines.push(Line::from(""));
        }
        lines.push(Line::from(Span::styled(
            "Subagents",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));
        for sub in state.subagents.iter().take(6) {
            let (sym, col) = match sub.status {
                SubagentStatus::Running => (spin, Color::Yellow),
                SubagentStatus::Waiting | SubagentStatus::Completed => ("✓", Color::Green),
                SubagentStatus::Failed | SubagentStatus::Killed => ("✗", Color::Red),
            };
            let wt = if sub.workspace == "worktree" {
                " [wt]"
            } else {
                ""
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {sym} "), Style::default().fg(col)),
                Span::styled(sub.role.clone(), Style::default().fg(Color::White)),
                Span::styled(
                    format!(" ({}){wt}", sub.type_name),
                    Style::default().fg(Color::DarkGray),
                ),
            ]));
        }
    }

    if !state.background_tasks.is_empty() {
        if !lines.is_empty() {
            lines.push(Line::from(""));
        }
        lines.push(Line::from(Span::styled(
            "Background Jobs",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));
        for job in state.background_tasks.iter().take(6) {
            let (sym, col, tag) = if job.running {
                (spin, Color::Yellow, format!("{}s", job.elapsed_secs))
            } else {
                let code = job.exit_code.unwrap_or(0);
                (
                    if code == 0 { "✓" } else { "✗" },
                    if code == 0 { Color::Green } else { Color::Red },
                    format!("exit={code}"),
                )
            };
            let cmd_preview: String = job.command.chars().take(24).collect();
            lines.push(Line::from(vec![
                Span::styled(format!(" {sym} "), Style::default().fg(col)),
                Span::styled(cmd_preview, Style::default().fg(Color::White)),
                Span::styled(format!(" ({tag})"), Style::default().fg(Color::DarkGray)),
            ]));
        }
    }

    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "No active steps or background jobs.",
            Style::default().fg(Color::DarkGray),
        )));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "/tasks manager • /diff changes • /resume switch",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let panel = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(" Active Tasks & Progress "),
        );
    f.render_widget(panel, area);
}

fn render_composer(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let border_col = if state.running {
        Color::Yellow
    } else {
        Color::Cyan
    };

    let chars: Vec<char> = state.input.chars().collect();
    let cur = state.cursor.min(chars.len());
    let before: String = chars[..cur].iter().collect();
    let after: String = chars[cur..].iter().collect();

    let raw_lines: Vec<Line<'static>> = if state.input.is_empty() {
        vec![Line::from(vec![
            Span::styled(
                " › ",
                Style::default()
                    .fg(border_col)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("▏", Style::default().fg(border_col)),
            Span::styled(
                " Ask anything, /resume sessions, @file or @image.png...",
                Style::default().fg(Color::DarkGray),
            ),
        ])]
    } else {
        let joined = format!("{before}▏{after}");
        joined
            .split('\n')
            .enumerate()
            .map(|(i, segment)| {
                let prefix = if i == 0 { " › " } else { "   " };
                Line::from(vec![
                    Span::styled(
                        prefix,
                        Style::default()
                            .fg(border_col)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(segment.to_string()),
                ])
            })
            .collect()
    };

    let composer = Paragraph::new(raw_lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_col))
                .title(" Prompt (Shift+Tab mode • /resume • Ctrl+O reasoning • Ctrl+T tasks • /help) "),
        );
    f.render_widget(composer, area);
}

fn render_bottom_statusline(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let mut parts: Vec<Span<'static>> = vec![Span::raw(" ")];

    if state.running {
        let what = state
            .active_tool
            .as_deref()
            .map(|t| format!("{spin} {}", short_tool_name(t)))
            .unwrap_or_else(|| format!("{spin} WORKING"));
        parts.push(Span::styled(
            what,
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        ));
    } else {
        parts.push(Span::styled(
            "● READY",
            Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
        ));
    }

    if let Some(ref s) = state.session {
        let max_ctx = state.context_window_tokens.max(1);
        let cache_pct = s.usage.last_cache_hit_ratio() * 100.0;
        let is_legacy = s.usage.last_context_tokens == 0 && s.usage.total_prompt_tokens() > 0;

        parts.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        if is_legacy {
            parts.push(Span::styled(
                format!(
                    "prompt {} (cache {cache_pct:.1}%)",
                    format_tokens(s.usage.total_prompt_tokens())
                ),
                Style::default().fg(Color::LightCyan),
            ));
        } else {
            let active_ctx = s.usage.last_context_tokens;
            let ctx_pct = ((active_ctx as f64 / max_ctx as f64) * 100.0).clamp(0.0, 100.0);
            let filled = if active_ctx == 0 {
                0usize
            } else {
                ((active_ctx as f64 / max_ctx as f64) * 8.0).round().clamp(1.0, 8.0) as usize
            };
            let bar = format!("{}{}", "█".repeat(filled), "░".repeat(8 - filled));
            let cache_note = if s.usage.last_prompt_tokens > 0 {
                format!(
                    " · cache {cache_pct:.1}%={}",
                    format_tokens(s.usage.last_cache_read_tokens)
                )
            } else {
                String::new()
            };
            parts.push(Span::styled(
                format!(
                    "[{bar}] {}/{} ({ctx_pct:.1}%{cache_note})",
                    format_tokens(active_ctx),
                    format_tokens(max_ctx)
                ),
                Style::default().fg(if ctx_pct > 75.0 { Color::Yellow } else { Color::LightCyan }),
            ));
        }
    }

    if !state.steps.is_empty() {
        let done = state
            .steps
            .iter()
            .filter(|s| matches!(s.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        parts.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        parts.push(Span::styled(
            format!("steps {done}/{}", state.steps.len()),
            Style::default().fg(Color::Cyan),
        ));
    }
    let running_subs = state
        .subagents
        .iter()
        .filter(|s| s.status == SubagentStatus::Running)
        .count();
    if running_subs > 0 {
        parts.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        parts.push(Span::styled(
            format!("{running_subs} subagent"),
            Style::default().fg(Color::Yellow),
        ));
    }
    let running_jobs = state
        .background_tasks
        .iter()
        .filter(|j| j.running)
        .count();
    if running_jobs > 0 {
        parts.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        parts.push(Span::styled(
            format!("{running_jobs} bg"),
            Style::default().fg(Color::Green),
        ));
    }

    let traj_hint = if state.show_reasoning {
        "^O collapse"
    } else {
        "^O details"
    };
    parts.push(Span::styled(
        format!(" │ /context · {traj_hint} · ^T"),
        Style::default().fg(Color::DarkGray),
    ));

    f.render_widget(Paragraph::new(Line::from(parts)), area);
}

fn short_tool_name(name: &str) -> String {
    name.rsplit("__").next().unwrap_or(name).to_string()
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_bytes(b: usize) -> String {
    if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn format_tool_arg_brief(name: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(obj) = val.as_object()
    {
        for key in [
            "command",
            "path",
            "query",
            "pattern",
            "qualified_name",
            "url",
            "title",
            "tool",
            "server",
            "kind",
            "text",
        ] {
            if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                let single: String = v.split_whitespace().collect::<Vec<_>>().join(" ");
                let clipped: String = single.chars().take(180).collect();
                if !clipped.is_empty() {
                    return clipped;
                }
            }
        }
        if name == "update_steps"
            && let Some(n) = obj.get("steps").and_then(|v| v.as_array()).map(|a| a.len())
        {
            return format!("{n} steps");
        }
    }
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(64)
        .collect()
}

fn summarize_trajectory_counts(slice: &[UiEntry]) -> (usize, usize, Vec<(String, usize)>, bool) {
    let mut tool_counts: Vec<(String, usize)> = Vec::new();
    let mut completed_tools = 0usize;
    let mut started_tools = 0usize;
    let mut had_preflight = false;
    let mut failed = 0usize;

    for e in slice {
        match &e.kind {
            EntryKind::Preflight => had_preflight = true,
            EntryKind::ToolStart { name, .. } => {
                started_tools += 1;
                let short = short_tool_name(name);
                if let Some((_, c)) = tool_counts.iter_mut().find(|(k, _)| k == &short) {
                    *c += 1;
                } else {
                    tool_counts.push((short, 1));
                }
            }
            EntryKind::ToolResult { ok, .. } => {
                completed_tools += 1;
                if !*ok {
                    failed += 1;
                }
            }
            EntryKind::Reasoning | EntryKind::Usage | EntryKind::User { .. } | EntryKind::Assistant | EntryKind::Btw { .. } | EntryKind::Notice { .. } => {}
        }
    }
    let total = completed_tools.max(started_tools);
    (total, failed, tool_counts, had_preflight)
}

fn render_compressed_trajectory(
    lines: &mut Vec<Line<'static>>,
    slice: &[UiEntry],
    steps: &[StepItem],
    is_live_tail: bool,
    spin: &str,
) {
    let (total, failed, tool_counts, had_preflight) = summarize_trajectory_counts(slice);

    let mut summary_parts: Vec<String> = tool_counts
        .into_iter()
        .take(4)
        .map(|(k, c)| if c > 1 { format!("{k} ×{c}") } else { k })
        .collect();
    if had_preflight && summary_parts.len() < 4 {
        summary_parts.push("memory".to_string());
    }

    if is_live_tail {
        if let Some((idx, active_step)) = steps
            .iter()
            .enumerate()
            .find(|(_, s)| s.status == StepStatus::InProgress)
        {
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  ◐ Step {}/{}: ", idx + 1, steps.len()),
                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                ),
                Span::styled(active_step.title.clone(), Style::default().fg(Color::White)),
            ]));
        }
        // Show compact progress of completed calls + full current active command.
        let mut active_call: Option<(&str, &str)> = None;
        for e in slice.iter().rev() {
            match &e.kind {
                EntryKind::ToolResult { .. } => break,
                EntryKind::ToolStart { name, .. } => {
                    active_call = Some((name.as_str(), e.body.as_str()));
                    break;
                }
                _ => {}
            }
        }
        let done_count = slice
            .iter()
            .filter(|e| matches!(e.kind, EntryKind::ToolResult { .. }))
            .count();
        if done_count > 0 {
            let detail = if summary_parts.is_empty() {
                String::new()
            } else {
                format!(" ({})", summary_parts.join(", "))
            };
            lines.push(Line::from(Span::styled(
                format!("  ✓ {done_count} completed{detail}"),
                Style::default().fg(Color::DarkGray),
            )));
        }
        if let Some((name, arg)) = active_call {
            let short = short_tool_name(name);
            let arg_text = if arg.is_empty() {
                String::new()
            } else {
                format!("  {arg}")
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {spin} {short}"),
                    Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
                ),
                Span::styled(arg_text, Style::default().fg(Color::Gray)),
            ]));
        }
        return;
    }

    if total > 0 || had_preflight {
        let count_text = if total == 1 {
            "1 step".to_string()
        } else if total > 1 {
            format!("{total} steps")
        } else {
            "memory".to_string()
        };
        let detail = if summary_parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", summary_parts.join(", "))
        };
        let mut spans = vec![
            Span::styled("  ▸ ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{count_text}{detail}"),
                Style::default().fg(Color::Gray),
            ),
        ];
        if failed > 0 {
            spans.push(Span::styled(
                format!(" · {failed} failed"),
                Style::default().fg(Color::Red),
            ));
        }
        spans.push(Span::styled(
            "  [Ctrl+O]",
            Style::default().fg(Color::DarkGray),
        ));
        lines.push(Line::from(spans));
    }

    // Preserve file edit diffs concisely even when tool trajectory is compressed.
    for e in slice {
        if let EntryKind::ToolResult { name, diff: Some(d), .. } = &e.kind {
            lines.push(Line::from(Span::styled(
                format!("    ✎ {}", short_tool_name(name)),
                Style::default().fg(Color::Cyan),
            )));
            lines.extend(render_diff(d));
        }
    }
}

fn render_expanded_trajectory(lines: &mut Vec<Line<'static>>, slice: &[UiEntry]) {
    let mut i = 0usize;
    while i < slice.len() {
        let entry = &slice[i];
        match &entry.kind {
            EntryKind::Preflight => {
                lines.push(Line::from(vec![
                    Span::styled("  ◈ memory ", Style::default().fg(Color::Magenta)),
                    Span::styled(entry.body.clone(), Style::default().fg(Color::DarkGray)),
                ]));
            }
            EntryKind::ToolStart { name, call_id } => {
                let short = short_tool_name(name);
                // Check if next/subsequent entry is the paired ToolResult for this call.
                let paired = slice[i + 1..].iter().find(|e| {
                    matches!(
                        &e.kind,
                        EntryKind::ToolResult { call_id: cid, .. } if cid == call_id && !cid.is_empty()
                    )
                });
                if paired.is_none() {
                    lines.push(Line::from(vec![
                        Span::styled("  • ", Style::default().fg(Color::Yellow)),
                        Span::styled(short, Style::default().fg(Color::Yellow)),
                        Span::styled(format!("  {}", entry.body), Style::default().fg(Color::DarkGray)),
                    ]));
                }
            }
            EntryKind::ToolResult {
                name,
                call_id,
                ok,
                diff,
            } => {
                let short = short_tool_name(name);
                let arg_hint = slice[..i]
                    .iter()
                    .rev()
                    .find_map(|e| match &e.kind {
                        EntryKind::ToolStart { call_id: cid, .. }
                            if cid == call_id && !cid.is_empty() =>
                        {
                            Some(e.body.as_str())
                        }
                        _ => None,
                    })
                    .unwrap_or("");
                let (sym, col) = if *ok {
                    ("✓", Color::Green)
                } else {
                    ("✗", Color::Red)
                };
                let mut row = vec![
                    Span::styled(format!("  {sym} "), Style::default().fg(col).add_modifier(Modifier::BOLD)),
                    Span::styled(short, Style::default().fg(Color::Gray)),
                ];
                if !arg_hint.is_empty() {
                    row.push(Span::styled(format!("  {arg_hint}"), Style::default().fg(Color::DarkGray)));
                }
                row.push(Span::styled(format!("  ({})", entry.body), Style::default().fg(Color::DarkGray)));
                lines.push(Line::from(row));
                if let Some(d) = diff {
                    lines.extend(render_diff(d));
                }
            }
            EntryKind::Reasoning => {
                for l in entry.body.lines() {
                    lines.push(Line::from(vec![
                        Span::styled("  💭 ", Style::default().fg(Color::DarkGray)),
                        Span::styled(
                            l.to_string(),
                            Style::default()
                                .fg(Color::DarkGray)
                                .add_modifier(Modifier::ITALIC),
                        ),
                    ]));
                }
            }
            EntryKind::Usage => {
                lines.push(Line::from(Span::styled(
                    format!("  ↳ {}", entry.body),
                    Style::default().fg(Color::DarkGray),
                )));
            }
            _ => {}
        }
        i += 1;
    }
}

fn render_context_modal(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let popup_area = centered_rect(76, 62, area);
    f.render_widget(Clear, popup_area);

    let max_ctx = state.context_window_tokens.max(1);
    let mut lines = Vec::new();

    if let Some(ref s) = state.session {
        let is_legacy = s.usage.last_context_tokens == 0 && s.usage.total_prompt_tokens() > 0;
        let active_ctx = if is_legacy { 0 } else { s.usage.last_context_tokens };
        let free_ctx = max_ctx.saturating_sub(active_ctx);
        let pct = ((active_ctx as f64 / max_ctx as f64) * 100.0).clamp(0.0, 100.0);
        let filled_cells = if active_ctx == 0 {
            0usize
        } else {
            ((active_ctx as f64 / max_ctx as f64) * 50.0)
                .round()
                .clamp(1.0, 50.0) as usize
        };

        let ctx_header = if is_legacy {
            format!(
                "Context Window: await next turn ({} limit · legacy session billed {})",
                format_tokens(max_ctx),
                format_tokens(s.usage.total_prompt_tokens())
            )
        } else {
            format!(
                "Context Window: {} / {} ({pct:.1}%) · Free: {}",
                format_tokens(active_ctx),
                format_tokens(max_ctx),
                format_tokens(free_ctx)
            )
        };
        lines.push(Line::from(vec![Span::styled(
            ctx_header,
            Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
        )]));
        lines.push(Line::from(""));

        for row in 0..5 {
            let mut row_spans = vec![Span::raw("  ")];
            for col in 0..10 {
                let idx = row * 10 + col;
                if idx < filled_cells {
                    row_spans.push(Span::styled("◉ ", Style::default().fg(Color::Cyan)));
                } else {
                    row_spans.push(Span::styled("□ ", Style::default().fg(Color::DarkGray)));
                }
            }
            lines.push(Line::from(row_spans));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  Last step cache: ", Style::default().fg(Color::Gray)),
            Span::styled(
                format!(
                    "{:.1}% ({} / {})",
                    s.usage.last_cache_hit_ratio() * 100.0,
                    format_tokens(s.usage.last_cache_read_tokens),
                    format_tokens(s.usage.last_prompt_tokens)
                ),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::styled("  Session billed:  ", Style::default().fg(Color::Gray)),
            Span::raw(format!(
                "prompt={} (cached={} {:.1}% · new={}) · out={} · reasoning={}",
                format_tokens(s.usage.total_prompt_tokens()),
                format_tokens(s.usage.cache_read_tokens),
                s.usage.cache_hit_ratio() * 100.0,
                format_tokens(s.usage.input_tokens),
                format_tokens(s.usage.output_tokens),
                format_tokens(s.usage.reasoning_tokens),
            )),
        ]));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!(
                "  Session: {} · Model: {} · Mode: {} · Messages: {}",
                s.id,
                s.model,
                s.mode.as_str(),
                s.message_count
            ),
            Style::default().fg(Color::DarkGray),
        )));
        lines.push(Line::from(Span::styled(
            format!("  Workspace: {}", s.cwd),
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        lines.push(Line::from("  Connecting session..."));
    }

    let modal = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Context & Cache Telemetry (/context • q/Esc close) "),
        );
    f.render_widget(modal, popup_area);
}

fn render_session_picker(
    f: &mut ratatui::Frame,
    area: Rect,
    picker: &SessionPickerState,
    active_session: &str,
) {
    let popup_area = centered_rect(80, 68, area);
    f.render_widget(Clear, popup_area);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(4),
        ])
        .split(popup_area);

    let filter_box = Paragraph::new(Line::from(vec![
        Span::styled(" /resume filter › ", Style::default().fg(Color::Cyan)),
        Span::raw(picker.filter.as_str()),
        Span::styled("▏", Style::default().fg(Color::Cyan)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::Cyan))
            .title(" Resume Session — view messages & continue tasks (Enter resume • N new • Esc close) "),
    );
    f.render_widget(filter_box, rows[0]);

    let filtered = picker.filtered();
    let items: Vec<ListItem> = filtered
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let is_sel = idx == picker.selected;
            let active_mark = if s.id == active_session { "* " } else { "  " };
            let task_tag = if s.steps.is_empty() {
                "-".to_string()
            } else {
                let done = s
                    .steps
                    .iter()
                    .filter(|st| matches!(st.status, StepStatus::Done | StepStatus::Skipped))
                    .count();
                format!("{done}/{}", s.steps.len())
            };
            let style = if is_sel {
                Style::default()
                    .bg(Color::Rgb(35, 58, 74))
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            ListItem::new(Line::from(Span::styled(
                format!(
                    "{active_mark}{:<20} │ msgs={:<3} │ tasks={:<5} │ [{}] │ {}",
                    s.id,
                    s.message_count,
                    task_tag,
                    s.mode.as_str(),
                    s.title
                ),
                style,
            )))
        })
        .collect();

    let modal = List::new(items).block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray)),
    );
    f.render_widget(modal, rows[1]);

    let preview_lines = if let Some(sel) = filtered.get(picker.selected) {
        let task_line = if sel.steps.is_empty() {
            "Tasks: none — Enter loads current messages into this view.".to_string()
        } else {
            let summary: Vec<String> = sel
                .steps
                .iter()
                .take(4)
                .map(|st| format!("{} {}", st.status.symbol(), st.title))
                .collect();
            format!("Tasks: {}", summary.join(" · "))
        };
        vec![
            Line::from(Span::styled(
                format!("cwd: {}  (title: {})", sel.cwd, sel.title),
                Style::default().fg(Color::Gray),
            )),
            Line::from(Span::styled(task_line, Style::default().fg(Color::Yellow))),
        ]
    } else {
        vec![Line::from(Span::styled(
            "No matching sessions.",
            Style::default().fg(Color::DarkGray),
        ))]
    };
    let preview = Paragraph::new(preview_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::DarkGray))
            .title(" Selected Session "),
    );
    f.render_widget(preview, rows[2]);
}

fn render_diff_modal(f: &mut ratatui::Frame, area: Rect, dm: &DiffModalState) {
    let popup_area = centered_rect(86, 80, area);
    f.render_widget(Clear, popup_area);
    let lines = render_diff(&dm.diff_text);
    let view = Paragraph::new(lines)
        .scroll((dm.scroll, 0))
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Workspace Diff (/diff • ↑/↓ scroll • q/Esc close) "),
        );
    f.render_widget(view, popup_area);
}

fn render_tasks_modal(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    tm: &TasksModalState,
) {
    let popup_area = centered_rect(78, 66, area);
    f.render_widget(Clear, popup_area);
    let mut lines = Vec::new();
    lines.push(Line::from(Span::styled(
        "Checklist Steps",
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )));
    if state.steps.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (no active checklist)",
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        for st in &state.steps {
            lines.push(Line::from(format!("  {} {}", st.status.symbol(), st.title)));
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Subagents & Background Jobs (select & press K to kill)",
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )));
    let mut idx = 0usize;
    for sub in &state.subagents {
        let sel = idx == tm.cursor;
        let style = if sel {
            Style::default()
                .bg(Color::Rgb(35, 58, 74))
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "  [subagent] {} ({}) • {:?} • {} [{}]",
                sub.id, sub.role, sub.status, sub.workdir, sub.workspace
            ),
            style,
        )));
        idx += 1;
    }
    for job in &state.background_tasks {
        let sel = idx == tm.cursor;
        let style = if sel {
            Style::default()
                .bg(Color::Rgb(35, 58, 74))
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "  [job] {} • running={} ({}s) • {}",
                job.id, job.running, job.elapsed_secs, job.command
            ),
            style,
        )));
        idx += 1;
    }
    if idx == 0 {
        lines.push(Line::from(Span::styled(
            "  (none)",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let modal = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Cyan))
                .title(" Tasks & Subagents Manager (K kill • q/Esc close) "),
        );
    f.render_widget(modal, popup_area);
}

fn render_question_modal(f: &mut ratatui::Frame, area: Rect, qm: &QuestionModalState) {
    let popup_area = centered_rect(70, 55, area);
    f.render_widget(Clear, popup_area);

    let q = &qm.question.questions[qm.q_idx];
    let mut lines = Vec::new();
    if let Some(ref ctx) = qm.question.context
        && !ctx.trim().is_empty()
    {
        lines.push(Line::from(Span::styled(
            ctx.trim().to_string(),
            Style::default().fg(Color::White),
        )));
        lines.push(Line::from(""));
    }
    lines.extend([
        Line::from(Span::styled(
            format!(
                "{} ({}/{})",
                q.question,
                qm.q_idx + 1,
                qm.question.questions.len()
            ),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
    ]);

    for (idx, opt) in q.options.iter().enumerate() {
        let is_checked = qm.selected[qm.q_idx].contains(&idx);
        let is_cursor = idx == qm.cursor && !qm.custom_mode;
        let marker = if q.is_multi_select {
            if is_checked { "[✓]" } else { "[ ]" }
        } else if is_checked {
            "(●)"
        } else {
            "( )"
        };
        let style = if is_cursor {
            Style::default()
                .fg(Color::White)
                .bg(Color::Rgb(35, 58, 74))
                .add_modifier(Modifier::BOLD)
        } else if is_checked {
            Style::default().fg(Color::Green)
        } else {
            Style::default().fg(Color::Gray)
        };
        lines.push(Line::from(Span::styled(
            format!(" {marker} [{}] {opt}", idx + 1),
            style,
        )));
    }

    lines.push(Line::from(""));
    if qm.custom_mode {
        lines.push(Line::from(vec![
            Span::styled(" Custom answer › ", Style::default().fg(Color::Yellow)),
            Span::raw(qm.custom_text.clone()),
            Span::styled("▏", Style::default().fg(Color::Yellow)),
        ]));
    } else {
        lines.push(Line::from(Span::styled(
            " ↑/↓ move • 1-9/Space toggle • Tab custom answer • Enter submit",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let modal = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::Yellow))
                .title(" Agent Question "),
        );
    f.render_widget(modal, popup_area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_tokens_and_tool_briefs() {
        assert_eq!(format_tokens(436), "436");
        assert_eq!(format_tokens(17_500), "17.5k");
        assert_eq!(format_tokens(1_048_576), "1.0M");
        assert_eq!(
            format_tool_arg_brief("bash", r#"{"command":"git status -s"}"#),
            "git status -s"
        );
        assert_eq!(
            format_tool_arg_brief("read_file", r#"{"path":"src/main.rs","start_line":1}"#),
            "src/main.rs"
        );
    }

    #[test]
    fn compressed_trajectory_summarizes_calls_and_failures() {
        let entries = vec![
            UiEntry {
                kind: EntryKind::Preflight,
                body: "400 chars".into(),
            },
            UiEntry {
                kind: EntryKind::ToolStart {
                    name: "memory_recall".into(),
                    call_id: "1".into(),
                },
                body: "AniMaple".into(),
            },
            UiEntry {
                kind: EntryKind::ToolResult {
                    name: "memory_recall".into(),
                    call_id: "1".into(),
                    ok: true,
                    diff: None,
                },
                body: "2.8 KB".into(),
            },
            UiEntry {
                kind: EntryKind::ToolStart {
                    name: "bash".into(),
                    call_id: "2".into(),
                },
                body: "git log".into(),
            },
            UiEntry {
                kind: EntryKind::ToolResult {
                    name: "bash".into(),
                    call_id: "2".into(),
                    ok: false,
                    diff: None,
                },
                body: "err (10 B)".into(),
            },
        ];
        let (total, failed, counts, preflight) = summarize_trajectory_counts(&entries);
        assert_eq!(total, 2);
        assert_eq!(failed, 1);
        assert!(preflight);
        assert_eq!(counts.len(), 2);
    }
}
