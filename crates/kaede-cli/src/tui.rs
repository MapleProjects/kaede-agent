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
    ("/route", "all | origin | telegram | whatsapp | tui"),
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
}

enum EntryKind {
    User { channel: ChannelKind, images: usize },
    Preflight,
    ToolStart { name: String },
    ToolResult { name: String, ok: bool, diff: Option<String> },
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
    picker: Option<SessionPickerState>,
    diff_modal: Option<DiffModalState>,
    tasks_modal: Option<TasksModalState>,
    question_modal: Option<QuestionModalState>,
}

impl TuiState {
    fn new() -> Self {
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
                            if !m.reasoning.trim().is_empty() && self.show_reasoning {
                                self.push(EntryKind::Reasoning, m.reasoning);
                            }
                            if !m.content.trim().is_empty() {
                                self.push(EntryKind::Assistant, m.content);
                            } else if !m.tool_calls.is_empty() {
                                let names: Vec<String> = m
                                    .tool_calls
                                    .iter()
                                    .map(|t| t.name.clone())
                                    .collect();
                                self.push(
                                    EntryKind::ToolStart {
                                        name: names.join(", "),
                                    },
                                    "",
                                );
                            }
                        }
                        "tool" => {
                            let preview: String = m.content.chars().take(160).collect();
                            self.push(
                                EntryKind::ToolResult {
                                    name: m.tool_name.unwrap_or_else(|| "tool".into()),
                                    ok: !m.content.starts_with("Invalid")
                                        && !m.content.starts_with("Error"),
                                    diff: None,
                                },
                                format!("{} B • {}", m.content.len(), preview.replace('\n', " ")),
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
            ServerEvent::ToolStart { name, preview, .. } => {
                self.active_tool = Some(name.clone());
                self.push(EntryKind::ToolStart { name }, preview.replace('\n', " "));
            }
            ServerEvent::ToolResult {
                name,
                ok,
                bytes,
                diff,
                ..
            } => {
                self.active_tool = None;
                let mark = if ok { "ok" } else { "err" };
                self.push(
                    EntryKind::ToolResult { name, ok, diff },
                    format!("{mark} ({bytes} B)"),
                );
            }
            ServerEvent::TurnComplete {
                final_text, usage, ..
            } => {
                self.running = false;
                self.active_tool = None;
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if self.show_reasoning && !r.trim().is_empty() {
                    self.push(EntryKind::Reasoning, r);
                } else if !r.trim().is_empty() {
                    self.push(
                        EntryKind::Reasoning,
                        format!("{} chars (Ctrl+O to inspect reasoning)", r.len()),
                    );
                }
                if !final_text.trim().is_empty() {
                    self.push(EntryKind::Assistant, final_text);
                }
                self.push(
                    EntryKind::Usage,
                    format!(
                        "in={} cached={} ({:.1}%) out={} reason={}",
                        usage.input_tokens,
                        usage.cache_read_tokens,
                        usage.cache_hit_ratio() * 100.0,
                        usage.output_tokens,
                        usage.reasoning_tokens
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
) -> anyhow::Result<()> {
    let mut state = TuiState::new();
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
                                if let Some(ref s) = state.session {
                                    let total_ctx = s.usage.input_tokens + s.usage.cache_read_tokens;
                                    let done = s
                                        .steps
                                        .iter()
                                        .filter(|st| matches!(st.status, StepStatus::Done))
                                        .count();
                                    state.push(
                                        EntryKind::Notice {
                                            level: "info".into(),
                                        },
                                        format!(
                                            "Session {} ({}) | mode={} | model={} | cwd={}\nMessages: {} | Checklist: {}/{} | Cache hit: {:.1}% (in={} cached={} out={} reason={})",
                                            s.id,
                                            s.title,
                                            s.mode.as_str(),
                                            s.model,
                                            s.cwd,
                                            s.message_count,
                                            done,
                                            s.steps.len(),
                                            s.usage.cache_hit_ratio() * 100.0,
                                            total_ctx,
                                            s.usage.cache_read_tokens,
                                            s.usage.output_tokens,
                                            s.usage.reasoning_tokens
                                        ),
                                    );
                                }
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
                "telegram" => RouteTarget::Channels {
                    channels: vec![ChannelKind::Telegram, ChannelKind::Tui],
                },
                "whatsapp" => RouteTarget::Channels {
                    channels: vec![ChannelKind::WhatsApp, ChannelKind::Tui],
                },
                _ => return None,
            };
            Some(ControlCommand::SetRoute { route })
        }
        "/abort" | "/stop" => Some(ControlCommand::Abort),
        "/compact" => Some(ControlCommand::Compact),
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

    let mut root_constraints = vec![Constraint::Length(3), Constraint::Min(6)];
    if !slash_matches.is_empty() {
        root_constraints.push(Constraint::Length((slash_matches.len() + 2) as u16));
    }
    root_constraints.push(Constraint::Length(composer_h));
    if show_active_strip {
        root_constraints.push(Constraint::Length(1));
    }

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

    if show_active_strip {
        render_bottom_active_strip(f, root[next_slot], state);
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
    let (mode_label, mode_color, cwd, model, cache_pct, in_tok, out_tok) =
        if let Some(ref s) = state.session {
            let m = match s.mode {
                SessionMode::Plan => ("PLAN", Color::Magenta),
                SessionMode::Build => ("BUILD", Color::Cyan),
            };
            (
                m.0,
                m.1,
                s.cwd.as_str(),
                s.model.as_str(),
                s.usage.cache_hit_ratio() * 100.0,
                s.usage.input_tokens + s.usage.cache_read_tokens,
                s.usage.output_tokens,
            )
        } else {
            ("BUILD", Color::Cyan, ".", "...", 0.0, 0, 0)
        };

    let status_span = if state.running {
        let what = state
            .active_tool
            .as_deref()
            .map(|t| format!("{spin} {t}"))
            .unwrap_or_else(|| format!("{spin} thinking"));
        Span::styled(
            what,
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled("● idle", Style::default().fg(Color::Green))
    };

    let sid_display = if active_session.is_empty() {
        "..."
    } else {
        active_session
    };

    let line = Line::from(vec![
        Span::styled(
            " ◆ KAEDE ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        status_span,
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("[{mode_label}]"),
            Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            sid_display,
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(model, Style::default().fg(Color::Gray)),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("cache {cache_pct:.1}% ({in_tok}/{out_tok})"),
            Style::default().fg(Color::LightCyan),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(cwd, Style::default().fg(Color::DarkGray)),
    ]);

    let hdr = Paragraph::new(line).block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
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
            Span::styled("  ◆ ", Style::default().fg(Color::Cyan)),
            Span::styled(
                "Clean session ready.",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "  /resume sessions & tasks • /diff review • /tasks manager • /help",
                Style::default().fg(Color::DarkGray),
            ),
        ]));
    }

    for entry in &state.entries {
        match &entry.kind {
            EntryKind::User { channel, images } => {
                lines.push(Line::from(""));
                let img_badge = if *images > 0 {
                    format!(" [+{images} img]")
                } else {
                    String::new()
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        "┃ ",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("[{channel}]"),
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(img_badge, Style::default().fg(Color::Magenta)),
                    Span::raw(" "),
                    Span::styled(
                        entry.body.clone(),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
            }
            EntryKind::Preflight => {
                lines.push(Line::from(vec![
                    Span::styled("  ◈ kaede-memory ", Style::default().fg(Color::Magenta)),
                    Span::styled(entry.body.clone(), Style::default().fg(Color::DarkGray)),
                ]));
            }
            EntryKind::ToolStart { name } => {
                lines.push(Line::from(vec![
                    Span::styled("  ┌ ⚙ ", Style::default().fg(Color::Yellow)),
                    Span::styled(
                        name.clone(),
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  {}", entry.body),
                        Style::default().fg(Color::DarkGray),
                    ),
                ]));
            }
            EntryKind::ToolResult { name, ok, diff } => {
                let (sym, col) = if *ok {
                    ("✓", Color::Green)
                } else {
                    ("✗", Color::Red)
                };
                lines.push(Line::from(vec![
                    Span::styled("  └ ", Style::default().fg(Color::DarkGray)),
                    Span::styled(sym, Style::default().fg(col).add_modifier(Modifier::BOLD)),
                    Span::styled(format!(" {name} "), Style::default().fg(Color::Gray)),
                    Span::styled(entry.body.clone(), Style::default().fg(Color::DarkGray)),
                ]));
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
            EntryKind::Assistant => {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "◆ Kaede",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.extend(render_markdown(&entry.body));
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
            }
            EntryKind::Usage => {
                lines.push(Line::from(Span::styled(
                    format!("  ↳ {}", entry.body),
                    Style::default().fg(Color::DarkGray),
                )));
            }
        }
    }

    if state.running && !state.live_reasoning.is_empty() {
        if state.show_reasoning {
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
        } else {
            lines.push(Line::from(Span::styled(
                format!("  {spin} Thinking ({} chars) [Ctrl+O]", state.live_reasoning.len()),
                Style::default().fg(Color::DarkGray),
            )));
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
    } else if state.running && state.active_tool.is_none() && state.live_reasoning.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("  {spin} Waiting for response..."),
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
                .border_style(Style::default().fg(Color::DarkGray))
                .title(" Conversation "),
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

fn render_bottom_active_strip(f: &mut ratatui::Frame, area: Rect, state: &TuiState) {
    let spin = SPINNER[state.spinner_tick % SPINNER.len()];
    let mut parts: Vec<Span<'static>> = vec![Span::styled(" ", Style::default())];

    if !state.steps.is_empty() {
        let done = state
            .steps
            .iter()
            .filter(|s| matches!(s.status, StepStatus::Done | StepStatus::Skipped))
            .count();
        let active_title = state
            .steps
            .iter()
            .find(|s| s.status == StepStatus::InProgress)
            .map(|s| format!(" · {}", s.title))
            .unwrap_or_default();
        parts.push(Span::styled(
            format!("{spin} Steps {done}/{}{active_title}", state.steps.len()),
            Style::default().fg(Color::Cyan),
        ));
    }
    let running_subs = state
        .subagents
        .iter()
        .filter(|s| s.status == SubagentStatus::Running)
        .count();
    if running_subs > 0 {
        parts.push(Span::styled(
            format!("  │  {running_subs} subagent(s)"),
            Style::default().fg(Color::Yellow),
        ));
    }
    let running_jobs = state
        .background_tasks
        .iter()
        .filter(|j| j.running)
        .count();
    if running_jobs > 0 {
        parts.push(Span::styled(
            format!("  │  {running_jobs} bg job(s)"),
            Style::default().fg(Color::Green),
        ));
    }
    parts.push(Span::styled(
        "  │  [/tasks manager • Ctrl+T panel]",
        Style::default().fg(Color::DarkGray),
    ));

    f.render_widget(Paragraph::new(Line::from(parts)), area);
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
    let mut lines = vec![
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
    ];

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
