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
use std::io;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMsg};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

const SLASH_HINTS: &[(&str, &str)] = &[
    ("/new", "Start a brand-new clean session"),
    ("/sessions", "Open interactive session picker (Ctrl+S)"),
    ("/session <id>", "Switch to and share an existing session"),
    ("/mode plan|build", "Switch between read-only Plan and Build mode (Tab)"),
    ("/tasks", "Refresh active checklist, subagents, and background jobs"),
    ("/route <target>", "all | origin | telegram | whatsapp | tui"),
    ("/cwd <dir>", "Change active workspace directory"),
    ("/model <id>", "Hot-switch LLM model"),
    ("/rename <title>", "Rename current session"),
    ("/compact", "Summarize older turns while keeping cache tail"),
    ("/abort", "Stop current generation immediately (Ctrl+X)"),
    ("/help", "Show keybindings and slash commands"),
    ("/quit", "Exit terminal UI (daemon stays running)"),
];

/// How `kaede` CLI launches its initial session.
#[derive(Debug, Clone)]
pub enum TuiStartup {
    /// Start in a brand-new clean session with no stale context.
    Fresh,
    /// Attach to the most recently updated non-empty session (`kaede -c`).
    Latest,
    /// Attach explicitly to a named session (`kaede attach <id>` / `-s <id>`).
    Attach(String),
}

enum EntryKind {
    User { channel: ChannelKind, images: usize },
    Preflight,
    ToolStart { name: String },
    ToolResult { name: String, ok: bool, diff: Option<String> },
    Reasoning,
    Assistant,
    Notice { level: String },
    Usage,
}

struct UiEntry {
    kind: EntryKind,
    body: String,
}

struct SessionPickerState {
    sessions: Vec<SessionSummary>,
    selected: usize,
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
    scroll_from_bottom: u16,
    picker: Option<SessionPickerState>,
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
            scroll_from_bottom: 0,
            picker: None,
            question_modal: None,
        }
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
                    self.show_tasks_panel = true;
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
                self.push(
                    EntryKind::User { channel, images: 0 },
                    user_text,
                );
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
                self.push(
                    EntryKind::ToolStart { name },
                    preview.replace('\n', " "),
                );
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
                        format!("{} chars (press Ctrl+R to toggle reasoning view)", r.len()),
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
                    self.picker = Some(SessionPickerState { sessions, selected });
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
    std::process::Command::new(exe)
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

pub async fn run_tui(
    cfg: &AgentConfig,
    paths: &KaedePaths,
    startup: TuiStartup,
    ws_url: Option<String>,
    autostart: bool,
) -> anyhow::Result<()> {
    let (tx_out, mut rx_out) = mpsc::unbounded_channel::<ClientFrame>();
    let (tx_in, mut rx_in) = mpsc::unbounded_channel::<ServerEvent>();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    let (init_frame, initial_session) = match startup {
        TuiStartup::Fresh => (
            ClientFrame::CreateSession {
                title: None,
                cwd: Some(cwd.clone()),
                model: None,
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

    if let Some(url) = ws_url {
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
        let stream = connect_or_autostart(cfg, paths, autostart).await?;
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

    let res = tui_loop(&mut terminal, &tx_out, &mut rx_in, initial_session, cwd).await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    res
}

async fn tui_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    tx_out: &mpsc::UnboundedSender<ClientFrame>,
    rx_in: &mut mpsc::UnboundedReceiver<ServerEvent>,
    mut current_session: String,
    cwd: String,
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
            }
            maybe_term = term_events.next() => {
                let Some(Ok(term_ev)) = maybe_term else {
                    break;
                };
                if let Event::Key(key) = term_ev {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }

                    // 1. Global quit shortcut
                    if (key.code, key.modifiers) == (KeyCode::Char('c'), KeyModifiers::CONTROL) {
                        break;
                    }

                    // 2. Question Modal key handling
                    if let Some(ref mut qm) = state.question_modal {
                        let cur_opts_len = qm.question.questions[qm.q_idx].options.len();
                        let multi = qm.question.questions[qm.q_idx].is_multi_select;
                        if qm.custom_mode {
                            match key.code {
                                KeyCode::Esc | KeyCode::Tab => {
                                    qm.custom_mode = false;
                                }
                                KeyCode::Backspace => {
                                    qm.custom_text.pop();
                                }
                                KeyCode::Enter => {
                                    let qid = qm.question.id.clone();
                                    let answers = qm.selected.clone();
                                    let custom = if qm.custom_text.trim().is_empty() {
                                        None
                                    } else {
                                        Some(qm.custom_text.clone())
                                    };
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
                            KeyCode::Up => {
                                qm.cursor = qm.cursor.saturating_sub(1);
                            }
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
                            KeyCode::Tab => {
                                qm.custom_mode = true;
                            }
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

                    // 3. Session Picker Modal handling
                    if let Some(ref mut picker) = state.picker {
                        match key.code {
                            KeyCode::Esc => {
                                state.picker = None;
                            }
                            KeyCode::Up => {
                                picker.selected = picker.selected.saturating_sub(1);
                            }
                            KeyCode::Down => {
                                if picker.selected + 1 < picker.sessions.len() {
                                    picker.selected += 1;
                                }
                            }
                            KeyCode::Char('n') | KeyCode::Char('N') => {
                                state.picker = None;
                                let _ = tx_out.send(ClientFrame::CreateSession {
                                    title: None,
                                    cwd: Some(cwd.clone()),
                                    model: None,
                                    channel: Some(ChannelKind::Tui),
                                });
                            }
                            KeyCode::Enter => {
                                if let Some(sel) = picker.sessions.get(picker.selected).cloned() {
                                    current_session = sel.id.clone();
                                    state.picker = None;
                                    let _ = tx_out.send(ClientFrame::Subscribe {
                                        session_id: sel.id,
                                    });
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }

                    // 4. Main Composer & Shortcuts
                    match (key.code, key.modifiers) {
                        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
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
                        (KeyCode::Tab, KeyModifiers::NONE) => {
                            if state.input.starts_with('/') && !state.input.contains(' ') {
                                if let Some((cmd, _)) = SLASH_HINTS
                                    .iter()
                                    .find(|(c, _)| c.starts_with(state.input.as_str()))
                                {
                                    let base_cmd = cmd.split_whitespace().next().unwrap_or(cmd);
                                    state.input = format!("{base_cmd} ");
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
                        (KeyCode::PageUp, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_add(6);
                        }
                        (KeyCode::PageDown, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_sub(6);
                        }
                        (KeyCode::Backspace, _) => {
                            state.input.pop();
                        }
                        (KeyCode::Enter, _) => {
                            let msg = state.input.trim().to_string();
                            state.input.clear();
                            if msg.is_empty() {
                                continue;
                            }
                            if msg == "/quit" || msg == "/exit" {
                                break;
                            }
                            if msg == "/help" {
                                let help_text = SLASH_HINTS
                                    .iter()
                                    .map(|(k, v)| format!("{k:20} {v}"))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                state.push(
                                    EntryKind::Notice {
                                        level: "info".into(),
                                    },
                                    format!("{help_text}\n\nTips: prefix @path/to/image.png in any message to attach vision inputs."),
                                );
                                continue;
                            }
                            if msg == "/sessions" {
                                open_picker_next = true;
                                let _ = tx_out.send(ClientFrame::ListSessions);
                                continue;
                            }
                            if msg == "/tasks" {
                                if !current_session.is_empty() {
                                    let _ = tx_out.send(ClientFrame::ListTasks {
                                        session_id: current_session.clone(),
                                    });
                                }
                                continue;
                            }
                            if msg == "/status" {
                                let _ = tx_out.send(ClientFrame::Status);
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
                            let (clean_msg, images) = extract_at_images(&msg, Path::new(&cwd));
                            let _ = tx_out.send(ClientFrame::SendMessage {
                                session_id: current_session.clone(),
                                text: clean_msg,
                                images,
                                channel: ChannelKind::Tui,
                                cwd: Some(cwd.clone()),
                            });
                        }
                        (KeyCode::Char(c), _) => {
                            state.input.push(c);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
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
        "/session" | "/attach" | "/bind" if !arg.is_empty() => {
            *current_session = arg.to_string();
            Some(ControlCommand::SwitchSession {
                session_id: arg.to_string(),
            })
        }
        "/new" => {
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
        "/cwd" if !arg.is_empty() => Some(ControlCommand::SetCwd {
            cwd: arg.to_string(),
        }),
        "/model" if !arg.is_empty() => Some(ControlCommand::SetModel {
            model: arg.to_string(),
        }),
        "/mode" => {
            let mode = match arg.to_lowercase().as_str() {
                "plan" | "readonly" | "ro" => SessionMode::Plan,
                "build" | "rw" | "edit" => SessionMode::Build,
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
    let slash_active = state.input.starts_with('/') && !state.input.contains(' ') && state.picker.is_none() && state.question_modal.is_none();
    let slash_matches: Vec<(&str, &str)> = if slash_active {
        SLASH_HINTS
            .iter()
            .copied()
            .filter(|(c, _)| c.starts_with(state.input.as_str()))
            .take(6)
            .collect()
    } else {
        Vec::new()
    };

    let mut root_constraints = vec![Constraint::Length(3), Constraint::Min(6)];
    if !slash_matches.is_empty() {
        root_constraints.push(Constraint::Length((slash_matches.len() + 2) as u16));
    }
    root_constraints.push(Constraint::Length(3));

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints(root_constraints)
        .split(area);

    render_header(f, root[0], state, active_session);

    let body_area = root[1];
    let has_tasks = !state.steps.is_empty()
        || !state.subagents.is_empty()
        || !state.background_tasks.is_empty();
    let show_panel = state.show_tasks_panel && (has_tasks || body_area.width >= 108);

    if show_panel && body_area.width >= 96 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Min(54), Constraint::Length(38)])
            .split(body_area);
        render_feed(f, cols[0], state);
        render_tasks_panel(f, cols[1], state);
    } else if show_panel {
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
            .map(|(cmd, desc)| {
                ListItem::new(Line::from(vec![
                    Span::styled(
                        format!("{cmd:<20} "),
                        Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled((*desc).to_string(), Style::default().fg(Color::Gray)),
                ]))
            })
            .collect();
        let popup = List::new(items).block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(" Commands (Tab to complete) "),
        );
        f.render_widget(popup, root[next_slot]);
        next_slot += 1;
    }

    render_composer(f, root[next_slot], state);

    if let Some(ref picker) = state.picker {
        render_session_picker(f, area, picker, active_session);
    }
    if let Some(ref qm) = state.question_modal {
        render_question_modal(f, area, qm);
    }
}

fn render_header(
    f: &mut ratatui::Frame,
    area: Rect,
    state: &TuiState,
    active_session: &str,
) {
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
        Span::styled(sid_display, Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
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
                Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "  Ctrl+S switch sessions • Ctrl+N new clean session • /help commands",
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
                    Span::styled("┃ ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                    Span::styled(
                        format!("[{channel}]"),
                        Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(img_badge, Style::default().fg(Color::Magenta)),
                    Span::raw(" "),
                    Span::styled(
                        entry.body.clone(),
                        Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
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
                format!("  {spin} Thinking ({} chars) [Ctrl+R]", state.live_reasoning.len()),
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
        .map(|l| {
            let w = l.width();
            w.div_ceil(inner_width).max(1)
        })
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
            "Multi-step plans and subagents appear here live.",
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
    let line = Line::from(vec![
        Span::styled(
            " › ",
            Style::default()
                .fg(border_col)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(state.input.as_str()),
        Span::styled("▏", Style::default().fg(border_col)),
    ]);
    let composer = Paragraph::new(line)
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(border_col))
                .title(" Prompt (Ctrl+S sessions • Tab mode • Ctrl+T tasks • /help) "),
        );
    f.render_widget(composer, area);
}

fn render_session_picker(
    f: &mut ratatui::Frame,
    area: Rect,
    picker: &SessionPickerState,
    active_session: &str,
) {
    let popup_area = centered_rect(76, 62, area);
    f.render_widget(Clear, popup_area);

    let items: Vec<ListItem> = picker
        .sessions
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let is_sel = idx == picker.selected;
            let active_mark = if s.id == active_session { "* " } else { "  " };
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
                    "{active_mark}{:<18} | msgs={:<3} | [{}] | {}",
                    s.id,
                    s.message_count,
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
            .border_style(Style::default().fg(Color::Cyan))
            .title(" Sessions (Enter attach • N new clean • Esc close) "),
    );
    f.render_widget(modal, popup_area);
}

fn render_question_modal(f: &mut ratatui::Frame, area: Rect, qm: &QuestionModalState) {
    let popup_area = centered_rect(70, 55, area);
    f.render_widget(Clear, popup_area);

    let q = &qm.question.questions[qm.q_idx];
    let mut lines = vec![
        Line::from(Span::styled(
            format!("{} ({}/{})", q.question, qm.q_idx + 1, qm.question.questions.len()),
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
