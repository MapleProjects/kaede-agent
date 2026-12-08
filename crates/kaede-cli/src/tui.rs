use anyhow::{Context, bail};
use crossterm::event::{Event, EventStream, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use crossterm::execute;
use futures::{SinkExt, StreamExt};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_core::protocol::{
    ChannelKind, ClientFrame, ControlCommand, RouteTarget, ServerEvent, SessionSummary,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use std::io;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio_tungstenite::{connect_async, tungstenite::Message as WsMsg};

struct UiEntry {
    tag: String,
    color: Color,
    body: String,
}

struct TuiState {
    session: Option<SessionSummary>,
    running: bool,
    entries: Vec<UiEntry>,
    live_reasoning: String,
    live_text: String,
    show_reasoning: bool,
    input: String,
    scroll_from_bottom: u16,
}

impl TuiState {
    fn new() -> Self {
        Self {
            session: None,
            running: false,
            entries: Vec::new(),
            live_reasoning: String::new(),
            live_text: String::new(),
            show_reasoning: false,
            input: String::new(),
            scroll_from_bottom: 0,
        }
    }

    fn push(&mut self, tag: impl Into<String>, color: Color, body: impl Into<String>) {
        self.entries.push(UiEntry {
            tag: tag.into(),
            color,
            body: body.into(),
        });
        if self.entries.len() > 500 {
            let drain = self.entries.len() - 500;
            self.entries.drain(..drain);
        }
    }

    fn apply_event(&mut self, ev: ServerEvent) {
        match ev {
            ServerEvent::Snapshot {
                session,
                messages,
                running,
            } => {
                self.session = Some(session);
                self.running = running;
                self.entries.clear();
                self.live_reasoning.clear();
                self.live_text.clear();
                for m in messages {
                    let (tag, color) = match m.role.as_str() {
                        "user" => (format!("[{}]", m.source_channel), Color::Cyan),
                        "assistant" => ("assistant".to_string(), Color::Green),
                        "tool" => (
                            format!("tool:{}", m.tool_name.as_deref().unwrap_or("call")),
                            Color::Yellow,
                        ),
                        _ => (m.role.clone(), Color::Gray),
                    };
                    if !m.content.trim().is_empty() {
                        self.push(tag, color, m.content);
                    } else if !m.tool_calls.is_empty() {
                        let names: Vec<String> =
                            m.tool_calls.iter().map(|t| t.name.clone()).collect();
                        self.push("tools", Color::Yellow, names.join(", "));
                    }
                }
            }
            ServerEvent::SessionUpdated { session } => {
                self.session = Some(session);
            }
            ServerEvent::TurnStart {
                channel, user_text, ..
            } => {
                self.running = true;
                self.live_reasoning.clear();
                self.live_text.clear();
                self.push(format!("[{channel}]"), Color::Cyan, user_text);
            }
            ServerEvent::MemoryPreflight {
                top_score,
                entities,
                injected_chars,
                ..
            } => {
                self.push(
                    "kaede-memory",
                    Color::Magenta,
                    format!(
                        "preflight score={top_score:.3} chars={injected_chars} entities=[{}]",
                        entities.join(",")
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
                self.push(format!("tool:{name}"), Color::Yellow, preview);
            }
            ServerEvent::ToolResult {
                name, ok, bytes, ..
            } => {
                let mark = if ok { "ok" } else { "err" };
                self.push(
                    format!("result:{name}"),
                    if ok { Color::DarkGray } else { Color::Red },
                    format!("{mark} ({bytes} B)"),
                );
            }
            ServerEvent::TurnComplete {
                final_text, usage, ..
            } => {
                self.running = false;
                let r = std::mem::take(&mut self.live_reasoning);
                self.live_text.clear();
                if self.show_reasoning && !r.trim().is_empty() {
                    self.push("reasoning", Color::DarkGray, r);
                }
                if !final_text.trim().is_empty() {
                    self.push("assistant", Color::Green, final_text);
                }
                self.push(
                    "usage",
                    Color::Blue,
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
                let c = if level == "warn" { Color::Yellow } else { Color::Blue };
                self.push("notice", c, message);
            }
            ServerEvent::Error { message, .. } => {
                self.running = false;
                self.push("error", Color::Red, message);
            }
            ServerEvent::SessionsList { sessions } => {
                let lines: Vec<String> = sessions
                    .into_iter()
                    .map(|s| format!("{} | msgs={} | {}", s.id, s.message_count, s.cwd))
                    .collect();
                self.push("sessions", Color::Blue, lines.join("\n"));
            }
            ServerEvent::StatusReport {
                active_runs,
                sessions_count,
                memory_backend,
                model,
            } => {
                self.push(
                    "status",
                    Color::Blue,
                    format!("runs={active_runs} sessions={sessions_count} memory={memory_backend} model={model}"),
                );
            }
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
    initial_session: String,
    ws_url: Option<String>,
    autostart: bool,
) -> anyhow::Result<()> {
    let (tx_out, mut rx_out) = mpsc::unbounded_channel::<ClientFrame>();
    let (tx_in, mut rx_in) = mpsc::unbounded_channel::<ServerEvent>();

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
        let sub = serde_json::to_string(&ClientFrame::Subscribe {
            session_id: initial_session.clone(),
        })?;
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
        let sub = serde_json::to_string(&ClientFrame::Subscribe {
            session_id: initial_session.clone(),
        })?;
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

    let res = tui_loop(&mut terminal, &tx_out, &mut rx_in, initial_session).await;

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
) -> anyhow::Result<()> {
    let mut state = TuiState::new();
    let mut term_events = EventStream::new();
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".to_string());

    loop {
        terminal.draw(|f| render_ui(f, &state, &current_session))?;

        tokio::select! {
            Some(ev) = rx_in.recv() => {
                state.apply_event(ev);
            }
            maybe_term = term_events.next() => {
                let Some(Ok(term_ev)) = maybe_term else {
                    break;
                };
                if let Event::Key(key) = term_ev {
                    if key.kind != KeyEventKind::Press {
                        continue;
                    }
                    match (key.code, key.modifiers) {
                        (KeyCode::Char('c'), KeyModifiers::CONTROL) => break,
                        (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
                            state.show_reasoning = !state.show_reasoning;
                        }
                        (KeyCode::Char('x'), KeyModifiers::CONTROL) => {
                            let _ = tx_out.send(ClientFrame::Command {
                                session_id: current_session.clone(),
                                command: ControlCommand::Abort,
                                channel: ChannelKind::Tui,
                            });
                        }
                        (KeyCode::PageUp, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_add(5);
                        }
                        (KeyCode::PageDown, _) => {
                            state.scroll_from_bottom = state.scroll_from_bottom.saturating_sub(5);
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
                                state.push(
                                    "help",
                                    Color::Blue,
                                    "/session <id> | /new [id] | /route all|origin|telegram|whatsapp|tui | /cwd <dir> | /model <id> | /sessions | /status | /compact | /abort | Ctrl+R reasoning | Ctrl+X abort",
                                );
                                continue;
                            }
                            if msg == "/sessions" {
                                let _ = tx_out.send(ClientFrame::ListSessions);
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
                            state.scroll_from_bottom = 0;
                            let _ = tx_out.send(ClientFrame::SendMessage {
                                session_id: current_session.clone(),
                                text: msg,
                                images: Vec::new(),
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

fn parse_tui_command(text: &str, current_session: &mut String) -> Option<ControlCommand> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");
    match cmd.as_str() {
        "/session" | "/attach" if !arg.is_empty() => {
            *current_session = arg.to_string();
            Some(ControlCommand::SwitchSession {
                session_id: arg.to_string(),
            })
        }
        "/new" => {
            let sid = if arg.is_empty() { None } else { Some(arg.to_string()) };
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
        "/abort" => Some(ControlCommand::Abort),
        "/compact" => Some(ControlCommand::Compact),
        _ => None,
    }
}

fn render_ui(f: &mut ratatui::Frame, state: &TuiState, active_session: &str) {
    let area = f.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(3),
        ])
        .split(area);

    let (cwd, model, route, cache_pct) = if let Some(ref s) = state.session {
        (
            s.cwd.as_str(),
            s.model.as_str(),
            format!("{:?}", s.route),
            s.usage.cache_hit_ratio() * 100.0,
        )
    } else {
        (".", "...", "All".to_string(), 0.0)
    };
    let status = if state.running { "RUNNING" } else { "IDLE" };
    let header_text = format!(
        " session={active_session} | {status} | model={model} | cache={cache_pct:.1}% | route={route} | cwd={cwd}"
    );
    let header = Paragraph::new(header_text)
        .style(Style::default().fg(Color::White))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Kaede Agent "),
        );
    f.render_widget(header, chunks[0]);

    let mut lines: Vec<Line> = Vec::new();
    for entry in &state.entries {
        lines.push(Line::from(vec![
            Span::styled(
                format!("{} ", entry.tag),
                Style::default().fg(entry.color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(entry.body.clone()),
        ]));
    }
    if state.show_reasoning && !state.live_reasoning.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("reasoning ", Style::default().fg(Color::DarkGray)),
            Span::styled(state.live_reasoning.clone(), Style::default().fg(Color::DarkGray)),
        ]));
    }
    if !state.live_text.is_empty() {
        lines.push(Line::from(vec![
            Span::styled(
                "assistant ",
                Style::default().fg(Color::Green).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!("{} ▉", state.live_text)),
        ]));
    }

    let inner_height = chunks[1].height.saturating_sub(2);
    let approx_lines = lines.len() as u16;
    let scroll_y = approx_lines
        .saturating_sub(inner_height)
        .saturating_sub(state.scroll_from_bottom);
    let feed = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0))
        .block(Block::default().borders(Borders::ALL).title(" Live Session "));
    f.render_widget(feed, chunks[1]);

    let input_box = Paragraph::new(state.input.as_str())
        .wrap(Wrap { trim: false })
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Message (/help, Ctrl+C quit, Ctrl+X abort) "),
        );
    f.render_widget(input_box, chunks[2]);
}
