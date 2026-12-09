use crate::daemon::DaemonApp;
use axum::extract::ws::{Message, WebSocket};
use axum::extract::{State, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use futures::{SinkExt, StreamExt};
use kaede_core::protocol::{ClientFrame, ServerEvent};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::mpsc;

pub async fn serve(app: Arc<DaemonApp>) -> anyhow::Result<()> {
    let bind_addr = app.cfg.daemon.bind.clone();
    let sock_path = app
        .cfg
        .daemon
        .unix_socket
        .clone()
        .unwrap_or_else(|| app.paths.daemon_socket.clone());

    let router = Router::new()
        .route("/health", get(health_handler))
        .route("/ws", get(ws_handler))
        .with_state(Arc::clone(&app));

    let tcp_listener = TcpListener::bind(&bind_addr).await?;
    tracing::info!(addr = %bind_addr, "kaede-agentd WebSocket listening");

    if sock_path.exists() {
        let _ = std::fs::remove_file(&sock_path);
    }
    if let Some(parent) = sock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let unix_listener = UnixListener::bind(&sock_path)?;
    tracing::info!(socket = %sock_path.display(), "kaede-agentd Unix IPC listening");

    let unix_app = Arc::clone(&app);
    tokio::spawn(async move {
        while let Ok((stream, _)) = unix_listener.accept().await {
            let conn_app = Arc::clone(&unix_app);
            tokio::spawn(async move {
                handle_unix_client(conn_app, stream).await;
            });
        }
    });

    axum::serve(tcp_listener, router).await?;
    Ok(())
}

async fn health_handler(State(app): State<Arc<DaemonApp>>) -> impl IntoResponse {
    let sessions = app.store.list_sessions().map(|s| s.len()).unwrap_or(0);
    let runs = app.active_runs_count().await;
    Json(json!({
        "ok": true,
        "memory_backend": app.memory.backend_name(),
        "model": app.cfg.provider.model,
        "sessions": sessions,
        "active_runs": runs
    }))
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(app): State<Arc<DaemonApp>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_client(app, socket))
}

async fn handle_ws_client(app: Arc<DaemonApp>, socket: WebSocket) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ServerEvent>();
    let mut events_rx = app.events.subscribe();

    let env_map = app.cfg.load_env_map(&app.paths);
    let expected_token = app.cfg.resolve_secret(
        &app.cfg.daemon.auth_token,
        &app.cfg.daemon.auth_token_env,
        &env_map,
    );
    let mut authed = expected_token.is_empty();
    let mut subscribed_session = "main".to_string();
    let mut snapshot_sent = false;
    let init_delay = tokio::time::sleep(Duration::from_millis(80));
    tokio::pin!(init_delay);

    let writer = tokio::spawn(async move {
        while let Some(ev) = out_rx.recv().await {
            if let Ok(raw) = serde_json::to_string(&ev)
                && ws_tx.send(Message::Text(raw.into())).await.is_err()
            {
                break;
            }
        }
    });

    loop {
        tokio::select! {
            _ = &mut init_delay, if authed && !snapshot_sent => {
                snapshot_sent = true;
                send_snapshot(&app, &subscribed_session, &out_tx).await;
            }
            ev = events_rx.recv() => {
                match ev {
                    Ok(event) => {
                        if authed && event_matches_session(&event, &subscribed_session) {
                            let _ = out_tx.send(event);
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        tracing::debug!(lag = n, "ws client lagged broadcast receiver");
                        continue;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Text(txt))) => {
                        let Ok(frame) = serde_json::from_str::<ClientFrame>(&txt) else {
                            continue;
                        };
                        if let ClientFrame::Auth { ref token } = frame {
                            if token == &expected_token {
                                authed = true;
                            } else {
                                let _ = out_tx.send(ServerEvent::Error {
                                    session_id: subscribed_session.clone(),
                                    message: "unauthorized".into(),
                                });
                            }
                            continue;
                        }
                        if !authed {
                            let _ = out_tx.send(ServerEvent::Error {
                                session_id: subscribed_session.clone(),
                                message: "authentication required".into(),
                            });
                            continue;
                        }
                        snapshot_sent = true;
                        handle_client_frame(&app, frame, &mut subscribed_session, &out_tx).await;
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
    writer.abort();
}

async fn handle_unix_client(app: Arc<DaemonApp>, stream: tokio::net::UnixStream) {
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ServerEvent>();
    let mut events_rx = app.events.subscribe();
    let mut subscribed_session = "main".to_string();
    let mut snapshot_sent = false;
    let init_delay = tokio::time::sleep(Duration::from_millis(80));
    tokio::pin!(init_delay);

    let write_task = tokio::spawn(async move {
        while let Some(ev) = out_rx.recv().await {
            if let Ok(mut raw) = serde_json::to_string(&ev) {
                raw.push('\n');
                if writer.write_all(raw.as_bytes()).await.is_err() {
                    break;
                }
            }
        }
    });

    loop {
        tokio::select! {
            _ = &mut init_delay, if !snapshot_sent => {
                snapshot_sent = true;
                send_snapshot(&app, &subscribed_session, &out_tx).await;
            }
            ev = events_rx.recv() => {
                match ev {
                    Ok(event) => {
                        if event_matches_session(&event, &subscribed_session) {
                            let _ = out_tx.send(event);
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        tracing::debug!(lag = n, "unix client lagged broadcast receiver");
                        continue;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            line_res = lines.next_line() => {
                match line_res {
                    Ok(Some(line)) => {
                        let Ok(frame) = serde_json::from_str::<ClientFrame>(&line) else {
                            continue;
                        };
                        snapshot_sent = true;
                        handle_client_frame(&app, frame, &mut subscribed_session, &out_tx).await;
                    }
                    _ => break,
                }
            }
        }
    }
    write_task.abort();
}

async fn handle_client_frame(
    app: &Arc<DaemonApp>,
    frame: ClientFrame,
    subscribed_session: &mut String,
    out_tx: &mpsc::UnboundedSender<ServerEvent>,
) {
    match frame {
        ClientFrame::Auth { .. } => {}
        ClientFrame::Subscribe { session_id } => {
            let target = if session_id == "__latest__" {
                app.store
                    .get_latest_session()
                    .ok()
                    .flatten()
                    .map(|s| s.id)
                    .unwrap_or_else(|| "main".to_string())
            } else {
                session_id
            };
            *subscribed_session = target.clone();
            send_snapshot(app, &target, out_tx).await;
        }
        ClientFrame::CreateSession {
            title,
            cwd,
            model,
            channel,
        } => {
            let prefix = match channel {
                Some(kaede_core::protocol::ChannelKind::Telegram) => "tg",
                Some(kaede_core::protocol::ChannelKind::WhatsApp) => "wa",
                Some(kaede_core::protocol::ChannelKind::Cli) => "cli",
                _ => "s",
            };
            let cwd_resolved = cwd
                .filter(|c| std::path::Path::new(c).is_dir())
                .unwrap_or_else(|| {
                    std::env::current_dir()
                        .ok()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| ".".to_string())
                });
            let model_resolved = model.unwrap_or_else(|| app.cfg.provider.model.clone());
            match app.store.create_fresh_session(
                prefix,
                title.as_deref(),
                &cwd_resolved,
                &model_resolved,
            ) {
                Ok(session) => {
                    *subscribed_session = session.id.clone();
                    app.emit(ServerEvent::SessionUpdated {
                        session: session.clone(),
                    });
                    send_snapshot(app, &session.id, out_tx).await;
                }
                Err(err) => {
                    let _ = out_tx.send(ServerEvent::Error {
                        session_id: subscribed_session.clone(),
                        message: format!("{err:#}"),
                    });
                }
            }
        }
        ClientFrame::SendMessage {
            session_id,
            text,
            images,
            channel,
            cwd,
        } => {
            *subscribed_session = session_id.clone();
            let run_app = Arc::clone(app);
            let err_tx = out_tx.clone();
            tokio::spawn(async move {
                if let Err(err) = run_app
                    .submit_user_message(&session_id, &text, images, channel, cwd)
                    .await
                {
                    let _ = err_tx.send(ServerEvent::Error {
                        session_id,
                        message: format!("{err:#}"),
                    });
                }
            });
        }
        ClientFrame::Command {
            session_id,
            command,
            channel,
        } => {
            match app.handle_command(&session_id, command, channel).await {
                Ok(msg) => {
                    // Check if SwitchSession or NewSession changed the active session via Snapshot event,
                    // or handle NewSession creating fresh ID cleanly.
                    if (msg.starts_with("Switched to session '")
                        || msg.starts_with("Created session '"))
                        && let Some(start) = msg.find('\'')
                        && let Some(end) = msg[start + 1..].find('\'')
                    {
                        let new_id = &msg[start + 1..start + 1 + end];
                        *subscribed_session = new_id.to_string();
                        send_snapshot(app, new_id, out_tx).await;
                    }
                    let _ = out_tx.send(ServerEvent::Notice {
                        session_id: subscribed_session.clone(),
                        level: "info".into(),
                        message: msg,
                    });
                }
                Err(err) => {
                    let _ = out_tx.send(ServerEvent::Error {
                        session_id,
                        message: format!("{err:#}"),
                    });
                }
            }
        }
        ClientFrame::Btw { session_id, prompt } => {
            let run_app = Arc::clone(app);
            let err_tx = out_tx.clone();
            tokio::spawn(async move {
                if let Err(err) = run_app.run_btw(&session_id, &prompt).await {
                    let _ = err_tx.send(ServerEvent::Error {
                        session_id,
                        message: format!("{err:#}"),
                    });
                }
            });
        }
        ClientFrame::KillTask {
            session_id,
            kind,
            id,
        } => {
            let res = if kind == "subagent" {
                use kaede_tools::AgentCallbacks;
                app.manage_subagents(&session_id, "kill", vec![id]).await
            } else {
                app.kill_background_job(&session_id, &id).await
            };
            match res {
                Ok(msg) => {
                    let _ = out_tx.send(ServerEvent::Notice {
                        session_id,
                        level: "info".into(),
                        message: msg,
                    });
                }
                Err(err) => {
                    let _ = out_tx.send(ServerEvent::Error {
                        session_id,
                        message: format!("{err:#}"),
                    });
                }
            }
        }
        ClientFrame::AnswerQuestion {
            session_id,
            question_id,
            answers,
            custom_text,
        } => {
            match app
                .resolve_question(&session_id, &question_id, answers, custom_text)
                .await
            {
                Ok(msg) => {
                    let _ = out_tx.send(ServerEvent::Notice {
                        session_id,
                        level: "info".into(),
                        message: msg,
                    });
                }
                Err(err) => {
                    let _ = out_tx.send(ServerEvent::Error {
                        session_id,
                        message: format!("{err:#}"),
                    });
                }
            }
        }
        ClientFrame::ListSessions => {
            if let Ok(sessions) = app.store.list_sessions() {
                let _ = out_tx.send(ServerEvent::SessionsList { sessions });
            }
        }
        ClientFrame::ListTasks { session_id } => {
            let steps = app
                .store
                .get_session(&session_id)
                .ok()
                .flatten()
                .map(|s| s.steps)
                .unwrap_or_default();
            let subagents = app.list_subagents_for_session(&session_id).await;
            let background_tasks = app.list_background_tasks_for_session(&session_id).await;
            let _ = out_tx.send(ServerEvent::TasksReport {
                session_id,
                steps,
                subagents,
                background_tasks,
            });
        }
        ClientFrame::GetHistory { session_id, limit } => {
            if app.store.get_session(&session_id).ok().flatten().is_some() {
                *subscribed_session = session_id.clone();
                if let Ok(messages) = app.store.get_messages(&session_id, Some(limit))
                    && let Ok(Some(session)) = app.store.get_session(&session_id)
                {
                    let running = app.is_session_running(&session_id).await;
                    let subagents = app.list_subagents_for_session(&session_id).await;
                    let background_tasks = app.list_background_tasks_for_session(&session_id).await;
                    let pending_question = app.get_pending_question(&session_id).await;
                    let _ = out_tx.send(ServerEvent::Snapshot {
                        session,
                        messages,
                        running,
                        subagents,
                        background_tasks,
                        pending_question,
                    });
                }
            }
        }
        ClientFrame::Status => {
            let sessions_count = app.store.list_sessions().map(|s| s.len()).unwrap_or(0);
            let active_runs = app.active_runs_count().await;
            let _ = out_tx.send(ServerEvent::StatusReport {
                active_runs,
                sessions_count,
                memory_backend: app.memory.backend_name().to_string(),
                model: app.cfg.provider.model.clone(),
            });
        }
    }
}

async fn send_snapshot(
    app: &DaemonApp,
    session_id: &str,
    out_tx: &mpsc::UnboundedSender<ServerEvent>,
) {
    if let Ok(session) = app.ensure_session(session_id, None)
        && let Ok(messages) = app.store.get_messages(session_id, Some(80))
    {
        let running = app.is_session_running(session_id).await;
        let subagents = app.list_subagents_for_session(session_id).await;
        let background_tasks = app.list_background_tasks_for_session(session_id).await;
        let pending_question = app.get_pending_question(session_id).await;
        let _ = out_tx.send(ServerEvent::Snapshot {
            session,
            messages,
            running,
            subagents,
            background_tasks,
            pending_question,
        });
    }
}

fn event_matches_session(event: &ServerEvent, session_id: &str) -> bool {
    match event {
        ServerEvent::TurnStart { session_id: s, .. }
        | ServerEvent::TurnRedirected { session_id: s, .. }
        | ServerEvent::MemoryPreflight { session_id: s, .. }
        | ServerEvent::ReasoningDelta { session_id: s, .. }
        | ServerEvent::TextDelta { session_id: s, .. }
        | ServerEvent::StepMessage { session_id: s, .. }
        | ServerEvent::ToolStart { session_id: s, .. }
        | ServerEvent::ToolResult { session_id: s, .. }
        | ServerEvent::TurnComplete { session_id: s, .. }
        | ServerEvent::StepsUpdated { session_id: s, .. }
        | ServerEvent::SubagentUpdated { session_id: s, .. }
        | ServerEvent::BackgroundTaskUpdated { session_id: s, .. }
        | ServerEvent::QuestionPrompt { session_id: s, .. }
        | ServerEvent::QuestionResolved { session_id: s, .. }
        | ServerEvent::TasksReport { session_id: s, .. }
        | ServerEvent::BtwReply { session_id: s, .. }
        | ServerEvent::Notice { session_id: s, .. }
        | ServerEvent::Error { session_id: s, .. } => s == session_id,
        ServerEvent::SessionUpdated { session } => session.id == session_id,
        ServerEvent::Snapshot { session, .. } => session.id == session_id,
        ServerEvent::SessionsList { .. } | ServerEvent::StatusReport { .. } => true,
    }
}
