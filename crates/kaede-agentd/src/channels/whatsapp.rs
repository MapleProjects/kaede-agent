use crate::channels::{parse_control_command, route_includes};
use crate::daemon::DaemonApp;
use kaede_core::protocol::{ChannelKind, ImageAttachment, ServerEvent};
use serde_json::{Value, json};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::process::Command;
use tokio::sync::mpsc;

pub async fn run_whatsapp_adapter(app: Arc<DaemonApp>) {
    let sock_path = app
        .cfg
        .channels
        .whatsapp
        .bridge_socket
        .clone()
        .unwrap_or_else(|| app.paths.wa_bridge_socket.clone());
    let bridge_bin = app.cfg.channels.whatsapp.bridge_bin.clone();
    let wa_data = app.paths.wa_data_dir.clone();

    // Ensure WhatsApp Go sidecar is started if socket is not yet alive.
    if UnixStream::connect(&sock_path).await.is_err() {
        let mut cmd = Command::new(&bridge_bin);
        cmd.args([
            "--socket",
            &sock_path.display().to_string(),
            "--db",
            &wa_data.join("whatsmeow.db").display().to_string(),
            "--media-dir",
            &app.paths.blobs_dir.display().to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
        match cmd.spawn() {
            Ok(mut child) => {
                tracing::info!(bin = %bridge_bin, "spawned WhatsApp bridge sidecar");
                if let Some(err) = child.stderr.take() {
                    tokio::spawn(async move {
                        let mut lines = BufReader::new(err).lines();
                        while let Ok(Some(l)) = lines.next_line().await {
                            tracing::debug!(wa_bridge = %l);
                        }
                    });
                }
                tokio::spawn(async move {
                    let _ = child.wait().await;
                });
                tokio::time::sleep(Duration::from_millis(800)).await;
            }
            Err(err) => {
                tracing::warn!(bin = %bridge_bin, error = %err, "WhatsApp bridge binary unavailable");
                return;
            }
        }
    }

    loop {
        let Ok(stream) = UnixStream::connect(&sock_path).await else {
            tokio::time::sleep(Duration::from_secs(3)).await;
            continue;
        };
        tracing::info!(socket = %sock_path.display(), "connected to WhatsApp bridge");
        let (reader, mut writer) = stream.into_split();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
        let mut rx_events = app.events.subscribe();

        let writer_task = tokio::spawn(async move {
            while let Some(cmd) = out_rx.recv().await {
                if let Ok(mut line) = serde_json::to_string(&cmd) {
                    line.push('\n');
                    if writer.write_all(line.as_bytes()).await.is_err() {
                        break;
                    }
                }
            }
        });

        let ev_app = Arc::clone(&app);
        let ev_tx = out_tx.clone();
        let ev_task = tokio::spawn(async move {
            while let Ok(ev) = rx_events.recv().await {
                match ev {
                    ServerEvent::TurnStart {
                        session_id,
                        channel,
                        user_text,
                        ..
                    } => {
                        let Ok(Some(sess)) = ev_app.store.get_session(&session_id) else {
                            continue;
                        };
                        if !route_includes(&sess.route, ChannelKind::WhatsApp, channel) {
                            continue;
                        }
                        let Some(jid) = resolve_target_jid(&ev_app, &session_id) else {
                            continue;
                        };
                        if channel != ChannelKind::WhatsApp {
                            let preview: String = user_text.chars().take(300).collect();
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format!("[{channel}] {preview}")
                            }));
                        }
                        let _ = ev_tx.send(json!({ "type": "typing", "jid": jid }));
                    }
                    ServerEvent::TurnComplete {
                        session_id,
                        source_channel,
                        route,
                        final_text,
                        media,
                        ..
                    } => {
                        if !route_includes(&route, ChannelKind::WhatsApp, source_channel) {
                            continue;
                        }
                        let Some(jid) = resolve_target_jid(&ev_app, &session_id) else {
                            continue;
                        };
                        if !final_text.trim().is_empty() {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": final_text
                            }));
                        }
                        for item in media {
                            let _ = ev_tx.send(json!({
                                "type": "send_media",
                                "jid": jid,
                                "path": item.path,
                                "kind": item.kind,
                                "caption": item.caption.unwrap_or_default()
                            }));
                        }
                    }
                    _ => {}
                }
            }
        });

        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let kind = msg.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "qr" => {
                    tracing::info!("WhatsApp bridge awaiting QR pairing (`kaede whatsapp pair`)");
                }
                "connected" => {
                    tracing::info!("WhatsApp Multi-Device session connected");
                }
                "message" => {
                    let jid = msg.get("jid").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    if jid.is_empty() {
                        continue;
                    }
                    if !is_allowed_jid(&app, &jid) {
                        tracing::warn!(jid = %jid, "blocked unauthorized WhatsApp sender");
                        continue;
                    }
                    let active_session = app
                        .store
                        .get_channel_binding(ChannelKind::WhatsApp, &jid)
                        .ok()
                        .flatten()
                        .unwrap_or_else(|| app.cfg.channels.whatsapp.default_session.clone());
                    let _ = app
                        .store
                        .set_channel_binding(ChannelKind::WhatsApp, &jid, &active_session);

                    let mut text = msg
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let mut images = Vec::new();
                    if let Some(img_path) = msg.get("image_path").and_then(|v| v.as_str())
                        && !img_path.is_empty()
                    {
                        images.push(ImageAttachment {
                            source: img_path.to_string(),
                            mime: "image/jpeg".to_string(),
                            caption: None,
                        });
                    }
                    if text.is_empty() && images.is_empty() {
                        continue;
                    }
                    if text.is_empty() {
                        text = "Inspect the attached image.".to_string();
                    }

                    if let Some(cmd) = parse_control_command(&text) {
                        match app
                            .handle_command(&active_session, cmd.clone(), ChannelKind::WhatsApp)
                            .await
                        {
                            Ok(reply) => {
                                if let kaede_core::protocol::ControlCommand::SwitchSession { session_id } = cmd {
                                    let _ = app.store.set_channel_binding(
                                        ChannelKind::WhatsApp,
                                        &jid,
                                        &session_id,
                                    );
                                }
                                let _ = out_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": reply
                                }));
                            }
                            Err(err) => {
                                let _ = out_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": format!("Error: {err:#}")
                                }));
                            }
                        }
                        continue;
                    }

                    let run_app = Arc::clone(&app);
                    let sid = active_session.clone();
                    tokio::spawn(async move {
                        let _ = run_app
                            .run_turn(&sid, &text, images, ChannelKind::WhatsApp, None)
                            .await;
                    });
                }
                _ => {}
            }
        }

        ev_task.abort();
        writer_task.abort();
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

fn is_allowed_jid(app: &DaemonApp, jid: &str) -> bool {
    let allowed = &app.cfg.channels.whatsapp.allowed_jids;
    if allowed.is_empty() {
        return false;
    }
    let clean = jid.split('@').next().unwrap_or(jid);
    allowed
        .iter()
        .any(|a| a == jid || a.split('@').next().unwrap_or(a) == clean)
}

fn resolve_target_jid(app: &DaemonApp, session_id: &str) -> Option<String> {
    if let Ok(bindings) = app.store.list_bindings_for_session(session_id) {
        for (ch, peer) in bindings {
            if ch == "whatsapp" {
                return Some(peer);
            }
        }
    }
    let home = app.cfg.channels.whatsapp.home_jid.trim();
    if home.is_empty() {
        None
    } else {
        Some(home.to_string())
    }
}
