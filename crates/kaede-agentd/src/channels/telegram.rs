use crate::channels::{parse_control_command, route_includes};
use crate::daemon::DaemonApp;
use kaede_core::protocol::{ChannelKind, ImageAttachment, MediaDelivery, ServerEvent};
use reqwest::{Client, multipart};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use uuid::Uuid;

struct ActiveDraft {
    chat_id: i64,
    message_id: Option<i64>,
    buf: String,
    last_edit: Instant,
}

pub async fn run_telegram_adapter(app: Arc<DaemonApp>, token: String) {
    let http = Client::builder()
        .timeout(Duration::from_secs(45))
        .build()
        .expect("reqwest telegram client");
    let base = format!("https://api.telegram.org/bot{token}");
    tracing::info!("Telegram Bot API adapter started (long polling)");

    let drafts: Arc<Mutex<HashMap<String, ActiveDraft>>> = Arc::new(Mutex::new(HashMap::new()));

    // Spawn outbound event subscriber (delivers live updates from any channel to Telegram).
    {
        let out_app = Arc::clone(&app);
        let out_http = http.clone();
        let out_base = base.clone();
        let out_drafts = Arc::clone(&drafts);
        let edit_interval = Duration::from_millis(app.cfg.channels.telegram.stream_edit_ms.max(400));
        let mut rx = app.events.subscribe();

        tokio::spawn(async move {
            while let Ok(ev) = rx.recv().await {
                match ev {
                    ServerEvent::TurnStart {
                        session_id,
                        run_id,
                        channel,
                        user_text,
                        ..
                    } => {
                        let Ok(Some(sess)) = out_app.store.get_session(&session_id) else {
                            continue;
                        };
                        if !route_includes(&sess.route, ChannelKind::Telegram, channel) {
                            continue;
                        }
                        let Some(chat_id) = resolve_target_chat(&out_app, &session_id) else {
                            continue;
                        };
                        if channel != ChannelKind::Telegram {
                            let preview: String = user_text.chars().take(300).collect();
                            let _ = send_plain(
                                &out_http,
                                &out_base,
                                chat_id,
                                &format!("[{channel}] {preview}"),
                            )
                            .await;
                        }
                        let _ = send_chat_action(&out_http, &out_base, chat_id, "typing").await;
                        out_drafts.lock().await.insert(
                            run_id,
                            ActiveDraft {
                                chat_id,
                                message_id: None,
                                buf: String::new(),
                                last_edit: Instant::now() - edit_interval,
                            },
                        );
                    }
                    ServerEvent::TextDelta { run_id, delta, .. } => {
                        let mut guard = out_drafts.lock().await;
                        let Some(draft) = guard.get_mut(&run_id) else {
                            continue;
                        };
                        draft.buf.push_str(&delta);
                        if draft.buf.len() >= 24 && draft.last_edit.elapsed() >= edit_interval {
                            let preview = clip_telegram_preview(&draft.buf);
                            if let Some(mid) = draft.message_id {
                                let _ = edit_plain(&out_http, &out_base, draft.chat_id, mid, &preview).await;
                            } else if let Ok(mid) =
                                send_plain(&out_http, &out_base, draft.chat_id, &preview).await
                            {
                                draft.message_id = Some(mid);
                            }
                            draft.last_edit = Instant::now();
                        }
                    }
                    ServerEvent::TurnComplete {
                        session_id,
                        run_id,
                        source_channel,
                        route,
                        final_text,
                        media,
                        ..
                    } => {
                        let draft = out_drafts.lock().await.remove(&run_id);
                        if !route_includes(&route, ChannelKind::Telegram, source_channel) {
                            continue;
                        }
                        let chat_id = draft
                            .as_ref()
                            .map(|d| d.chat_id)
                            .or_else(|| resolve_target_chat(&out_app, &session_id));
                        let Some(chat_id) = chat_id else {
                            continue;
                        };
                        let text = if final_text.trim().is_empty() {
                            "(empty response)".to_string()
                        } else {
                            final_text
                        };
                        deliver_final_text(
                            &out_http,
                            &out_base,
                            chat_id,
                            draft.and_then(|d| d.message_id),
                            &text,
                        )
                        .await;
                        for item in media {
                            let _ = send_media_file(&out_http, &out_base, chat_id, &item).await;
                        }
                    }
                    ServerEvent::Error {
                        session_id,
                        message,
                    } => {
                        if let Some(chat_id) = resolve_target_chat(&out_app, &session_id) {
                            let _ = send_plain(&out_http, &out_base, chat_id, &format!("Error: {message}"))
                                .await;
                        }
                    }
                    _ => {}
                }
            }
        });
    }

    // Inbound long-polling loop.
    let mut offset: i64 = 0;
    loop {
        let url = format!("{base}/getUpdates?timeout=30&offset={offset}");
        let resp = match http.get(&url).send().await {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(error = %err, "Telegram getUpdates error");
                tokio::time::sleep(Duration::from_secs(3)).await;
                continue;
            }
        };
        let Ok(body) = resp.json::<Value>().await else {
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        };
        let Some(updates) = body.get("result").and_then(|v| v.as_array()) else {
            if body.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                tracing::warn!(response = %body, "Telegram getUpdates returned non-ok response");
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        };

        for upd in updates {
            if let Some(uid) = upd.get("update_id").and_then(|v| v.as_i64()) {
                offset = offset.max(uid + 1);
            }
            let Some(msg) = upd.get("message") else {
                continue;
            };
            let chat_id = msg.pointer("/chat/id").and_then(|v| v.as_i64()).unwrap_or(0);
            let user_id = msg.pointer("/from/id").and_then(|v| v.as_i64()).unwrap_or(0);
            if chat_id == 0 {
                continue;
            }

            if !is_allowed_telegram(&app, user_id, chat_id) {
                tracing::warn!(user_id, chat_id, "blocked unauthorized Telegram message");
                let _ = send_plain(
                    &http,
                    &base,
                    chat_id,
                    &format!("Unauthorized (user_id={user_id}, chat_id={chat_id}). Add ID to config.toml."),
                )
                .await;
                continue;
            }

            let peer_key = chat_id.to_string();
            let active_session = app
                .store
                .get_channel_binding(ChannelKind::Telegram, &peer_key)
                .ok()
                .flatten()
                .unwrap_or_else(|| app.cfg.channels.telegram.default_session.clone());
            let _ = app
                .store
                .set_channel_binding(ChannelKind::Telegram, &peer_key, &active_session);

            let mut text = msg
                .get("text")
                .or_else(|| msg.get("caption"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();

            let mut images = Vec::new();
            if let Some(photos) = msg.get("photo").and_then(|v| v.as_array())
                && let Some(largest) = photos.last()
                && let Some(file_id) = largest.get("file_id").and_then(|v| v.as_str())
                && let Ok(local_path) = download_tg_file(&http, &base, &token, file_id, &app.paths.blobs_dir).await
            {
                images.push(ImageAttachment {
                    source: local_path,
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

            if text.starts_with("/status") {
                if let Ok(Some(s)) = app.store.get_session(&active_session) {
                    let reply = format!(
                        "Session: {}\nCWD: {}\nModel: {}\nRoute: {:?}\nCache hit: {:.1}%",
                        s.id,
                        s.cwd,
                        s.model,
                        s.route,
                        s.usage.cache_hit_ratio() * 100.0
                    );
                    let _ = send_plain(&http, &base, chat_id, &reply).await;
                }
                continue;
            }
            if text.starts_with("/sessions") {
                if let Ok(list) = app.store.list_sessions() {
                    let lines: Vec<String> = list
                        .into_iter()
                        .take(10)
                        .map(|s| format!("{} ({} msgs, {})", s.id, s.message_count, s.cwd))
                        .collect();
                    let _ = send_plain(&http, &base, chat_id, &lines.join("\n")).await;
                }
                continue;
            }

            if let Some(cmd) = parse_control_command(&text) {
                match app
                    .handle_command(&active_session, cmd.clone(), ChannelKind::Telegram)
                    .await
                {
                    Ok(reply) => {
                        if let kaede_core::protocol::ControlCommand::SwitchSession { session_id } = cmd {
                            let _ = app.store.set_channel_binding(
                                ChannelKind::Telegram,
                                &peer_key,
                                &session_id,
                            );
                        }
                        let _ = send_plain(&http, &base, chat_id, &reply).await;
                    }
                    Err(err) => {
                        let _ = send_plain(&http, &base, chat_id, &format!("Error: {err:#}")).await;
                    }
                }
                continue;
            }

            let run_app = Arc::clone(&app);
            let run_session = active_session.clone();
            tokio::spawn(async move {
                let _ = run_app
                    .run_turn(&run_session, &text, images, ChannelKind::Telegram, None)
                    .await;
            });
        }
    }
}

fn is_allowed_telegram(app: &DaemonApp, user_id: i64, chat_id: i64) -> bool {
    let tg = &app.cfg.channels.telegram;
    if tg.allowed_users.is_empty() && tg.allowed_chats.is_empty() {
        return false;
    }
    tg.allowed_users.contains(&user_id) || tg.allowed_chats.contains(&chat_id)
}

fn resolve_target_chat(app: &DaemonApp, session_id: &str) -> Option<i64> {
    if let Ok(bindings) = app.store.list_bindings_for_session(session_id) {
        for (ch, peer) in bindings {
            if ch == "telegram"
                && let Ok(id) = peer.parse::<i64>()
            {
                return Some(id);
            }
        }
    }
    app.cfg.channels.telegram.home_chat_id
}

fn clip_telegram_preview(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() > 3800 {
        let mut s: String = chars[chars.len() - 3800..].iter().collect();
        s.insert_str(0, "…\n");
        s
    } else {
        format!("{text} ▉")
    }
}

async fn deliver_final_text(
    http: &Client,
    base: &str,
    chat_id: i64,
    draft_msg_id: Option<i64>,
    text: &str,
) {
    let chunks = split_chunks(text, 4000);
    for (idx, chunk) in chunks.iter().enumerate() {
        if idx == 0
            && let Some(mid) = draft_msg_id
            && edit_plain(http, base, chat_id, mid, chunk).await.is_ok()
        {
            continue;
        }
        if let Err(err) = send_plain(http, base, chat_id, chunk).await {
            tracing::warn!(chat_id, error = %err, "Telegram send_plain failed");
        }
    }
}

fn split_chunks(text: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let end = (i + max_chars).min(chars.len());
        chunks.push(chars[i..end].iter().collect());
        i = end;
    }
    chunks
}

async fn send_plain(http: &Client, base: &str, chat_id: i64, text: &str) -> anyhow::Result<i64> {
    let resp = http
        .post(format!("{base}/sendMessage"))
        .json(&json!({
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": true
        }))
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await?;
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        anyhow::bail!("Telegram sendMessage failed ({status}): {val}");
    }
    let mid = val.pointer("/result/message_id").and_then(|v| v.as_i64()).unwrap_or(0);
    tracing::info!(chat_id, message_id = mid, "Telegram message delivered");
    Ok(mid)
}

async fn edit_plain(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    text: &str,
) -> anyhow::Result<()> {
    let resp = http
        .post(format!("{base}/editMessageText"))
        .json(&json!({
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "disable_web_page_preview": true
        }))
        .send()
        .await?;
    if !resp.status().is_success() {
        anyhow::bail!("telegram edit failed: {}", resp.status());
    }
    Ok(())
}

async fn send_chat_action(http: &Client, base: &str, chat_id: i64, action: &str) -> anyhow::Result<()> {
    let _ = http
        .post(format!("{base}/sendChatAction"))
        .json(&json!({ "chat_id": chat_id, "action": action }))
        .send()
        .await?;
    Ok(())
}

async fn send_media_file(
    http: &Client,
    base: &str,
    chat_id: i64,
    media: &MediaDelivery,
) -> anyhow::Result<()> {
    let path = Path::new(&media.path);
    let bytes = tokio::fs::read(path).await?;
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("attachment")
        .to_string();
    let (endpoint, field) = match media.kind.as_str() {
        "photo" => ("sendPhoto", "photo"),
        "audio" => ("sendAudio", "audio"),
        _ => ("sendDocument", "document"),
    };
    let part = multipart::Part::bytes(bytes).file_name(fname);
    let mut form = multipart::Form::new()
        .text("chat_id", chat_id.to_string())
        .part(field, part);
    if let Some(ref cap) = media.caption {
        form = form.text("caption", cap.clone());
    }
    let _ = http
        .post(format!("{base}/{endpoint}"))
        .multipart(form)
        .send()
        .await?;
    Ok(())
}

async fn download_tg_file(
    http: &Client,
    base: &str,
    token: &str,
    file_id: &str,
    blobs_dir: &Path,
) -> anyhow::Result<String> {
    let meta: Value = http
        .get(format!("{base}/getFile?file_id={file_id}"))
        .send()
        .await?
        .json()
        .await?;
    let file_path = meta
        .pointer("/result/file_path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing Telegram file_path"))?;
    let bytes = http
        .get(format!("https://api.telegram.org/file/bot{token}/{file_path}"))
        .send()
        .await?
        .bytes()
        .await?;
    tokio::fs::create_dir_all(blobs_dir).await?;
    let out = blobs_dir.join(format!("tg-{}.jpg", Uuid::new_v4()));
    tokio::fs::write(&out, &bytes).await?;
    Ok(out.display().to_string())
}
