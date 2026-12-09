use crate::channels::telegram_markdown::{
    CHUNK_CHARS, ensure_closed_code_fences, split_markdown_chunks, to_telegram_html,
};
use crate::channels::{
    format_question_text, parse_control_command, parse_question_reply, route_includes,
};
use crate::daemon::DaemonApp;
use kaede_core::protocol::{ChannelKind, ControlCommand, ImageAttachment, MediaDelivery, ServerEvent};
use reqwest::{Client, multipart};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use uuid::Uuid;

/// Frames del indicador de progreso. Braille porque ocupa una sola celda y no
/// cambia el ancho de la linea al animar, asi que el mensaje no "baila" en cada
/// edicion.
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Actividad actual del turno, para la linea de estado del borrador.
#[derive(Clone, Debug)]
enum Activity {
    Thinking,
    Tool(String),
    Writing,
}

impl Activity {
    fn label(&self) -> String {
        match self {
            Activity::Thinking => "pensando".to_string(),
            Activity::Tool(name) => format!("usando {}", short_tool_name(name)),
            Activity::Writing => "escribiendo".to_string(),
        }
    }
}

/// `mcp__codebase_memory__search_graph` -> `search_graph`.
fn short_tool_name(name: &str) -> String {
    name.rsplit("__").next().unwrap_or(name).to_string()
}

fn format_elapsed(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m{:02}s", secs / 60, secs % 60)
    }
}

struct ActiveDraft {
    chat_id: i64,
    message_id: Option<i64>,
    buf: String,
    last_edit: Instant,
    started: Instant,
    activity: Activity,
    tick: usize,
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
                                started: Instant::now(),
                                activity: Activity::Thinking,
                                tick: 0,
                            },
                        );
                    }
                    ServerEvent::TextDelta { run_id, delta, .. } => {
                        let mut guard = out_drafts.lock().await;
                        let Some(draft) = guard.get_mut(&run_id) else {
                            continue;
                        };
                        draft.buf.push_str(&delta);
                        draft.activity = Activity::Writing;
                        if draft.buf.len() >= 24 && draft.last_edit.elapsed() >= edit_interval {
                            let preview = render_preview(draft);
                            if let Some(mid) = draft.message_id {
                                let _ = edit_html(&out_http, &out_base, draft.chat_id, mid, &preview).await;
                            } else if let Ok(mid) =
                                send_html(&out_http, &out_base, draft.chat_id, &preview).await
                            {
                                draft.message_id = Some(mid);
                            }
                            draft.last_edit = Instant::now();
                            draft.tick = draft.tick.wrapping_add(1);
                        }
                    }
                    ServerEvent::ToolStart { run_id, name, .. } => {
                        let mut guard = out_drafts.lock().await;
                        let Some(draft) = guard.get_mut(&run_id) else {
                            continue;
                        };
                        draft.activity = Activity::Tool(name);
                        // El cambio de actividad se refleja de inmediato: es la
                        // senal de que el turno avanza aunque no llegue texto.
                        if draft.last_edit.elapsed() >= edit_interval {
                            let preview = render_preview(draft);
                            if let Some(mid) = draft.message_id {
                                let _ = edit_html(&out_http, &out_base, draft.chat_id, mid, &preview).await;
                            } else if let Ok(mid) =
                                send_html(&out_http, &out_base, draft.chat_id, &preview).await
                            {
                                draft.message_id = Some(mid);
                            }
                            draft.last_edit = Instant::now();
                            draft.tick = draft.tick.wrapping_add(1);
                        }
                    }
                    ServerEvent::ToolResult { run_id, .. } => {
                        let mut guard = out_drafts.lock().await;
                        if let Some(draft) = guard.get_mut(&run_id) {
                            draft.activity = Activity::Thinking;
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
                    ServerEvent::QuestionPrompt {
                        session_id,
                        question,
                    } => {
                        if let Some(chat_id) = resolve_target_chat(&out_app, &session_id) {
                            let msg = format_question_text(&question);
                            let _ = send_plain(&out_http, &out_base, chat_id, &msg).await;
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
            let active_session = match app.resolve_peer_session(
                ChannelKind::Telegram,
                &peer_key,
                &app.cfg.channels.telegram.default_session,
            ) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!(error = %err, "failed to resolve telegram session");
                    continue;
                }
            };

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
                        "Session: {}\nMode: {}\nCWD: {}\nModel: {}\nRoute: {:?}\nSteps: {}/{}\nCache hit: {:.1}%",
                        s.id,
                        s.mode.as_str(),
                        s.cwd,
                        s.model,
                        s.route,
                        s.steps.iter().filter(|st| matches!(st.status, kaede_core::protocol::StepStatus::Done)).count(),
                        s.steps.len(),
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
                        .take(12)
                        .map(|s| {
                            let mark = if s.id == active_session { "* " } else { "  " };
                            format!("{mark}{} ({} msgs, {})", s.id, s.message_count, s.cwd)
                        })
                        .collect();
                    let _ = send_plain(&http, &base, chat_id, &lines.join("\n")).await;
                }
                continue;
            }
            if text.starts_with("/tasks") {
                if let Ok(Some(s)) = app.store.get_session(&active_session) {
                    let subs = app.list_subagents_for_session(&active_session).await;
                    let jobs = app.list_background_tasks_for_session(&active_session).await;
                    let mut out = vec![format!("Session: {}", s.id)];
                    if !s.steps.is_empty() {
                        out.push("Steps:".to_string());
                        for st in &s.steps {
                            out.push(format!("  {} {}", st.status.symbol(), st.title));
                        }
                    }
                    if !subs.is_empty() {
                        out.push("Subagents:".to_string());
                        for sub in subs {
                            out.push(format!("  {} [{}] {:?}", sub.role, sub.type_name, sub.status));
                        }
                    }
                    if !jobs.is_empty() {
                        out.push("Background tasks:".to_string());
                        for j in jobs {
                            out.push(format!("  {} running={} ({}s) {}", j.id, j.running, j.elapsed_secs, j.command));
                        }
                    }
                    if out.len() == 1 {
                        out.push("No active steps, subagents, or background tasks.".to_string());
                    }
                    let _ = send_plain(&http, &base, chat_id, &out.join("\n")).await;
                }
                continue;
            }
            if text.starts_with("/unbind") {
                let _ = app.store.remove_channel_binding(ChannelKind::Telegram, &peer_key);
                let _ = send_plain(
                    &http,
                    &base,
                    chat_id,
                    "Session unbound. Next message will start in a clean fresh session.",
                )
                .await;
                continue;
            }

            if let Some(cmd) = parse_control_command(&text) {
                match app
                    .handle_command(&active_session, cmd.clone(), ChannelKind::Telegram)
                    .await
                {
                    Ok(reply) => {
                        match cmd {
                            ControlCommand::SwitchSession { session_id } => {
                                let _ = app.store.set_channel_binding(
                                    ChannelKind::Telegram,
                                    &peer_key,
                                    &session_id,
                                    true,
                                );
                            }
                            ControlCommand::NewSession { .. } => {
                                if let Some(start) = reply.find('\'')
                                    && let Some(end) = reply[start + 1..].find('\'')
                                {
                                    let new_id = &reply[start + 1..start + 1 + end];
                                    let _ = app.store.set_channel_binding(
                                        ChannelKind::Telegram,
                                        &peer_key,
                                        new_id,
                                        false,
                                    );
                                }
                            }
                            _ => {}
                        }
                        let _ = send_plain(&http, &base, chat_id, &reply).await;
                    }
                    Err(err) => {
                        let _ = send_plain(&http, &base, chat_id, &format!("Error: {err:#}")).await;
                    }
                }
                continue;
            }

            // If this session has a pending `ask_question`, treat non-command text as the answer.
            if let Some(pq) = app.get_pending_question(&active_session).await {
                let (answers, custom) = parse_question_reply(&pq, &text);
                match app
                    .resolve_question(&active_session, &pq.id, answers, custom)
                    .await
                {
                    Ok(summary) => {
                        let _ = send_plain(&http, &base, chat_id, &format!("Recorded answer:\n{summary}")).await;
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

/// Construye el frame de streaming que se muestra mientras el turno corre.
///
/// Formato: una linea de estado con spinner, actividad y tiempo transcurrido,
/// y debajo el texto acumulado. El spinner se quita antes de cerrar el fence
/// abierto: si se cierra primero, el cursor queda DENTRO del bloque de codigo
/// y el siguiente frame deja de ser prefijo del anterior, lo que obliga a
/// Telegram a reescribir el mensaje entero en cada tick.
fn render_preview(draft: &ActiveDraft) -> String {
    let frame = SPINNER[draft.tick % SPINNER.len()];
    let status = format!(
        "{frame} {} · {}",
        draft.activity.label(),
        format_elapsed(draft.started.elapsed())
    );

    // Se conserva la cola: en un turno largo lo relevante es lo ultimo escrito.
    let body = tail_chars(&draft.buf, 3400);
    let body = ensure_closed_code_fences(&body);
    let body = to_telegram_html(&body);

    if body.trim().is_empty() {
        format!("<i>{}</i>", escape_status(&status))
    } else {
        format!("<i>{}</i>\n\n{}", escape_status(&status), body)
    }
}

fn escape_status(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn tail_chars(text: &str, max: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max {
        return text.to_string();
    }
    let mut s: String = chars[chars.len() - max..].iter().collect();
    // Cortar en el primer salto de linea evita empezar a media palabra.
    if let Some(pos) = s.find('\n') {
        s = s[pos + 1..].to_string();
    }
    s.insert_str(0, "…\n");
    s
}

async fn deliver_final_text(
    http: &Client,
    base: &str,
    chat_id: i64,
    draft_msg_id: Option<i64>,
    text: &str,
) {
    // Se trocea el Markdown, no el HTML: cortar el HTML puede partir una
    // etiqueta por la mitad y la Bot API rechaza el mensaje.
    let chunks = split_markdown_chunks(text, CHUNK_CHARS);
    for (idx, chunk) in chunks.iter().enumerate() {
        let html = to_telegram_html(chunk);
        if idx == 0
            && let Some(mid) = draft_msg_id
            && edit_html(http, base, chat_id, mid, &html).await.is_ok()
        {
            continue;
        }
        if let Err(err) = send_html(http, base, chat_id, &html).await {
            tracing::warn!(chat_id, error = %err, "Telegram send_html failed");
        }
    }
}

/// Envia un mensaje con formato HTML.
///
/// Si la Bot API rechaza las entidades (400 "can't parse entities"), reintenta
/// como texto plano quitando las etiquetas: es preferible perder el formato a
/// perder la respuesta entera.
async fn send_html(http: &Client, base: &str, chat_id: i64, html: &str) -> anyhow::Result<i64> {
    match send_message(http, base, chat_id, html, Some("HTML")).await {
        Ok(mid) => Ok(mid),
        Err(err) if is_entity_error(&err) => {
            tracing::warn!(chat_id, "HTML rechazado por la Bot API, reintentando en plano");
            send_message(http, base, chat_id, &strip_tags(html), None).await
        }
        Err(err) => Err(err),
    }
}

async fn edit_html(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    html: &str,
) -> anyhow::Result<()> {
    match edit_message(http, base, chat_id, message_id, html, Some("HTML")).await {
        Ok(()) => Ok(()),
        Err(err) if is_entity_error(&err) => {
            edit_message(http, base, chat_id, message_id, &strip_tags(html), None).await
        }
        Err(err) => Err(err),
    }
}

/// Detecta el rechazo de entidades de la Bot API.
///
/// El codigo HTTP es 400 y el cuerpo trae "can't parse entities"; se comprueban
/// ambos porque un 400 por otra causa no debe degradar el formato.
fn is_entity_error(err: &anyhow::Error) -> bool {
    let msg = err.to_string();
    msg.contains("can't parse entities")
        || msg.contains("can't find end tag")
        || msg.contains("Unsupported start tag")
        || msg.contains("can't parse")
}

/// Quita las etiquetas HTML para el reintento en plano.
fn strip_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
}

async fn send_message(
    http: &Client,
    base: &str,
    chat_id: i64,
    text: &str,
    parse_mode: Option<&str>,
) -> anyhow::Result<i64> {
    let mut payload = json!({
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": true
    });
    if let Some(mode) = parse_mode {
        payload["parse_mode"] = json!(mode);
    }
    let resp = http
        .post(format!("{base}/sendMessage"))
        .json(&payload)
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

async fn edit_message(
    http: &Client,
    base: &str,
    chat_id: i64,
    message_id: i64,
    text: &str,
    parse_mode: Option<&str>,
) -> anyhow::Result<()> {
    let mut payload = json!({
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "disable_web_page_preview": true
    });
    if let Some(mode) = parse_mode {
        payload["parse_mode"] = json!(mode);
    }
    let resp = http
        .post(format!("{base}/editMessageText"))
        .json(&payload)
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() || val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        anyhow::bail!("Telegram editMessageText failed ({status}): {val}");
    }
    Ok(())
}

async fn send_plain(http: &Client, base: &str, chat_id: i64, text: &str) -> anyhow::Result<i64> {
    send_message(http, base, chat_id, text, None).await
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

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(buf: &str, activity: Activity) -> ActiveDraft {
        ActiveDraft {
            chat_id: 1,
            message_id: None,
            buf: buf.to_string(),
            last_edit: Instant::now(),
            started: Instant::now(),
            activity,
            tick: 0,
        }
    }

    #[test]
    fn preview_shows_status_and_body() {
        let d = draft("**hola**", Activity::Writing);
        let out = render_preview(&d);
        assert!(out.starts_with("<i>⠋ escribiendo · 0s</i>"), "got: {out}");
        assert!(out.contains("<b>hola</b>"), "got: {out}");
    }

    #[test]
    fn preview_without_body_is_status_only() {
        let d = draft("", Activity::Thinking);
        let out = render_preview(&d);
        assert_eq!(out, "<i>⠋ pensando · 0s</i>");
    }

    #[test]
    fn preview_keeps_tail_of_long_text() {
        let long = format!("{}\nfinal", "x".repeat(5000));
        let d = draft(&long, Activity::Writing);
        let out = render_preview(&d);
        assert!(out.contains("final"));
        assert!(out.chars().count() < 4000);
    }

    #[test]
    fn preview_closes_open_fence() {
        let d = draft("```rust\nlet x = 1;", Activity::Writing);
        let out = render_preview(&d);
        assert!(out.contains("</code></pre>"), "got: {out}");
    }

    #[test]
    fn spinner_advances_with_tick() {
        let mut d = draft("x", Activity::Writing);
        let a = render_preview(&d);
        d.tick = 1;
        let b = render_preview(&d);
        assert_ne!(a, b);
    }

    #[test]
    fn tool_name_is_shortened() {
        assert_eq!(short_tool_name("mcp__codebase_memory__search_graph"), "search_graph");
        assert_eq!(short_tool_name("bash"), "bash");
    }

    #[test]
    fn elapsed_formats_minutes() {
        assert_eq!(format_elapsed(Duration::from_secs(45)), "45s");
        assert_eq!(format_elapsed(Duration::from_secs(125)), "2m05s");
    }

    #[test]
    fn strip_tags_removes_markup() {
        assert_eq!(
            strip_tags("<b>a</b> &lt;b&gt; <pre><code class=\"language-rust\">x</code></pre>"),
            "a <b> x"
        );
    }

    #[test]
    fn entity_error_is_detected() {
        let e = anyhow::anyhow!(
            "Telegram sendMessage failed (400 Bad Request): {{\"ok\":false,\"description\":\"Bad Request: can't parse entities: Unsupported start tag\"}}"
        );
        assert!(is_entity_error(&e));
        let other = anyhow::anyhow!("Telegram sendMessage failed (429): too many requests");
        assert!(!is_entity_error(&other));
    }
}
