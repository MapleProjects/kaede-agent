use crate::channels::{
    clip_inline_preview, format_channel_label, format_elapsed, format_question_text,
    format_schedules_text, instant_from_rfc3339, parse_control_command, parse_question_reply,
    resolve_bound_peers, resolve_session_target_arg, route_includes, short_tool_name,
    steps_progress_summary,
};
use crate::daemon::DaemonApp;
use kaede_core::protocol::{ChannelKind, ControlCommand, ImageAttachment, ServerEvent};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::{Mutex, mpsc};

/// Resolve `kaede-wa-bridge` checking explicit path, sibling of current executable, `~/.local/bin`, and PATH.
pub fn resolve_bridge_bin(configured: &str) -> String {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        if p.components().count() > 1 && p.is_file() {
            return trimmed.to_string();
        }
    }
    let name = if trimmed.is_empty() { "kaede-wa-bridge" } else { trimmed };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("kaede-wa-bridge");
        if sibling.is_file() {
            return sibling.display().to_string();
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let local_bin = PathBuf::from(home).join(".local/bin/kaede-wa-bridge");
        if local_bin.is_file() {
            return local_bin.display().to_string();
        }
    }
    name.to_string()
}

pub async fn run_whatsapp_adapter(app: Arc<DaemonApp>) {
    let sock_path = app
        .cfg
        .channels
        .whatsapp
        .bridge_socket
        .clone()
        .unwrap_or_else(|| app.paths.wa_bridge_socket.clone());
    let bridge_bin = resolve_bridge_bin(&app.cfg.channels.whatsapp.bridge_bin);
    let wa_data = app.paths.wa_data_dir.clone();

    // Ensure WhatsApp Go sidecar is started if socket is not yet alive.
    if UnixStream::connect(&sock_path).await.is_err() {
        // El sidecar corre aislado del daemon: si el daemon se reinicia, el
        // bridge sigue vivo y la sesion de WhatsApp no se pierde.
        let mut cmd = kaede_tools::detach::program_command(
            &bridge_bin,
            &[
                "--socket".to_string(),
                sock_path.display().to_string(),
                "--db".to_string(),
                wa_data.join("whatsmeow.db").display().to_string(),
                "--media-dir".to_string(),
                app.paths.blobs_dir.display().to_string(),
            ],
        );
        cmd.stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(false);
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
        let bg_sessions: Arc<Mutex<HashMap<String, HashSet<String>>>> =
            Arc::new(Mutex::new(HashMap::new()));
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
        let ev_bg = Arc::clone(&bg_sessions);
        let ev_task = tokio::spawn(async move {
            loop {
                let ev = match rx_events.recv().await {
                    Ok(ev) => ev,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        tracing::warn!(lag = n, "WhatsApp event receiver lagged, continuing");
                        continue;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                };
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
                        for jid in resolve_bound_wa_jids(&ev_app, &session_id) {
                            if channel != ChannelKind::WhatsApp {
                                let preview: String = user_text.chars().take(300).collect();
                                let _ = ev_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": format!("[{}] {preview}", format_channel_label(channel))
                                }));
                            }
                            let _ = ev_tx.send(json!({ "type": "typing", "jid": jid }));
                        }
                    }
                    ServerEvent::TurnRedirected {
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
                        for jid in resolve_bound_wa_jids(&ev_app, &session_id) {
                            if channel != ChannelKind::WhatsApp {
                                let preview: String = user_text.chars().take(300).collect();
                                let _ = ev_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": format!("[{}] {preview}", format_channel_label(channel))
                                }));
                            }
                            let _ = ev_tx.send(json!({ "type": "typing", "jid": jid }));
                        }
                    }
                    ServerEvent::StepMessage {
                        session_id,
                        source_channel,
                        route,
                        text,
                        interim,
                        ..
                    } => {
                        if interim
                            || !route_includes(&route, ChannelKind::WhatsApp, source_channel)
                            || text.trim().is_empty()
                        {
                            continue;
                        }
                        for jid in resolve_bound_wa_jids(&ev_app, &session_id) {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": text
                            }));
                        }
                    }
                    ServerEvent::TurnComplete {
                        session_id,
                        source_channel,
                        route,
                        final_text,
                        media,
                        ..
                    } => {
                        let fg_jids = resolve_bound_wa_jids(&ev_app, &session_id);
                        let bg_jids: Vec<String> = {
                            let mut guard = ev_bg.lock().await;
                            let mut out = Vec::new();
                            for (jid, set) in guard.iter_mut() {
                                if set.remove(&session_id) && !fg_jids.contains(jid) {
                                    out.push(jid.clone());
                                }
                            }
                            out
                        };
                        if !route_includes(&route, ChannelKind::WhatsApp, source_channel) {
                            continue;
                        }
                        for jid in fg_jids {
                            if !final_text.trim().is_empty() {
                                let _ = ev_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": final_text
                                }));
                            }
                            for item in &media {
                                let _ = ev_tx.send(json!({
                                    "type": "send_media",
                                    "jid": jid,
                                    "path": item.path,
                                    "kind": item.kind,
                                    "caption": item.caption.as_deref().unwrap_or("")
                                }));
                            }
                        }
                        for jid in bg_jids {
                            let preview = clip_inline_preview(&final_text, 160);
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format!(
                                    "Tarea en segundo plano completada ({session_id}): {preview}\nUsa /resume {session_id} para verla completa."
                                )
                            }));
                        }
                    }
                    ServerEvent::QuestionPrompt {
                        session_id,
                        question,
                    } => {
                        let fg_jids = resolve_bound_wa_jids(&ev_app, &session_id);
                        let bg_jids: Vec<String> = {
                            let guard = ev_bg.lock().await;
                            guard
                                .iter()
                                .filter(|(jid, set)| set.contains(&session_id) && !fg_jids.contains(jid))
                                .map(|(jid, _)| jid.clone())
                                .collect()
                        };
                        for jid in fg_jids {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format_question_text(&question)
                            }));
                        }
                        for jid in bg_jids {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format!(
                                    "Pregunta pendiente en sesión en segundo plano ({session_id}). Usa /resume {session_id} para responder."
                                )
                            }));
                        }
                    }
                    ServerEvent::Error {
                        session_id,
                        message,
                    } => {
                        let fg_jids = resolve_bound_wa_jids(&ev_app, &session_id);
                        let bg_jids: Vec<String> = {
                            let mut guard = ev_bg.lock().await;
                            let mut out = Vec::new();
                            for (jid, set) in guard.iter_mut() {
                                if set.remove(&session_id) && !fg_jids.contains(jid) {
                                    out.push(jid.clone());
                                }
                            }
                            out
                        };
                        for jid in fg_jids {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format!("Error: {}", clip_inline_preview(&message, 320))
                            }));
                        }
                        for jid in bg_jids {
                            let _ = ev_tx.send(json!({
                                "type": "send_text",
                                "jid": jid,
                                "text": format!("Error en tarea en segundo plano ({session_id}): {}", clip_inline_preview(&message, 200))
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
                    let bound_session = app
                        .store
                        .get_channel_binding(ChannelKind::WhatsApp, &jid)
                        .ok()
                        .flatten();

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
                            name: std::path::Path::new(img_path)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .map(str::to_string),
                            size: std::fs::metadata(img_path).ok().map(|m| m.len()),
                        });
                    }
                    if text.is_empty() && images.is_empty() {
                        continue;
                    }
                    if text.is_empty() {
                        text = "Inspect the attached image.".to_string();
                    }

                    if text == "/sessions" || text == "/resume" || text == "/switch" || text == "/bind" {
                        let mut sections = Vec::new();
                        if let Some(ref cur) = bound_session {
                            sections.push(format_whatsapp_resume_view(&app, cur, "Sesión actual:").await);
                        }
                        let active_runs = app.list_active_runs();
                        let running_map: HashMap<&str, &kaede_core::protocol::ActiveRunInfo> = active_runs
                            .iter()
                            .map(|r| (r.session_id.as_str(), r))
                            .collect();
                        if let Ok(list) = app.store.list_sessions() {
                            let mut lines = vec!["Sesiones disponibles (usa /resume <id|número>):".to_string()];
                            for (idx, s) in list.into_iter().take(12).enumerate() {
                                let mark = match (bound_session.as_deref() == Some(s.id.as_str()), running_map.contains_key(s.id.as_str())) {
                                    (true, true) => "[actual · activa] ",
                                    (true, false) => "[actual] ",
                                    (false, true) => "[en curso] ",
                                    (false, false) => "",
                                };
                                let tasks = if s.steps.is_empty() {
                                    String::new()
                                } else {
                                    let (done, total_st, _) = steps_progress_summary(&s.steps);
                                    let pct = (done * 100) / total_st.max(1);
                                    format!(", plan {done}/{total_st} ({pct}%)")
                                };
                                lines.push(format!(
                                    "{}. {mark}{} ({} msgs{tasks}, {})",
                                    idx + 1,
                                    s.id,
                                    s.message_count,
                                    s.cwd
                                ));
                            }
                            sections.push(lines.join("\n"));
                        }
                        let _ = out_tx.send(json!({
                            "type": "send_text",
                            "jid": jid,
                            "text": sections.join("\n\n")
                        }));
                        continue;
                    }
                    if let Some(arg) = text
                        .strip_prefix("/resume ")
                        .or_else(|| text.strip_prefix("/switch "))
                        .or_else(|| text.strip_prefix("/attach "))
                        .or_else(|| text.strip_prefix("/bind "))
                    {
                        let arg = arg.trim();
                        if !arg.is_empty() {
                            match resolve_session_target_arg(&app, arg) {
                                Ok(target_id) => {
                                    let prev_sid = bound_session.clone().unwrap_or_else(|| target_id.clone());
                                    if prev_sid != target_id && app.is_session_running(&prev_sid).await {
                                        bg_sessions
                                            .lock()
                                            .await
                                            .entry(jid.clone())
                                            .or_default()
                                            .insert(prev_sid.clone());
                                    }
                                    match app
                                        .handle_command(
                                            &prev_sid,
                                            ControlCommand::SwitchSession {
                                                session_id: target_id.clone(),
                                            },
                                            ChannelKind::WhatsApp,
                                        )
                                        .await
                                    {
                                        Ok(_) => {
                                            let _ = app.store.set_channel_binding(
                                                ChannelKind::WhatsApp,
                                                &jid,
                                                &target_id,
                                                true,
                                            );
                                            bg_sessions.lock().await.entry(jid.clone()).or_default().remove(&target_id);
                                            let mut summary = format_whatsapp_resume_view(
                                                &app,
                                                &target_id,
                                                "Sesión reanudada:",
                                            )
                                            .await;
                                            if let Some(pq) = app.get_pending_question(&target_id).await {
                                                summary.push_str("\n\n");
                                                summary.push_str(&format_question_text(&pq));
                                            }
                                            let _ = out_tx.send(json!({
                                                "type": "send_text",
                                                "jid": jid,
                                                "text": summary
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
                    }
                    if text == "/tasks" {
                        let runs = app.list_active_runs();
                        let mut sections = Vec::new();
                        if let Some(ref cur) = bound_session {
                            sections.push(format_whatsapp_resume_view(&app, cur, "Sesión actual:").await);
                        }
                        if runs.is_empty() {
                            sections.push("No hay tareas activas en ejecución en el daemon.".to_string());
                        } else {
                            let mut lines = vec![format!("Ejecuciones vivas ({}):", runs.len())];
                            for r in &runs {
                                let elapsed = format_elapsed(instant_from_rfc3339(&r.started_at).elapsed());
                                let progress = if r.total_steps > 0 {
                                    let pct = (r.done_steps * 100) / r.total_steps.max(1);
                                    format!(" · plan {}/{} ({pct}%)", r.done_steps, r.total_steps)
                                } else {
                                    String::new()
                                };
                                let step_note = r
                                    .active_step_title
                                    .as_deref()
                                    .map(|st| format!(" · {}", clip_inline_preview(st, 60)))
                                    .unwrap_or_default();
                                lines.push(format!(
                                    "- {} ({}) · {} · {elapsed}{progress}{step_note}",
                                    r.title,
                                    r.session_id,
                                    format_channel_label(r.origin_channel)
                                ));
                            }
                            lines.push("Usa /resume <id> para seguir o cambiar sin cancelar.".to_string());
                            sections.push(lines.join("\n"));
                        }
                        let _ = out_tx.send(json!({
                            "type": "send_text",
                            "jid": jid,
                            "text": sections.join("\n\n")
                        }));
                        continue;
                    }
                    if text.starts_with("/schedule") || text.starts_with("/schedules") || text.starts_with("/cron") {
                        let arg = text
                            .split_once(char::is_whitespace)
                            .map(|(_, a)| a.trim())
                            .unwrap_or("");
                        let sub = arg.split_whitespace().next().unwrap_or("").to_lowercase();
                        let reply = match sub.as_str() {
                            "cancel" | "rm" | "del" => {
                                let id = arg.split_whitespace().nth(1).unwrap_or("");
                                if id.is_empty() {
                                    "Uso: /schedule cancel <id>".to_string()
                                } else {
                                    match app.store.cancel_schedule(id) {
                                        Ok(true) => {
                                            app.emit_schedules_updated();
                                            format!("Tarea programada «{id}» cancelada.")
                                        }
                                        Ok(false) => {
                                            format!("No hay ninguna tarea activa con id «{id}».")
                                        }
                                        Err(err) => format!("Error al cancelar: {err:#}"),
                                    }
                                }
                            }
                            _ => {
                                let all = sub == "all";
                                let jobs = if all {
                                    app.store.list_schedules()
                                } else {
                                    app.store.list_active_schedules()
                                };
                                match jobs {
                                    Ok(jobs) => format_schedules_text(&jobs, false),
                                    Err(err) => format!("Error al listar tareas: {err:#}"),
                                }
                            }
                        };
                        let _ = out_tx.send(json!({
                            "type": "send_text",
                            "jid": jid,
                            "text": reply
                        }));
                        continue;
                    }
                    if text.starts_with("/unbind") {
                        bg_sessions.lock().await.remove(&jid);
                        let _ = app.store.remove_channel_binding(ChannelKind::WhatsApp, &jid);
                        let _ = out_tx.send(json!({
                            "type": "send_text",
                            "jid": jid,
                            "text": "Sesión desvinculada. No recibirás mensajes de ninguna sesión hasta escribir o usar /resume."
                        }));
                        continue;
                    }
                    if text == "/new" || text.starts_with("/new ") {
                        let prev_sid = bound_session.clone().unwrap_or_else(|| "main".to_string());
                        let was_running = bound_session.is_some() && app.is_session_running(&prev_sid).await;
                        if was_running {
                            bg_sessions
                                .lock()
                                .await
                                .entry(jid.clone())
                                .or_default()
                                .insert(prev_sid.clone());
                        }
                        let arg = text.strip_prefix("/new").map(str::trim).unwrap_or("");
                        let cmd = ControlCommand::NewSession {
                            session_id: (!arg.is_empty()).then(|| arg.to_string()),
                            cwd: None,
                        };
                        match app.handle_command(&prev_sid, cmd, ChannelKind::WhatsApp).await {
                            Ok(reply) => {
                                let mut body = reply.clone();
                                if let Some(start) = reply.find('\'')
                                    && let Some(end) = reply[start + 1..].find('\'')
                                {
                                    let new_id = &reply[start + 1..start + 1 + end];
                                    let _ = app.store.set_channel_binding(
                                        ChannelKind::WhatsApp,
                                        &jid,
                                        new_id,
                                        false,
                                    );
                                }
                                if was_running {
                                    body.push_str(&format!(
                                        "\nLa sesión anterior ({prev_sid}) sigue ejecutándose en segundo plano. Usa /tasks o /resume {prev_sid}."
                                    ));
                                }
                                let _ = out_tx.send(json!({
                                    "type": "send_text",
                                    "jid": jid,
                                    "text": body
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

                    let active_session = match bound_session {
                        Some(s) => s,
                        None => match app.resolve_peer_session(
                            ChannelKind::WhatsApp,
                            &jid,
                            &app.cfg.channels.whatsapp.default_session,
                        ) {
                            Ok(s) => s,
                            Err(err) => {
                                tracing::warn!(error = %err, "failed to resolve whatsapp session");
                                continue;
                            }
                        },
                    };

                    if let Some(q) = text.strip_prefix("/btw ") {
                        let q = q.trim();
                        if !q.is_empty() {
                            let btw_app = Arc::clone(&app);
                            let btw_sid = active_session.clone();
                            let btw_tx = out_tx.clone();
                            let btw_jid = jid.clone();
                            let btw_q = q.to_string();
                            tokio::spawn(async move {
                                let msg = match btw_app.run_btw(&btw_sid, &btw_q).await {
                                    Ok(ans) => format!("/btw ({btw_q}):\n{ans}"),
                                    Err(err) => format!("Error /btw: {err:#}"),
                                };
                                let _ = btw_tx.send(json!({
                                    "type": "send_text",
                                    "jid": btw_jid,
                                    "text": msg
                                }));
                            });
                        }
                        continue;
                    }

                    if let Some(cmd) = parse_control_command(&text) {
                        match app
                            .handle_command(&active_session, cmd.clone(), ChannelKind::WhatsApp)
                            .await
                        {
                            Ok(reply) => {
                                if let ControlCommand::SwitchSession { session_id } = cmd {
                                    let _ = app.store.set_channel_binding(
                                        ChannelKind::WhatsApp,
                                        &jid,
                                        &session_id,
                                        true,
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

                    if let Some(pq) = app.get_pending_question(&active_session).await {
                        let (answers, custom) = parse_question_reply(&pq, &text);
                        let reply_msg = match app
                            .resolve_question(&active_session, &pq.id, answers, custom)
                            .await
                        {
                            Ok(summary) => format!("Recorded answer:\n{summary}"),
                            Err(err) => format!("Error: {err:#}"),
                        };
                        let _ = out_tx.send(json!({
                            "type": "send_text",
                            "jid": jid,
                            "text": reply_msg
                        }));
                        continue;
                    }

                    let run_app = Arc::clone(&app);
                    let sid = active_session.clone();
                    tokio::spawn(async move {
                        let _ = run_app
                            .submit_user_message(&sid, &text, images, ChannelKind::WhatsApp, None)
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

fn resolve_bound_wa_jids(app: &DaemonApp, session_id: &str) -> Vec<String> {
    resolve_bound_peers(app, ChannelKind::WhatsApp, session_id)
}

async fn format_whatsapp_resume_view(app: &DaemonApp, sid: &str, header: &str) -> String {
    let Ok(Some(s)) = app.store.get_session(sid) else {
        return format!("{header} {sid}");
    };
    let subs = app.list_subagents_for_session(sid).await;
    let jobs = app.list_background_tasks_for_session(sid).await;
    let active_snap = app.active_run_snapshot(sid);
    let mut lines = vec![format!(
        "{header}\n{} ({}) · {} msgs · {}",
        s.title, s.id, s.message_count, s.cwd
    )];
    if let Some(ref snap) = active_snap {
        let elapsed = format_elapsed(instant_from_rfc3339(&snap.started_at).elapsed());
        let origin = snap
            .origin_channel
            .map(format_channel_label)
            .unwrap_or("Sesión");
        let tool_tag = snap
            .active_tool_name
            .as_deref()
            .map(|t| format!(" · {}", short_tool_name(t)))
            .unwrap_or_default();
        lines.push(format!("En ejecución desde {origin} · {elapsed}{tool_tag}"));
        if !snap.live_text.trim().is_empty() {
            lines.push(format!("Borrador vivo: {}", clip_inline_preview(&snap.live_text, 220)));
        }
    }
    if !subs.is_empty() || !jobs.is_empty() {
        lines.push(format!("Activos: {} subagentes, {} procesos", subs.len(), jobs.len()));
    }
    if !s.steps.is_empty() {
        let stats = kaede_core::steps::tree_stats(&s.steps);
        let pct = (stats.done * 100) / stats.total.max(1);
        let breakdown = if stats.subtask_total > 0 {
            format!(
                " ({}/{} principales, {}/{} subtareas)",
                stats.root_done, stats.root_total, stats.subtask_done, stats.subtask_total
            )
        } else {
            String::new()
        };
        lines.push(format!("Tareas ({}/{} · {pct}%){breakdown}:", stats.done, stats.total));
        let tree = kaede_core::steps::render_tree_lines(
            &s.steps,
            &kaede_core::steps::TreeRenderOpts {
                pending_only: true,
                show_ids: false,
                show_branch_counts: true,
                max_title_chars: 64,
                max_lines: Some(60),
                max_chars: Some(2800),
            },
        );
        if tree.collapsed_done_roots > 0 {
            lines.push(format!("  ✓ {} tarea(s) principal(es) completada(s)", tree.collapsed_done_roots));
        }
        if tree.lines.is_empty() {
            lines.push("  Todas las tareas y subtareas completadas.".to_string());
        } else {
            for line in tree.lines {
                lines.push(format!("  {line}"));
            }
        }
    }
    let msgs = app.store.get_messages(sid, Some(12)).unwrap_or_default();
    let recent: Vec<_> = msgs
        .into_iter()
        .filter(|m| matches!(m.role.as_str(), "user" | "assistant") && !m.content.trim().is_empty())
        .collect();
    if !recent.is_empty() {
        lines.push("Mensajes recientes:".to_string());
        let start = recent.len().saturating_sub(4);
        for m in &recent[start..] {
            let who = if m.role == "user" { "Tú" } else { "Kaede" };
            let snippet: String = m
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(150)
                .collect();
            lines.push(format!("  {who}: {snippet}"));
        }
    }
    lines.join("\n")
}
