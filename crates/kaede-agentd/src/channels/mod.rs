pub mod discord;
pub mod telegram;
pub mod telegram_markdown;
pub mod whatsapp;

use kaede_core::protocol::{ChannelKind, ControlCommand, RouteTarget, SessionMode};
use std::collections::HashMap;
use std::hash::Hash;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Hard cap for a single inbound attachment across messaging channels.
pub const MAX_ATTACHMENT_BYTES: u64 = 20 * 1024 * 1024;
/// Files above this size are not auto-read into the prompt; the agent gets the path instead.
pub const MAX_AUTO_READ_BYTES: u64 = 256 * 1024;
/// Character budget for auto-read text attachments.
pub const MAX_AUTO_READ_CHARS: usize = 20_000;

pub const THINKING_VERBS: [&str; 6] = [
    "analizando",
    "razonando",
    "procesando",
    "reflexionando",
    "calculando",
    "sintetizando",
];

pub fn format_channel_label(channel: ChannelKind) -> &'static str {
    match channel {
        ChannelKind::Tui | ChannelKind::Cli => "Consola",
        ChannelKind::Telegram => "Telegram",
        ChannelKind::Discord => "Discord",
        ChannelKind::WhatsApp => "WhatsApp",
        ChannelKind::Cron => "Programado",
        ChannelKind::Subagent => "Subagente",
        ChannelKind::System => "Sistema",
    }
}

pub fn short_tool_name(name: &str) -> String {
    name.rsplit("__").next().unwrap_or(name).to_string()
}

pub fn tool_action_verb(name: &str) -> &'static str {
    let short = short_tool_name(name);
    match short.as_str() {
        "bash" | "shell" | "run_command" => "Ejecutando",
        "read_file" | "get_code_snippet" => "Leyendo",
        "view_image" => "Inspeccionando imagen",
        "edit_file" | "write_file" => "Editando",
        "grep_search" | "find_files" | "search_code" | "search_graph" | "get_architecture"
        | "trace_path" | "query_graph" => "Buscando",
        s if s.starts_with("memory_") => "Consultando memoria",
        "web_fetch" | "search_web" => "Consultando web",
        "send_media" => "Enviando archivo",
        "update_steps" => "Actualizando plan",
        "rename_session" => "Renombrando sesión",
        "invoke_subagent" | "parallel_tasks" => "Delegando",
        _ => "Usando",
    }
}

pub fn clip_inline_preview(text: &str, max_chars: usize) -> String {
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for (idx, ch) in single_line.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Human-readable duration for scheduler listings ("3 días 4 h", "12 min").
pub fn format_duration_human(secs: i64) -> String {
    let secs = secs.max(0);
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let mins = (secs % 3_600) / 60;
    if days > 0 {
        if hours > 0 {
            format!("{days}d {hours}h")
        } else {
            format!("{days}d")
        }
    } else if hours > 0 {
        format!("{hours}h {mins}m")
    } else {
        format!("{mins}m")
    }
}

/// Render the schedule list as plain text, shared by every chat channel.
///
/// `markdown` switches the id/prompt wrapping between backticks (Discord) and
/// plain quotes (WhatsApp), since only some channels render inline code.
pub fn format_schedules_text(jobs: &[kaede_core::store::ScheduledJob], markdown: bool) -> String {
    if jobs.is_empty() {
        return "No hay tareas programadas activas.".to_string();
    }
    let now = chrono::Utc::now().timestamp();
    let wrap = |s: &str| {
        if markdown {
            format!("`{s}`")
        } else {
            format!("«{s}»")
        }
    };
    let mut lines = vec![format!("Tareas programadas activas ({})", jobs.len())];
    for job in jobs {
        let when = if job.state == kaede_core::store::ScheduleState::Running {
            "en ejecución ahora".to_string()
        } else {
            let delta = job.next_run_epoch - now;
            if delta <= 0 {
                format!("vencida hace {}", format_duration_human(-delta))
            } else {
                format!("en {}", format_duration_human(delta))
            }
        };
        let cadence = if let Some(ref expr) = job.cron_expr {
            format!("cron {}", wrap(expr))
        } else if let Some(iv) = job.interval_secs {
            format!("cada {}", format_duration_human(iv))
        } else {
            "una sola vez".to_string()
        };
        lines.push(format!(
            "{} {} · {} · {} · {}",
            job.state.symbol(),
            wrap(&job.id),
            job.state.as_str(),
            cadence,
            when
        ));
        lines.push(format!(
            "   {}",
            clip_inline_preview(&job.prompt, 110)
        ));
        if let Some(ref err) = job.last_error {
            lines.push(format!(
                "   último error (intento {}): {}",
                job.attempts,
                clip_inline_preview(err, 110)
            ));
        }
    }
    lines.push(String::new());
    lines.push("Cancela con /schedule cancel <id>".to_string());
    lines.join("\n")
}

pub fn extract_tool_command_preview(name: &str, raw: &str) -> String {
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
            return format!("{n} pasos");
        }
    }
    trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(180)
        .collect()
}

pub fn format_elapsed(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{secs}s")
    } else {
        format!("{}m{:02}s", secs / 60, secs % 60)
    }
}

/// Sanitize a user-supplied file name so it is safe to echo into prompts and logs.
pub fn sanitize_file_name(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let cleaned: String = base
        .chars()
        .map(|c| if c.is_control() { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "attachment".to_string()
    } else {
        trimmed.chars().take(120).collect()
    }
}

/// Map a document MIME type to a file extension when the filename has none.
pub fn ext_from_mime(mime: &str) -> Option<&'static str> {
    let m = mime.split(';').next().unwrap_or(mime).trim().to_ascii_lowercase();
    Some(match m.as_str() {
        "application/x-bittorrent" => "torrent",
        "application/zip" => "zip",
        "application/x-7z-compressed" => "7z",
        "application/x-rar-compressed" | "application/vnd.rar" => "rar",
        "application/gzip" | "application/x-gzip" => "gz",
        "application/x-tar" => "tar",
        "application/pdf" => "pdf",
        "application/json" => "json",
        "application/xml" | "text/xml" => "xml",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "application/vnd.ms-powerpoint" => "ppt",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation" => "pptx",
        "text/plain" => "txt",
        "text/csv" => "csv",
        "text/markdown" => "md",
        "text/html" => "html",
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "audio/mpeg" => "mp3",
        "audio/ogg" => "ogg",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/mp4" => "m4a",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "video/quicktime" => "mov",
        _ => return None,
    })
}

/// True when a MIME type is textual and safe to inline into the prompt.
pub fn is_textual_mime(mime: &str) -> bool {
    let m = mime.split(';').next().unwrap_or(mime).trim().to_ascii_lowercase();
    m.starts_with("text/")
        || matches!(
            m.as_str(),
            "application/json"
                | "application/xml"
                | "application/x-yaml"
                | "application/yaml"
                | "application/toml"
                | "application/x-sh"
                | "application/javascript"
                | "application/x-python"
                | "application/sql"
        )
}

/// Read a small text attachment so the model sees the content without an extra tool call.
pub async fn auto_read_text(path: &Path) -> Option<String> {
    let meta = tokio::fs::metadata(path).await.ok()?;
    if meta.len() > MAX_AUTO_READ_BYTES {
        return None;
    }
    let raw = tokio::fs::read(path).await.ok()?;
    if raw.contains(&0) {
        return None;
    }
    let text = String::from_utf8_lossy(&raw).to_string();
    let mut clipped: String = text.chars().take(MAX_AUTO_READ_CHARS).collect();
    if text.chars().count() > MAX_AUTO_READ_CHARS {
        clipped.push_str("\n[... truncated ...]");
    }
    Some(clipped)
}

/// Split Markdown into chunks <= `max_chars`, breaking single long lines cleanly too.
pub fn split_markdown_strict(md: &str, max_chars: usize) -> Vec<String> {
    let cap = max_chars.max(256);
    let mut out = Vec::new();
    for piece in telegram_markdown::split_markdown_chunks(md, cap) {
        if piece.chars().count() <= cap {
            out.push(piece);
            continue;
        }
        let mut cur = String::new();
        for ch in piece.chars() {
            if cur.chars().count() >= cap {
                out.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
        }
        if !cur.trim().is_empty() {
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

pub fn load_persisted_cooldowns<K, F>(
    store: &kaede_core::store::StateStore,
    prefix: &str,
    mut parse_key: F,
) -> HashMap<K, Instant>
where
    K: Eq + Hash,
    F: FnMut(&str) -> Option<K>,
{
    let mut map = HashMap::new();
    let now_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(entries) = store.list_kv_prefix(prefix) {
        for (k, v) in entries {
            if let Some(raw_id) = k.strip_prefix(prefix)
                && let (Some(parsed_key), Ok(until_epoch)) = (parse_key(raw_id), v.parse::<u64>())
            {
                if until_epoch > now_epoch {
                    let rem = (until_epoch - now_epoch).min(3600);
                    map.insert(parsed_key, Instant::now() + Duration::from_secs(rem));
                } else {
                    let _ = store.delete_kv(&k);
                }
            }
        }
    }
    map
}

pub fn persist_cooldown(store: &kaede_core::store::StateStore, key: &str, wait_secs: u64) {
    let now_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = store.set_kv(key, &(now_epoch + wait_secs).to_string());
}

/// Shared slash-command parser for Telegram, WhatsApp, and CLI/TUI hot session controls.
pub fn parse_control_command(text: &str) -> Option<ControlCommand> {
    let trimmed = text.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let cmd = parts.next()?.split('@').next()?.to_lowercase();
    let arg = parts.next().map(str::trim).unwrap_or("");

    match cmd.as_str() {
        "/resume" | "/session" | "/attach" | "/switch" | "/bind" if !arg.is_empty() => {
            Some(ControlCommand::SwitchSession {
                session_id: arg.to_string(),
            })
        }
        "/new" | "/clear" => Some(ControlCommand::NewSession {
            session_id: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
            cwd: None,
        }),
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
        "/reasoning" | "/effort" => Some(ControlCommand::SetReasoning {
            effort: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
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
                "origin" | "origin_plus_tui" => RouteTarget::OriginPlusTui,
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
        "/mcp" => Some(parse_mcp_command(arg)),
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

/// Parse `/mcp` subcommands: `list`, `add <name> <command> [args...]`, `remove <name>`, `reload [name]`.
pub fn parse_mcp_command(arg: &str) -> ControlCommand {
    let mut parts = arg.split_whitespace();
    let sub = parts.next().unwrap_or("list").to_lowercase();
    match sub.as_str() {
        "add" => {
            let name = parts.next().unwrap_or("").to_string();
            let command = parts.next().unwrap_or("").to_string();
            let args: Vec<String> = parts.map(str::to_string).collect();
            ControlCommand::McpAdd {
                name,
                command,
                args,
                env: Default::default(),
                deferred: None,
                timeout_secs: None,
                persist: true,
            }
        }
        "remove" | "rm" | "del" => ControlCommand::McpRemove {
            name: parts.next().unwrap_or("").to_string(),
            persist: true,
        },
        "reload" | "restart" | "reconnect" => ControlCommand::McpReload {
            name: parts.next().unwrap_or("").to_string(),
        },
        _ => ControlCommand::McpList,
    }
}

/// Format an interactive multiple-choice prompt for text channels (Telegram / WhatsApp).
pub fn format_question_text(q: &kaede_core::protocol::PendingQuestion) -> String {
    let mut out = vec!["Pregunta pendiente del agente:".to_string()];
    if let Some(ref ctx) = q.context
        && !ctx.trim().is_empty()
    {
        out.push(format!("\nContexto: {}", ctx.trim()));
    }
    for (qi, item) in q.questions.iter().enumerate() {
        if q.questions.len() > 1 {
            out.push(format!("\n{}. {}", qi + 1, item.question));
        } else {
            out.push(format!("\n{}", item.question));
        }
        for (oi, opt) in item.options.iter().enumerate() {
            out.push(format!("  [{}] {}", oi + 1, opt));
        }
        if item.is_multi_select {
            out.push("  (Puedes elegir varios separados por coma, ej: 1,2)".to_string());
        }
    }
    out.push("\nResponde con el número (ej: 1 o 1,2) o escribe una respuesta libre.".to_string());
    out.join("\n")
}

/// Parse a user text response into option indices (1-based input -> 0-based indices) or custom text.
pub fn parse_question_reply(
    q: &kaede_core::protocol::PendingQuestion,
    reply: &str,
) -> (Vec<Vec<usize>>, Option<String>) {
    let trimmed = reply.trim();
    if q.questions.len() == 1 {
        let max_opt = q.questions[0].options.len();
        let nums: Option<Vec<usize>> = trimmed
            .split([',', ' '])
            .filter(|s| !s.is_empty())
            .map(|tok| {
                tok.parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1 && n <= max_opt)
                    .map(|n| n - 1)
            })
            .collect();
        if let Some(indices) = nums
            && !indices.is_empty()
        {
            return (vec![indices], None);
        }
    } else if !q.questions.is_empty() {
        // Explicit group separators (`;` or newlines) allow multi-select inside multi-question prompts.
        if trimmed.contains(';') || trimmed.contains('\n') {
            let groups: Vec<&str> = trimmed
                .split([';', '\n'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if groups.len() == q.questions.len() {
                let mut per_q = Vec::with_capacity(q.questions.len());
                let mut all_ok = true;
                for (qi, group) in groups.iter().enumerate() {
                    let max_opt = q.questions[qi].options.len();
                    let idxs: Option<Vec<usize>> = group
                        .split([',', ' '])
                        .filter(|s| !s.is_empty())
                        .map(|tok| {
                            tok.parse::<usize>()
                                .ok()
                                .filter(|&n| n >= 1 && n <= max_opt)
                                .map(|n| n - 1)
                        })
                        .collect();
                    if let Some(mut v) = idxs
                        && !v.is_empty()
                    {
                        if !q.questions[qi].is_multi_select && v.len() > 1 {
                            all_ok = false;
                            break;
                        }
                        v.sort_unstable();
                        v.dedup();
                        per_q.push(v);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    return (per_q, None);
                }
            }
        }
        let toks: Vec<&str> = trimmed.split([',', ' ', ';']).filter(|s| !s.is_empty()).collect();
        if toks.len() == q.questions.len() {
            let mut per_q = Vec::with_capacity(q.questions.len());
            let mut all_ok = true;
            for (qi, tok) in toks.iter().enumerate() {
                let max_opt = q.questions[qi].options.len();
                if let Some(idx) = tok.parse::<usize>().ok().filter(|&n| n >= 1 && n <= max_opt) {
                    per_q.push(vec![idx - 1]);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return (per_q, None);
            }
        }
    }
    (Vec::new(), Some(trimmed.to_string()))
}

/// Check whether a channel should receive final responses for a given route policy.
pub fn route_includes(route: &RouteTarget, target: ChannelKind, origin: ChannelKind) -> bool {
    match route {
        RouteTarget::All => true,
        RouteTarget::OriginPlusTui => target == origin || target == ChannelKind::Tui,
        RouteTarget::Channels { channels } => channels.contains(&target),
        RouteTarget::TuiOnly => target == ChannelKind::Tui,
    }
}

/// Map a platform channel to its storage key in `channel_bindings`.
pub fn channel_binding_key(channel: ChannelKind) -> Option<&'static str> {
    match channel {
        ChannelKind::Telegram => Some("telegram"),
        ChannelKind::Discord => Some("discord"),
        ChannelKind::WhatsApp => Some("whatsapp"),
        _ => None,
    }
}

/// Return ONLY the peers explicitly bound to `session_id` on `channel`.
/// Never falls back to any `home_*` config or persistent KV default.
pub fn resolve_bound_peers(
    app: &crate::daemon::DaemonApp,
    channel: ChannelKind,
    session_id: &str,
) -> Vec<String> {
    let Some(expected) = channel_binding_key(channel) else {
        return Vec::new();
    };
    let Ok(bindings) = app.store.list_bindings_for_session(session_id) else {
        return Vec::new();
    };
    bindings
        .into_iter()
        .filter_map(|(ch, peer)| {
            let trimmed = peer.trim();
            (ch == expected && !trimmed.is_empty()).then(|| trimmed.to_string())
        })
        .collect()
}

/// Resolve a `/resume` target (1-based session list index or explicit session ID)
/// without silently creating missing sessions on typos or out-of-range numbers.
pub fn resolve_session_target_arg(
    app: &crate::daemon::DaemonApp,
    arg: &str,
) -> anyhow::Result<String> {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Indica el ID o número de sesión (usa /sessions para listar).");
    }
    if let Ok(idx) = trimmed.parse::<usize>()
        && idx >= 1
    {
        let sessions = app.store.list_sessions()?;
        if let Some(found) = sessions.get(idx - 1) {
            return Ok(found.id.clone());
        }
        anyhow::bail!(
            "No existe la sesión #{idx} (hay {} sesiones).",
            sessions.len()
        );
    }
    if let Some(found) = app.store.get_session(trimmed)? {
        return Ok(found.id);
    }
    anyhow::bail!("No se encontró la sesión `{trimmed}`.")
}

/// Convert a past RFC3339 timestamp into an approximate `Instant` for elapsed timers.
pub fn instant_from_rfc3339(ts: &str) -> Instant {
    let now = Instant::now();
    let Ok(parsed) = chrono::DateTime::parse_from_rfc3339(ts) else {
        return now;
    };
    let delta = chrono::Utc::now().signed_duration_since(parsed.with_timezone(&chrono::Utc));
    if let Ok(dur) = delta.to_std() {
        now.checked_sub(dur).unwrap_or(now)
    } else {
        now
    }
}

fn deepest_in_progress_title(steps: &[kaede_core::protocol::StepItem]) -> Option<&str> {
    for step in steps {
        if !step.subtasks.is_empty()
            && let Some(sub) = deepest_in_progress_title(&step.subtasks)
        {
            return Some(sub);
        }
        if step.status == kaede_core::protocol::StepStatus::InProgress {
            return Some(step.title.as_str());
        }
    }
    None
}

/// Summarize completion progress across hierarchical checklist steps: `(done, total, active_step_title)`.
pub fn steps_progress_summary(
    steps: &[kaede_core::protocol::StepItem],
) -> (usize, usize, Option<&str>) {
    let stats = kaede_core::steps::tree_stats(steps);
    let active = deepest_in_progress_title(steps);
    (stats.done, stats.total, active)
}

/// Format compact inline progress badge (`paso done/total` or subtask `id · done/total`).
pub fn format_steps_badge(steps: &[kaede_core::protocol::StepItem]) -> Option<String> {
    if steps.is_empty() {
        return None;
    }
    let stats = kaede_core::steps::tree_stats(steps);
    if let Some(info) = kaede_core::steps::active_node_info(steps)
        && info.is_subtask
    {
        return Some(format!("{} · {}/{}", info.id, stats.done, stats.total));
    }
    Some(format!("paso {}/{}", stats.done, stats.total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaede_core::protocol::{PendingQuestion, QuestionSpec};

    #[test]
    fn parse_question_reply_handles_multi_select_groups() {
        let pq = PendingQuestion {
            id: "q1".into(),
            session_id: "s1".into(),
            context: None,
            questions: vec![
                QuestionSpec {
                    question: "Items?".into(),
                    options: vec!["a".into(), "b".into(), "c".into(), "d".into()],
                    is_multi_select: true,
                },
                QuestionSpec {
                    question: "Mode?".into(),
                    options: vec!["x".into(), "y".into()],
                    is_multi_select: false,
                },
            ],
            created_at: "0".into(),
        };
        assert_eq!(
            parse_question_reply(&pq, "1, 3, 4; 2"),
            (vec![vec![0, 2, 3], vec![1]], None)
        );
        assert_eq!(parse_question_reply(&pq, "2 1"), (vec![vec![1], vec![0]], None));
        // Reject multiple selections on a single-select question and pass raw text through.
        assert_eq!(
            parse_question_reply(&pq, "1; 1, 2"),
            (Vec::new(), Some("1; 1, 2".to_string()))
        );
    }
}
