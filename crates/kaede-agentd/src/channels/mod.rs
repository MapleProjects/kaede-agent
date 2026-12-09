pub mod telegram;
pub mod telegram_markdown;
pub mod whatsapp;

use kaede_core::protocol::{ChannelKind, ControlCommand, RouteTarget, SessionMode};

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
