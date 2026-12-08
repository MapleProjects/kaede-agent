pub mod telegram;
pub mod whatsapp;

use kaede_core::protocol::{ChannelKind, ControlCommand, RouteTarget};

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
        "/session" | "/attach" if !arg.is_empty() => Some(ControlCommand::SwitchSession {
            session_id: arg.to_string(),
        }),
        "/new" => Some(ControlCommand::NewSession {
            session_id: if arg.is_empty() {
                None
            } else {
                Some(arg.to_string())
            },
            cwd: None,
        }),
        "/cwd" if !arg.is_empty() => Some(ControlCommand::SetCwd {
            cwd: arg.to_string(),
        }),
        "/model" if !arg.is_empty() => Some(ControlCommand::SetModel {
            model: arg.to_string(),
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
        _ => None,
    }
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
