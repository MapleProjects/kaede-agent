//! Detects shell commands that power the machine off or reboot it.
//!
//! A direct `poweroff` from `bash` kills the turn in the middle: the checklist
//! is left half-applied, the final memory step never runs, and the daemon has
//! to guess what happened. The native `system_power` tool schedules the same
//! action as a checklist step instead, so the plan survives the restart.

/// Verbs that end or restart the machine, matched as whole words.
const POWER_VERBS: &[&str] = &[
    "poweroff",
    "shutdown",
    "reboot",
    "halt",
    "kexec",
    "suspend",
    "hibernate",
];

/// Returns the offending verb when `command` would power the machine off.
///
/// The check is deliberately conservative: it looks at every command in a
/// pipeline or `&&` chain, ignores quoted text, and accepts the usual
/// `systemctl`/`loginctl` spellings. A false positive only costs a clearer
/// error message, while a false negative loses the whole turn.
pub fn forbidden_power_command(command: &str) -> Option<&'static str> {
    for segment in split_segments(command) {
        let words: Vec<&str> = segment.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        // Skip wrappers that do not change what runs.
        let mut index = 0;
        while index < words.len()
            && matches!(
                words[index],
                "sudo" | "doas" | "env" | "nohup" | "time" | "exec" | "command"
            )
        {
            index += 1;
        }
        let Some(head) = words.get(index) else {
            continue;
        };
        let head = head.rsplit('/').next().unwrap_or(head);

        // `systemctl poweroff`, `systemctl reboot`, `loginctl poweroff`.
        if matches!(head, "systemctl" | "loginctl" | "busctl") {
            for word in words.iter().skip(index + 1) {
                let verb = word.trim_start_matches('-');
                if let Some(hit) = POWER_VERBS.iter().find(|v| **v == verb) {
                    return Some(hit);
                }
            }
            continue;
        }

        // A bare `poweroff`, `reboot`, `shutdown -h now`, `halt -p`.
        if let Some(hit) = POWER_VERBS.iter().find(|v| **v == head) {
            return Some(hit);
        }
    }
    None
}

/// Split a shell line into the commands it would actually run.
///
/// Quoted strings are dropped first so `echo "reboot"` is not a reboot, then
/// the line is cut on the separators that start a new command.
fn split_segments(command: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(command.len());
    let mut quote: Option<char> = None;
    for ch in command.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None => cleaned.push(ch),
        }
    }
    cleaned
        .split(['\n', ';', '|', '&'])
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_direct_power_commands() {
        assert_eq!(forbidden_power_command("poweroff"), Some("poweroff"));
        assert_eq!(forbidden_power_command("sudo reboot"), Some("reboot"));
        assert_eq!(
            forbidden_power_command("systemctl poweroff --no-block"),
            Some("poweroff")
        );
        assert_eq!(forbidden_power_command("shutdown -h now"), Some("shutdown"));
        assert_eq!(forbidden_power_command("halt -p"), Some("halt"));
        assert_eq!(
            forbidden_power_command("cd /tmp && systemctl reboot"),
            Some("reboot")
        );
        assert_eq!(
            forbidden_power_command("echo hi; poweroff"),
            Some("poweroff")
        );
    }

    #[test]
    fn allows_reading_and_unrelated_commands() {
        assert!(forbidden_power_command("cargo build --release").is_none());
        assert!(forbidden_power_command("journalctl --list-boots").is_none());
        assert!(forbidden_power_command("systemctl status kaede-agentd").is_none());
        assert!(forbidden_power_command("systemctl restart kaede-agentd").is_none());
        // Quoted text is not a command.
        assert!(forbidden_power_command("echo \"reboot the box\"").is_none());
        assert!(forbidden_power_command("grep -rn poweroff src/").is_none());
    }
}
