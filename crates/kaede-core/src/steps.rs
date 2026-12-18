//! Checklist normalization for `update_steps`.
//!
//! The checklist is the plan of record: it is rendered live in the TUI and in
//! every chat channel, and it is what the user reads to know whether the agent
//! is actually making progress. That imposes three rules this module enforces
//! in code instead of trusting the prompt:
//!
//! 1. **No hard-coded ceiling.** The old `maximum 12 steps` cap forced the
//!    model to bundle unrelated work into fat steps, which is exactly how long
//!    tasks fail. The ceiling is now configurable (`[tools] max_steps`) with a
//!    generous default and a hard safety cap.
//! 2. **Steps are outcomes, not commands.** A step titled `cargo build` or
//!    `read_file` is not a task: it is the mechanism. Titles are validated and
//!    rejected when they look like a shell command, a flag, or a tool name.
//! 3. **The last step is always the memory evaluation.** Every checklist gets a
//!    final step that forces the agent to decide what is worth persisting in
//!    Kaede Memory before closing the turn.

use crate::protocol::{StepItem, StepStatus};

/// Absolute ceiling, independent of config, so the panel stays renderable.
pub const HARD_MAX_STEPS: usize = 200;
/// Default ceiling when the config does not override it.
pub const DEFAULT_MAX_STEPS: usize = 60;
/// Default minimum plan size suggested to the model for non-trivial work.
pub const DEFAULT_MIN_PLAN_STEPS: usize = 8;
/// Longest accepted step title, in characters.
pub const MAX_TITLE_CHARS: usize = 140;

/// Title of the step the system appends to every checklist.
pub const MEMORY_STEP_TITLE: &str =
    "Evaluar memoria, credenciales y workflow (confirmar exactitud u optimizar pasos)";

/// Binaries that make a title look like a command instead of a task.
const SHELL_BINARIES: &[&str] = &[
    "adb", "apt", "apt-get", "awk", "bash", "bazel", "brew", "bun", "cargo", "cat", "cd", "chmod",
    "chown", "clippy-driver", "cmake", "cp", "curl", "deno", "df", "dig", "docker", "dpkg", "du",
    "echo", "env", "export", "fastboot", "ffmpeg", "ffprobe", "find", "fish", "flatpak", "free",
    "gdb", "gh", "git", "go", "gofmt", "grep", "head", "helm", "htop", "hyprctl", "ip", "jq",
    "journalctl", "just", "kill", "kubectl", "less", "ln", "loginctl", "ls", "lsblk", "lsof",
    "make", "mkdir", "modprobe", "mount", "mv", "mysql", "nano", "nc", "nextest", "ninja", "nmap",
    "nmcli", "node", "npm", "npx", "nvim", "nvidia-smi", "pacman", "pactl", "paru", "patch",
    "perf", "pgrep", "ping", "pip", "pip3", "pkill", "pnpm", "podman", "poetry", "poweroff",
    "prettier", "ps", "psql", "pytest", "python", "python3", "reboot", "redis-cli", "rg", "rm",
    "rsync", "rustc", "rustfmt", "rustup", "scp", "sed", "service", "sh", "shutdown", "snap",
    "sort", "source", "sqlite3", "ssh", "ss", "strace", "sudo", "systemctl", "tail", "tar", "tee",
    "timedatectl", "top", "touch", "trunk", "tsc", "udevadm", "umount", "uniq", "unzip", "uv",
    "valgrind", "vim", "vite", "wasm-pack", "wc", "wget", "wpctl", "xargs", "yarn", "yay", "yq",
    "zsh",
];

/// Native tool names: a step titled after a tool is a mechanism, not a task.
const TOOL_NAMES: &[&str] = &[
    "ask_question",
    "bash",
    "cancel_schedule",
    "credential",
    "define_subagent",
    "edit_file",
    "file_outline",
    "find_files",
    "get_architecture",
    "get_code_snippet",
    "grep_search",
    "index_repository",
    "index_status",
    "invoke_subagent",
    "json_query",
    "list_dir",
    "list_projects",
    "list_schedules",
    "manage_subagents",
    "manage_task",
    "mcp_manage",
    "memory_delete",
    "memory_recall",
    "memory_update",
    "memory_write",
    "notify_background_tasks",
    "parallel_tasks",
    "port_scan",
    "proc_inspect",
    "query_graph",
    "read_file",
    "rename_session",
    "schedule",
    "search_graph",
    "send_media",
    "send_message",
    "service_ctl",
    "sys_probe",
    "tool_call_mcp",
    "tool_search",
    "trace_path",
    "update_steps",
    "view_image",
    "web_fetch",
    "web_search",
    "workflow",
    "write_file",
];

/// How the checklist is validated and completed.
#[derive(Debug, Clone, Copy)]
pub struct StepPolicy {
    /// Maximum number of steps accepted (clamped to [`HARD_MAX_STEPS`]).
    pub max_steps: usize,
    /// Append (or move to the end) the mandatory memory-evaluation step.
    pub auto_memory_step: bool,
    /// Reject titles that look like shell commands, flags, or tool names.
    pub reject_command_steps: bool,
}

impl Default for StepPolicy {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            auto_memory_step: true,
            reject_command_steps: true,
        }
    }
}

impl StepPolicy {
    /// Ceiling actually applied, always inside `1..=HARD_MAX_STEPS`.
    pub fn effective_max(&self) -> usize {
        self.max_steps.clamp(1, HARD_MAX_STEPS)
    }
}

/// Result of normalizing a raw `update_steps` payload.
#[derive(Debug, Clone)]
pub struct NormalizedSteps {
    pub steps: Vec<StepItem>,
    /// Steps discarded because the payload exceeded the ceiling.
    pub dropped: usize,
    /// Ceiling that was applied.
    pub max_steps: usize,
    /// Whether the memory step had to be synthesized.
    pub memory_step_added: bool,
}

impl NormalizedSteps {
    /// Extra guidance appended to the tool result so the model self-corrects.
    pub fn notes(&self, min_plan_steps: usize) -> String {
        let mut out = String::new();
        if self.dropped > 0 {
            out.push_str(&format!(
                "\n[checklist] {} step(s) dropped: the ceiling is {}. Merge related work instead of listing every micro-action.",
                self.dropped, self.max_steps
            ));
        }
        if self.memory_step_added {
            out.push_str(
                "\n[checklist] A final step to evaluate Kaede Memory, Credential Vault, and Workflows was appended automatically: \
                 persist durable facts (`memory_write`/`memory_update`) or secrets (`credential`), and evaluate the workflow \
                 (if a matched workflow was 100% exact confirm via `workflow(action='record_run')`, otherwise minimize/edit steps via `workflow(action='optimize')`, \
                 or save a new repeatable flow via `workflow(action='save')`; mark `skipped` if one-off).",
            );
        }
        let actionable = self
            .steps
            .iter()
            .filter(|s| !is_memory_step(&s.title))
            .count();
        if min_plan_steps > 0 && actionable > 0 && actionable < min_plan_steps {
            out.push_str(&format!(
                "\n[checklist] Only {actionable} actionable step(s). If this task is non-trivial, split it into at least {min_plan_steps} atomic, independently verifiable steps before continuing."
            ));
        }
        out
    }
}

/// True when the title is the memory-evaluation step (ours or the model's).
pub fn is_memory_step(title: &str) -> bool {
    let t = title.to_lowercase();
    let mentions_memory = t.contains("memoria") || t.contains("memory") || t.contains("workflow") || t.contains("flujo");
    let mentions_action = t.contains("guard")
        || t.contains("evalu")
        || t.contains("persist")
        || t.contains("save")
        || t.contains("write")
        || t.contains("aprend")
        || t.contains("learn")
        || t.contains("optimiz")
        || t.contains("actualiz");
    mentions_memory && mentions_action
}

/// Normalize a title: trim, collapse whitespace, drop wrapping quotes/backticks.
pub fn sanitize_title(raw: &str) -> String {
    let mut t = raw.trim().to_string();
    for quote in ['`', '"', '\''] {
        if t.len() >= 2 && t.starts_with(quote) && t.ends_with(quote) {
            t = t[1..t.len() - 1].trim().to_string();
        }
    }
    let collapsed = t.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_end_matches(['.', ';', ',']).trim();
    let count = trimmed.chars().count();
    if count > MAX_TITLE_CHARS {
        let mut out: String = trimmed.chars().take(MAX_TITLE_CHARS).collect();
        out.push('…');
        out
    } else {
        trimmed.to_string()
    }
}

/// Heuristic: does this title describe a command/tool instead of an outcome?
///
/// Deliberately conservative on prose ("Revisar el estado de git" passes) and
/// aggressive on anything that is literally a command line.
pub fn looks_like_command(title: &str) -> bool {
    let t = title.trim();
    if t.is_empty() {
        return false;
    }
    // Shell prompt, fenced block, or a fully backticked snippet.
    if t.starts_with('$') || t.starts_with("> ") || t.starts_with('#') || t.starts_with("```") {
        return true;
    }
    if t.len() > 2 && t.starts_with('`') && t.ends_with('`') {
        return true;
    }
    // Shell operators.
    for op in ["&&", "||", " | ", "$(", "2>&1", ">>", " > ", " < ", " ; "] {
        if t.contains(op) {
            return true;
        }
    }

    let tokens: Vec<&str> = t.split_whitespace().collect();
    // CLI flags (--release, -la, -rf), ignoring signed integers like -1 or -42.
    if tokens.iter().any(|tok| {
        let tok = tok.trim_matches(|c: char| c == ',' || c == ';' || c == ')');
        if tok.starts_with("--") && tok.len() > 2 {
            return tok[2..].chars().next().is_some_and(|c| c.is_ascii_alphabetic());
        }
        tok.starts_with('-')
            && tok.len() > 1
            && tok.len() <= 5
            && tok[1..].chars().all(|c| c.is_ascii_alphabetic())
    }) {
        return true;
    }

    let normalize = |tok: &str| -> String {
        let cleaned = tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '_' && c != '-' && c != '.' && c != '/'
        });
        let lower = cleaned.to_lowercase();
        lower.rsplit('/').next().unwrap_or(&lower).to_string()
    };

    // First token is a binary or a tool name.
    if let Some(first) = tokens.first() {
        let first_norm = normalize(first);
        if SHELL_BINARIES.contains(&first_norm.as_str()) || TOOL_NAMES.contains(&first_norm.as_str()) {
            return true;
        }
    }

    // Explicit call syntax like `read_file(...)` or short command+tool (`Ejecutar read_file`).
    const LAUNCH_VERBS: &[&str] = &[
        "call", "correr", "exec", "ejecutar", "invoke", "invocar", "lanzar", "llamar", "run",
        "usar", "use",
    ];
    if tokens.iter().any(|tok| {
        let raw = tok.trim();
        raw.split('(').next().is_some_and(|name| {
            raw.contains('(') && TOOL_NAMES.contains(&normalize(name).as_str())
        })
    }) {
        return true;
    }
    if tokens.len() <= 3 && tokens.iter().any(|tok| TOOL_NAMES.contains(&normalize(tok).as_str())) {
        return true;
    }

    // Launch verb immediately before a shell binary or tool (`Ejecutar cargo build`, `run grep`).
    for pair in tokens.windows(2) {
        let head = normalize(pair[0]);
        let next = normalize(pair[1]);
        if LAUNCH_VERBS.contains(&head.as_str())
            && (SHELL_BINARIES.contains(&next.as_str()) || TOOL_NAMES.contains(&next.as_str()))
        {
            return true;
        }
    }

    // Standalone snake_case symbol/tool (1-2 tokens only) looks like a tool name, not prose.
    if tokens.len() <= 2 {
        return tokens.iter().any(|tok| {
            let tok = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            tok.len() > 3
                && tok.contains('_')
                && !tok.starts_with('_')
                && !tok.ends_with('_')
                && tok
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        });
    }

    false
}

/// Validate, dedupe, cap, and complete a raw checklist.
///
/// Returns a human-readable error (surfaced to the model as a tool failure)
/// when a step is empty or looks like a command, so the model re-plans instead
/// of silently shipping a checklist full of `cargo build` entries.
pub fn normalize_steps(
    raw: Vec<StepItem>,
    policy: &StepPolicy,
) -> Result<NormalizedSteps, String> {
    if raw.is_empty() {
        return Err("steps array cannot be empty".to_string());
    }
    let max = policy.effective_max();
    let mut cleaned: Vec<StepItem> = Vec::with_capacity(raw.len());
    let mut seen: Vec<String> = Vec::new();
    let mut memory_step: Option<StepItem> = None;

    for (idx, item) in raw.into_iter().enumerate() {
        let title = sanitize_title(&item.title);
        if title.is_empty() {
            return Err(format!("step {} has an empty title", idx + 1));
        }
        if policy.reject_command_steps && looks_like_command(&title) {
            return Err(format!(
                "step {} ('{}') is a shell command or a tool name, not a task. \
                 Rewrite every step as a natural-language outcome you can verify \
                 (what changes, or what gets confirmed), never the command used to do it. \
                 Example: instead of 'cargo build' write 'Compilar el daemon y confirmar que arranca'.",
                idx + 1,
                title
            ));
        }
        let key = title.to_lowercase();
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let step = StepItem {
            title,
            status: item.status,
        };
        if policy.auto_memory_step && is_memory_step(&step.title) {
            memory_step = Some(step);
            continue;
        }
        cleaned.push(step);
    }

    let mut dropped = 0usize;
    if cleaned.len() > max {
        dropped = cleaned.len() - max;
        cleaned.truncate(max);
    }

    let mut memory_step_added = false;
    if policy.auto_memory_step {
        let step = match memory_step {
            Some(mut s) => {
                if !matches!(s.status, StepStatus::Done | StepStatus::Skipped) {
                    s.status = StepStatus::Pending;
                }
                s
            }
            None => {
                memory_step_added = true;
                StepItem {
                    title: MEMORY_STEP_TITLE.to_string(),
                    status: StepStatus::Pending,
                }
            }
        };
        cleaned.push(step);
    }

    if cleaned.is_empty() {
        return Err("steps array cannot be empty".to_string());
    }

    Ok(NormalizedSteps {
        steps: cleaned,
        dropped,
        max_steps: max,
        memory_step_added,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(title: &str, status: StepStatus) -> StepItem {
        StepItem {
            title: title.to_string(),
            status,
        }
    }

    #[test]
    fn rejects_shell_commands_and_tool_names() {
        for bad in [
            "cargo build --release",
            "git status",
            "Ejecutar cargo build",
            "read_file",
            "Ejecutar read_file",
            "`systemctl restart kaede-agentd`",
            "$ ls -la",
            "npm run dev",
            "grep -n foo bar.rs",
            "update_steps",
        ] {
            assert!(looks_like_command(bad), "should reject: {bad}");
        }
    }

    #[test]
    fn accepts_natural_language_outcomes() {
        for good in [
            "Compilar el daemon y confirmar que arranca",
            "Revisar el estado de git",
            "Verificar que el servicio responde en el puerto 7460",
            "Documentar el nuevo límite de pasos en el README",
            "Corregir fallo en tg_outbox y evitar exit_code -1 sin señal",
            "Validar grep y timeout en el registro de herramientas",
            "Evitar kill incompleto de subprocesos tras timeout",
            MEMORY_STEP_TITLE,
        ] {
            assert!(!looks_like_command(good), "should accept: {good}");
        }
    }

    #[test]
    fn appends_memory_step_last() {
        let raw = vec![
            step("Analizar el código", StepStatus::Done),
            step("Implementar el cambio", StepStatus::InProgress),
        ];
        let out = normalize_steps(raw, &StepPolicy::default()).unwrap();
        assert_eq!(out.steps.len(), 3);
        assert!(out.memory_step_added);
        assert_eq!(out.steps.last().unwrap().title, MEMORY_STEP_TITLE);
        assert_eq!(out.steps.last().unwrap().status, StepStatus::Pending);
    }

    #[test]
    fn moves_model_memory_step_to_the_end_without_duplicating() {
        let raw = vec![
            step("Guardar en memoria lo aprendido", StepStatus::Pending),
            step("Implementar el cambio", StepStatus::InProgress),
        ];
        let out = normalize_steps(raw, &StepPolicy::default()).unwrap();
        assert_eq!(out.steps.len(), 2);
        assert!(!out.memory_step_added);
        assert!(is_memory_step(&out.steps[1].title));
    }

    #[test]
    fn respects_configurable_ceiling() {
        let raw: Vec<StepItem> = (0..80)
            .map(|i| step(&format!("Paso atómico número {i}"), StepStatus::Pending))
            .collect();
        let policy = StepPolicy {
            max_steps: 40,
            ..StepPolicy::default()
        };
        let out = normalize_steps(raw, &policy).unwrap();
        assert_eq!(out.steps.len(), 41); // 40 + memory step
        assert_eq!(out.dropped, 40);
    }

    #[test]
    fn hard_cap_wins_over_absurd_config() {
        let policy = StepPolicy {
            max_steps: 10_000,
            ..StepPolicy::default()
        };
        assert_eq!(policy.effective_max(), HARD_MAX_STEPS);
    }

    #[test]
    fn rejects_command_steps_when_enabled() {
        let raw = vec![step("cargo build", StepStatus::Pending)];
        assert!(normalize_steps(raw, &StepPolicy::default()).is_err());
    }

    #[test]
    fn dedupes_repeated_titles() {
        let raw = vec![
            step("Verificar el servicio", StepStatus::Pending),
            step("verificar el servicio", StepStatus::Done),
        ];
        let out = normalize_steps(raw, &StepPolicy::default()).unwrap();
        assert_eq!(out.steps.len(), 2); // one real step + memory step
    }

    #[test]
    fn sanitize_collapses_whitespace_and_strips_quotes() {
        assert_eq!(sanitize_title("  `Implementar   el cambio`  "), "Implementar el cambio");
        assert_eq!(sanitize_title("Verificar el servicio."), "Verificar el servicio");
    }
}
