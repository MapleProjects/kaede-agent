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
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// Absolute ceiling per sibling list level (`usize::MAX` = no artificial cap).
pub const HARD_MAX_STEPS: usize = usize::MAX;
/// Default ceiling per sibling list level (`0` = unlimited).
pub const DEFAULT_MAX_STEPS: usize = 0;
/// Absolute ceiling for total nodes across the tree (`usize::MAX` = no artificial cap).
pub const HARD_MAX_TOTAL_STEPS: usize = usize::MAX;
/// Default ceiling for total nodes across the entire tree (`0` = unlimited).
pub const DEFAULT_MAX_TOTAL_STEPS: usize = 0;
/// Maximum allowed nesting depth to prevent stack overflow on pathological JSON.
pub const MAX_TREE_DEPTH: usize = 64;
/// Default minimum plan size suggested to the model for non-trivial work.
pub const DEFAULT_MIN_PLAN_STEPS: usize = 8;
/// Longest accepted step title, in characters.
pub const MAX_TITLE_CHARS: usize = 140;
/// Longest accepted verification note, in characters.
pub const MAX_NOTE_CHARS: usize = 280;
/// Minimum trimmed character count for a leaf closure verification `note`.
pub const MIN_EVIDENCE_NOTE_CHARS: usize = 12;
/// Minimum trimmed character count when marking a leaf `skipped` in strict mode.
pub const MIN_SKIP_NOTE_CHARS: usize = 8;
/// Longest accepted explicit step id, in characters.
pub const MAX_ID_CHARS: usize = 32;

/// Title of the step the system appends to every checklist.
pub const MEMORY_STEP_TITLE: &str =
    "Evaluar memoria y workflow: confirmar si sirvio, guardar el flujo minimo sin pasos de relleno";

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
    "act",
    "ask_question",
    "bash",
    "cancel_schedule",
    "credential",
    "define_subagent",
    "edit_file",
    "file_outline",
    "file_symbols",
    "find_files",
    "find_symbol",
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
    "search_text",
    "see",
    "send_media",
    "send_message",
    "service_ctl",
    "sys_probe",
    "tool_call_mcp",
    "tool_search",
    "trace_path",
    "ui_key",
    "ui_mouse",
    "ui_screen",
    "ui_window",
    "update_steps",
    "view_image",
    "web",
    "web_fetch",
    "web_search",
    "workflow",
    "write_file",
];

/// How the checklist is validated and completed.
#[derive(Debug, Clone, Copy)]
pub struct StepPolicy {
    /// Maximum number of sibling steps accepted at any single level (`0` = unlimited).
    pub max_steps: usize,
    /// Maximum number of total nodes across the entire tree (`0` = unlimited).
    pub max_total_steps: usize,
    /// Append (or move to the end of root) the mandatory memory-evaluation step.
    pub auto_memory_step: bool,
    /// Reject titles that look like shell commands, flags, or tool names.
    pub reject_command_steps: bool,
    /// Enforce one active leaf at a time, no bulk `done`, sequential ordering, and evidence `note`.
    pub strict_sequential: bool,
}

impl Default for StepPolicy {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_total_steps: DEFAULT_MAX_TOTAL_STEPS,
            auto_memory_step: true,
            reject_command_steps: true,
            strict_sequential: true,
        }
    }
}

impl StepPolicy {
    /// Per-level ceiling actually applied (`0` maps to `usize::MAX`).
    pub fn effective_max(&self) -> usize {
        if self.max_steps == 0 {
            HARD_MAX_STEPS
        } else {
            self.max_steps
        }
    }

    /// Total-tree ceiling actually applied across all tasks and subtasks (`0` maps to `usize::MAX`).
    pub fn effective_total_max(&self) -> usize {
        if self.max_total_steps == 0 {
            HARD_MAX_TOTAL_STEPS
        } else {
            self.max_total_steps
        }
    }
}

/// Targeted node mutation inside [`StepCommand::UpdateNodes`].
#[derive(Debug, Clone)]
pub struct NodePatch {
    pub target: String,
    pub title: Option<String>,
    pub status: Option<StepStatus>,
    pub note: Option<String>,
    pub subtasks: Option<Vec<StepItem>>,
    pub add_subtasks: Vec<StepItem>,
    pub prepend_subtasks: bool,
}

/// Operations accepted by the `update_steps` tool and applied atomically against
/// the session's live task tree.
#[derive(Debug, Clone)]
pub enum StepCommand {
    /// Set initial tree or full updated tree (guarded against dropping unfinished roots).
    Set { steps: Vec<StepItem> },
    /// Explicitly wipe and replace an unfinished plan with a documented reason.
    Replace { steps: Vec<StepItem>, reason: String },
    /// Attach new subtasks under an existing task/subtask without touching sibling roots.
    AddSubtasks {
        parent_id: Option<String>,
        steps: Vec<StepItem>,
        prepend: bool,
    },
    /// Append or insert new root tasks without discarding existing work.
    AddTasks {
        steps: Vec<StepItem>,
        after_id: Option<String>,
    },
    /// Apply targeted patches (status, title, subtasks) by node id, path, or unique title.
    UpdateNodes { updates: Vec<NodePatch> },
    /// Remove specific obsolete or duplicate nodes by id, path, or unique title.
    RemoveNodes { ids: Vec<String> },
}

/// Summary statistics across the full recursive task/subtask tree.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepTreeStats {
    pub total: usize,
    pub done: usize,
    pub in_progress: usize,
    pub pending: usize,
    pub failed: usize,
    pub root_total: usize,
    pub root_done: usize,
    pub subtask_total: usize,
    pub subtask_done: usize,
}

/// Breadcrumb pointing to the currently active or next pending step anywhere in the tree.
#[derive(Debug, Clone)]
pub struct ActiveNodeInfo {
    pub id: String,
    pub path: String,
    pub title: String,
    pub parent_title: Option<String>,
    pub is_subtask: bool,
}

/// Single unresolved non-memory node found while auditing or preparing resume context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingNodeInfo {
    pub id: String,
    pub path: String,
    pub title: String,
    pub status: StepStatus,
    pub depth: usize,
}

/// Options controlling how [`render_tree_lines`] formats a hierarchical plan.
#[derive(Debug, Clone)]
pub struct TreeRenderOpts {
    pub pending_only: bool,
    pub show_ids: bool,
    pub show_branch_counts: bool,
    pub max_title_chars: usize,
    pub max_lines: Option<usize>,
    pub max_chars: Option<usize>,
}

impl Default for TreeRenderOpts {
    fn default() -> Self {
        Self {
            pending_only: true,
            show_ids: true,
            show_branch_counts: true,
            max_title_chars: 56,
            max_lines: None,
            max_chars: None,
        }
    }
}

/// Rendered tree output returned by [`render_tree_lines`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TreeRenderOutput {
    pub lines: Vec<String>,
    pub total_pending: usize,
    pub hidden_pending: usize,
    pub collapsed_done_roots: usize,
}

/// Result of normalizing or mutating a `update_steps` payload.
#[derive(Debug, Clone)]
pub struct NormalizedSteps {
    pub steps: Vec<StepItem>,
    /// Steps discarded because payload exceeded per-level or total ceilings.
    pub dropped: usize,
    /// Per-level ceiling that was applied.
    pub max_steps: usize,
    /// Total-tree ceiling that was applied.
    pub max_total_steps: usize,
    /// Whether the memory step had to be synthesized at the root tail.
    pub memory_step_added: bool,
    /// Parent tasks whose nested subtasks all completed while the parent stays open.
    pub resumable_parents: Vec<(String, String)>,
}

impl NormalizedSteps {
    /// Format the active single-leaf focus card so the model stays locked on one step at a time.
    pub fn format_focus_card(&self) -> String {
        if !self.resumable_parents.is_empty() {
            let (pid, ptitle) = &self.resumable_parents[0];
            return format!(
                "[ACTIVE STEP FOCUS]\n\
                 All subtasks inside [{pid}] '{ptitle}' are finished. Verify the parent outcome and close [{pid}] with `status=\"done\"` (or add more subtasks) before advancing.\n\
                 Full plan remains visible above so user clarifications can edit steps (`action=\"update\"`), prepend urgent detours (`action=\"add_subtasks\", prepend=true`), or add tasks (`action=\"add_tasks\"`)."
            );
        }
        let Some(active) = active_node_info(&self.steps) else {
            return String::new();
        };
        if is_memory_step(&active.title) {
            return format!(
                "[ACTIVE STEP FOCUS]\n\
                 All non-memory tasks are finished. Now close final step [{}] '{}'.",
                active.id, active.title
            );
        }
        let ctx = active
            .parent_title
            .as_deref()
            .map(|p| format!(" (inside '{p}')"))
            .unwrap_or_default();
        format!(
            "[ACTIVE STEP FOCUS]\n\
             Now working strictly on: [{}] '{}'{ctx}.\n\
             Do NOT close multiple leaves at once or skip ahead. Execute/verify this leaf thoroughly, then mark it `done` with a concrete `note` (>= {MIN_EVIDENCE_NOTE_CHARS} chars) to unlock the next step.\n\
             Full plan remains visible above so user clarifications can edit steps (`action=\"update\"`), prepend urgent detours (`action=\"add_subtasks\", prepend=true`), or add tasks (`action=\"add_tasks\"`).",
            active.id, active.title
        )
    }

    /// Extra guidance appended to the tool result so the model self-corrects or resumes parents.
    pub fn notes(&self, min_plan_steps: usize) -> String {
        let mut out = String::new();
        let focus = self.format_focus_card();
        if !focus.is_empty() {
            out.push('\n');
            out.push_str(&focus);
        }
        if self.dropped > 0 {
            let lvl = if self.max_steps == usize::MAX {
                "unlimited".to_string()
            } else {
                self.max_steps.to_string()
            };
            let total = if self.max_total_steps == usize::MAX {
                "unlimited".to_string()
            } else {
                self.max_total_steps.to_string()
            };
            out.push_str(&format!(
                "\n[checklist] {} step(s) dropped: per-level ceiling is {lvl} and total tree ceiling is {total}. Merge micro-actions instead of exceeding tree capacity.",
                self.dropped
            ));
        }
        if self.memory_step_added {
            out.push_str(
                "\n[checklist] A final root step to evaluate Kaede Memory and Workflows was appended automatically. Do it LAST, in one pass: \
                 (1) persist durable facts (`memory_write`/`memory_update`) or secrets (`credential`); \
                 (2) judge the workflow: if one was applied and ran 100% exact, confirm with `workflow(action='record_run')`; \
                 if it applied but needed extra or different steps, rewrite it with `workflow(action='optimize')`; \
                 if none existed and the task is repeatable, create it with `workflow(action='save')`; \
                 mark `skipped` only if the task is genuinely one-off. \
                 The saved workflow must be the SHORTEST verified path: only steps that changed the outcome, no filler steps, \
                 no exploratory or verification commands that were only needed the first time, and no step that merely repeats another.",
            );
        }
        for (pid, ptitle) in &self.resumable_parents {
            out.push_str(&format!(
                "\n[checklist resume] All subtasks inside [{pid}] '{ptitle}' are finished. Resume parent task [{pid}] or mark it `done` once verified and continue with the next remaining task."
            ));
        }
        let actionable = count_non_memory_nodes(&self.steps);
        if min_plan_steps > 0 && actionable > 0 && actionable < min_plan_steps {
            out.push_str(&format!(
                "\n[checklist] Only {actionable} actionable step(s). If this task is non-trivial, split it into at least {min_plan_steps} atomic, independently verifiable steps/subtasks before continuing."
            ));
        }
        out
    }

    /// Format a compact tree summary for the tool result showing IDs and active state.
    pub fn format_summary(&self) -> String {
        let stats = tree_stats(&self.steps);
        let pct = (stats.done * 100) / stats.total.max(1);
        let header = if stats.subtask_total > 0 {
            format!(
                "Updated task tree ({}/{} done, {pct}% | {} main, {} subtasks):",
                stats.done, stats.total, stats.root_total, stats.subtask_total
            )
        } else {
            format!(
                "Updated {} checklist steps ({}/{} done, {pct}%):",
                stats.total, stats.done, stats.total
            )
        };
        let rendered = render_tree_lines(
            &self.steps,
            &TreeRenderOpts {
                pending_only: stats.total > 28,
                show_ids: true,
                show_branch_counts: true,
                max_title_chars: 72,
                max_lines: Some(45),
                max_chars: Some(3200),
            },
        );
        if rendered.lines.is_empty() {
            header
        } else {
            format!("{header}\n{}", rendered.lines.join("\n"))
        }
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

/// Marker a power step carries in its title (see kaede_tools::power_tool).
pub const POWER_MARKER: &str = "[power]";

/// True when the title is a runtime-scheduled power step (reboot/shutdown).
///
/// Power steps are owned by the runtime: the agent never executes them, never
/// closes them and never moves them. It may only cancel them.
pub fn is_power_step(title: &str) -> bool {
    title.contains(POWER_MARKER)
}

/// True when a power step is still waiting for the runtime to execute it.
pub fn has_pending_power_step(steps: &[StepItem]) -> bool {
    steps.iter().any(|s| {
        is_power_step(&s.title) && matches!(s.status, StepStatus::Pending | StepStatus::InProgress)
    })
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
    // A short title that IS a tool name (`read_file`, `update_steps`) is a
    // mechanism, not a task. Only unambiguous tool identifiers count here:
    // names with an underscore. Single-word tool names (`web`, `see`, `act`,
    // `bash`, `schedule`, `workflow`, `credential`) are ordinary words that
    // appear in perfectly good titles — "Desplegar interfaz web" was rejected
    // because of `web`. Those are still caught when they are the FIRST token
    // (the rule above) or follow a launch verb (the rule below).
    if tokens.len() <= 3
        && tokens.iter().any(|tok| {
            let norm = normalize(tok);
            norm.contains('_') && TOOL_NAMES.contains(&norm.as_str())
        })
    {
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

/// Normalize an optional step identifier to short safe characters.
pub fn sanitize_id(raw: &str) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(MAX_ID_CHARS)
        .collect();
    if clean.is_empty() { None } else { Some(clean) }
}

fn parse_status_str(raw: &str) -> Result<StepStatus, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pending" => Ok(StepStatus::Pending),
        "in_progress" | "in-progress" | "active" => Ok(StepStatus::InProgress),
        "done" | "completed" | "complete" => Ok(StepStatus::Done),
        "skipped" | "skip" => Ok(StepStatus::Skipped),
        "failed" | "fail" => Ok(StepStatus::Failed),
        other => Err(format!("invalid step status '{other}'")),
    }
}

/// Normalize an optional verification/evidence note attached to a step.
pub fn sanitize_note(raw: &str) -> Option<String> {
    let mut t = raw.trim().to_string();
    for quote in ['`', '"', '\''] {
        if t.len() >= 2 && t.starts_with(quote) && t.ends_with(quote) {
            t = t[1..t.len() - 1].trim().to_string();
        }
    }
    let collapsed = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    let count = collapsed.chars().count();
    if count > MAX_NOTE_CHARS {
        let mut out: String = collapsed.chars().take(MAX_NOTE_CHARS).collect();
        out.push('…');
        Some(out)
    } else {
        Some(collapsed)
    }
}

/// True when a verification `note` contains concrete evidence instead of vague filler.
pub fn is_valid_evidence_note(note: Option<&str>) -> bool {
    let Some(clean) = note.and_then(sanitize_note) else {
        return false;
    };
    if clean.chars().count() < MIN_EVIDENCE_NOTE_CHARS {
        return false;
    }
    let normalized = clean
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    const VAGUE_WORDS: &[&str] = &[
        "ok",
        "listo",
        "done",
        "hecho",
        "completado",
        "completed",
        "terminado",
        "finished",
        "si",
        "yes",
        "ya",
        "verificado",
        "checked",
        "passed",
        "todo",
        "bien",
        "sin",
        "problemas",
        "error",
        "errores",
        "nada",
        "y",
        "and",
    ];
    let words: Vec<&str> = normalized.split_whitespace().collect();
    if words.len() < 2 {
        return false;
    }
    words.iter().any(|w| !VAGUE_WORDS.contains(w))
}

fn is_valid_skip_note(note: Option<&str>) -> bool {
    note.and_then(sanitize_note)
        .is_some_and(|n| n.chars().count() >= MIN_SKIP_NOTE_CHARS)
}

fn parse_step_item_json(item: &Value, depth: usize) -> Result<StepItem, String> {
    if depth >= MAX_TREE_DEPTH {
        return Err(format!(
            "task tree exceeds maximum nesting depth of {MAX_TREE_DEPTH}"
        ));
    }
    let obj = item
        .as_object()
        .ok_or_else(|| "each step must be a JSON object".to_string())?;
    reject_unknown_step_keys(
        "step",
        obj,
        &[
            "id",
            "title",
            "status",
            "note",
            "evidence",
            "verification",
            "subtasks",
            "children",
        ],
    )?;
    let title = obj
        .get("title")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| "step object missing required string 'title'".to_string())?;
    let status = match obj.get("status").and_then(|v| v.as_str()) {
        Some(s) => parse_status_str(s)?,
        None => StepStatus::Pending,
    };
    let id = obj.get("id").and_then(|v| v.as_str()).and_then(sanitize_id);
    let note = obj
        .get("note")
        .or_else(|| obj.get("evidence"))
        .or_else(|| obj.get("verification"))
        .and_then(|v| v.as_str())
        .and_then(sanitize_note);
    let raw_subs = obj
        .get("subtasks")
        .or_else(|| obj.get("children"))
        .and_then(|v| v.as_array());
    let mut subtasks = Vec::new();
    if let Some(arr) = raw_subs {
        subtasks.reserve(arr.len());
        for sub in arr {
            subtasks.push(parse_step_item_json(sub, depth + 1)?);
        }
    }
    Ok(StepItem {
        id,
        title,
        status,
        note,
        subtasks,
    })
}

fn reject_unknown_step_keys(
    kind: &str,
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
) -> Result<(), String> {
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(format!(
            "unknown parameter(s) in update_steps {kind} entry: {}. Allowed: {}.",
            unknown.join(", "),
            allowed.join(", ")
        ));
    }
    Ok(())
}

fn parse_step_array_json(arr: &[Value], depth: usize) -> Result<Vec<StepItem>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(parse_step_item_json(item, depth)?);
    }
    Ok(out)
}

impl StepCommand {
    /// Parse a raw `update_steps` JSON argument object into a structured [`StepCommand`].
    pub fn from_json(args: &Value) -> Result<Self, String> {
        let action_raw = args
            .get("action")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_else(|| {
                if args.get("updates").is_some() {
                    "update".to_string()
                } else if args.get("ids").is_some() && args.get("steps").is_none() {
                    "remove".to_string()
                } else {
                    "set".to_string()
                }
            });

        match action_raw.as_str() {
            "set" | "sync" => {
                let arr = args
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "missing required 'steps' array".to_string())?;
                Ok(Self::Set {
                    steps: parse_step_array_json(arr, 0)?,
                })
            }
            "replace" => {
                let arr = args
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "action='replace' requires 'steps' array".to_string())?;
                let reason = args
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                Ok(Self::Replace {
                    steps: parse_step_array_json(arr, 0)?,
                    reason,
                })
            }
            "add_subtasks" | "add_subtask" | "push_subtask" | "nest" => {
                let arr = args
                    .get("steps")
                    .or_else(|| args.get("subtasks"))
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        "action='add_subtasks' requires 'steps' (or 'subtasks') array".to_string()
                    })?;
                let parent_id = args
                    .get("parent_id")
                    .or_else(|| args.get("parent"))
                    .or_else(|| args.get("target"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let prepend = args
                    .get("prepend")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(Self::AddSubtasks {
                    parent_id,
                    steps: parse_step_array_json(arr, 1)?,
                    prepend,
                })
            }
            "add_tasks" | "add_task" | "append" => {
                let arr = args
                    .get("steps")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "action='add_tasks' requires 'steps' array".to_string())?;
                let after_id = args
                    .get("after_id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                Ok(Self::AddTasks {
                    steps: parse_step_array_json(arr, 0)?,
                    after_id,
                })
            }
            "update" | "patch" | "set_status" => {
                let raw_updates: Vec<Value> =
                    if let Some(arr) = args.get("updates").and_then(|v| v.as_array()) {
                        arr.clone()
                    } else if args.get("id").is_some() || args.get("target").is_some() {
                        vec![args.clone()]
                    } else {
                        return Err("action='update' requires 'updates' array".to_string());
                    };
                if raw_updates.is_empty() {
                    return Err("'updates' array cannot be empty".to_string());
                }
                let mut patches = Vec::with_capacity(raw_updates.len());
                for item in &raw_updates {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| "each update entry must be a JSON object".to_string())?;
                    reject_unknown_step_keys(
                        "update",
                        obj,
                        &[
                            "action",
                            "id",
                            "target",
                            "path",
                            "title",
                            "status",
                            "note",
                            "evidence",
                            "verification",
                            "subtasks",
                            "add_subtasks",
                            "prepend",
                        ],
                    )?;
                    let target = obj
                        .get("id")
                        .or_else(|| obj.get("target"))
                        .or_else(|| obj.get("path"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "update entry missing required 'id' target".to_string())?
                        .to_string();
                    let title = obj
                        .get("title")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let status = match obj.get("status").and_then(|v| v.as_str()) {
                        Some(s) => Some(parse_status_str(s)?),
                        None => None,
                    };
                    let note = obj
                        .get("note")
                        .or_else(|| obj.get("evidence"))
                        .or_else(|| obj.get("verification"))
                        .and_then(|v| v.as_str())
                        .and_then(sanitize_note);
                    let subtasks = match obj.get("subtasks").and_then(|v| v.as_array()) {
                        Some(arr) => Some(parse_step_array_json(arr, 1)?),
                        None => None,
                    };
                    let add_subtasks = match obj.get("add_subtasks").and_then(|v| v.as_array()) {
                        Some(arr) => parse_step_array_json(arr, 1)?,
                        None => Vec::new(),
                    };
                    let prepend_subtasks = obj
                        .get("prepend")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    patches.push(NodePatch {
                        target,
                        title,
                        status,
                        note,
                        subtasks,
                        add_subtasks,
                        prepend_subtasks,
                    });
                }
                Ok(Self::UpdateNodes { updates: patches })
            }
            "remove" | "delete" => {
                let ids: Vec<String> = args
                    .get("ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        args.get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| vec![s.trim().to_string()])
                            .unwrap_or_default()
                    });
                if ids.is_empty() {
                    return Err("action='remove' requires non-empty 'ids' array".to_string());
                }
                Ok(Self::RemoveNodes { ids })
            }
            other => Err(format!(
                "unknown update_steps action '{other}'; expected set, add_subtasks, add_tasks, update, remove, or replace"
            )),
        }
    }
}

fn count_subtree_nodes(item: &StepItem) -> usize {
    1 + item.subtasks.iter().map(count_subtree_nodes).sum::<usize>()
}

fn count_all_nodes(steps: &[StepItem]) -> usize {
    steps.iter().map(count_subtree_nodes).sum()
}

fn count_non_memory_nodes(steps: &[StepItem]) -> usize {
    steps
        .iter()
        .map(|s| {
            let self_count =
                usize::from(!is_memory_step(&s.title) && !is_power_step(&s.title));
            self_count + count_non_memory_nodes(&s.subtasks)
        })
        .sum()
}

/// True when any non-memory node in the subtree is `Pending` or `InProgress`.
pub fn item_has_open_work(item: &StepItem) -> bool {
    // A power step is not work the agent owes: the runtime executes and closes
    // it. Counting it as open would keep the plan alive forever and make the
    // completion audit demand that the agent mark it done.
    let self_open = !is_memory_step(&item.title)
        && !is_power_step(&item.title)
        && matches!(item.status, StepStatus::Pending | StepStatus::InProgress);
    self_open || item.subtasks.iter().any(item_has_open_work)
}

/// True when any non-memory node anywhere in the tree is `Pending` or `InProgress`.
pub fn has_open_non_memory_nodes(steps: &[StepItem]) -> bool {
    steps.iter().any(item_has_open_work)
}

fn normalize_branch(
    raw: Vec<StepItem>,
    depth: usize,
    policy: &StepPolicy,
    memory_step: &mut Option<StepItem>,
    dropped: &mut usize,
    path_prefix: &str,
) -> Result<Vec<StepItem>, String> {
    if depth >= MAX_TREE_DEPTH {
        return Err(format!(
            "task tree exceeds maximum depth ({MAX_TREE_DEPTH}) around step {path_prefix}"
        ));
    }
    let level_max = policy.effective_max();
    let mut cleaned: Vec<StepItem> = Vec::with_capacity(raw.len());
    let mut seen: HashSet<String> = HashSet::new();

    for (idx, item) in raw.into_iter().enumerate() {
        let label_num = if path_prefix.is_empty() {
            format!("{}", idx + 1)
        } else {
            format!("{path_prefix}.{}", idx + 1)
        };
        let title = sanitize_title(&item.title);
        if title.is_empty() {
            return Err(format!("step {label_num} has an empty title"));
        }
        if policy.reject_command_steps && looks_like_command(&title) {
            return Err(format!(
                "step {label_num} ('{title}') is a shell command or a tool name, not a task. \
                 Rewrite every step as a natural-language outcome you can verify \
                 (what changes, or what gets confirmed), never the command used to do it. \
                 Example: instead of 'cargo build' write 'Compilar el daemon y confirmar que arranca'."
            ));
        }

        let norm_subs = normalize_branch(
            item.subtasks,
            depth + 1,
            policy,
            memory_step,
            dropped,
            &label_num,
        )?;
        let id = item.id.as_deref().and_then(sanitize_id);
        let note = item.note.as_deref().and_then(sanitize_note);

        if policy.auto_memory_step && is_memory_step(&title) && norm_subs.is_empty() {
            if depth == 0 || memory_step.is_none() {
                *memory_step = Some(StepItem {
                    id,
                    title,
                    status: item.status,
                    note,
                    subtasks: Vec::new(),
                });
            }
            continue;
        }

        let key = title.to_lowercase();
        if !seen.insert(key) {
            *dropped += norm_subs.len();
            continue;
        }

        cleaned.push(StepItem {
            id,
            title,
            status: item.status,
            note,
            subtasks: norm_subs,
        });
    }

    if cleaned.len() > level_max {
        let excess: Vec<StepItem> = cleaned.drain(level_max..).collect();
        *dropped += count_all_nodes(&excess);
    }

    Ok(cleaned)
}

fn trim_tree_to_budget(items: &mut Vec<StepItem>, budget: &mut usize) -> usize {
    let mut dropped = 0usize;
    let mut kept = Vec::with_capacity(items.len());
    for mut item in std::mem::take(items) {
        if *budget == 0 {
            dropped += count_subtree_nodes(&item);
            continue;
        }
        *budget -= 1;
        if !item.subtasks.is_empty() {
            dropped += trim_tree_to_budget(&mut item.subtasks, budget);
        }
        kept.push(item);
    }
    *items = kept;
    dropped
}

fn collect_used_ids(steps: &[StepItem], out: &mut HashSet<String>) {
    for st in steps {
        if let Some(ref id) = st.id {
            out.insert(id.to_ascii_lowercase());
        }
        collect_used_ids(&st.subtasks, out);
    }
}

fn dedupe_explicit_ids(steps: &mut [StepItem], seen: &mut HashSet<String>) {
    for item in steps {
        if let Some(ref id) = item.id
            && !seen.insert(id.to_ascii_lowercase())
        {
            item.id = None;
        }
        if !item.subtasks.is_empty() {
            dedupe_explicit_ids(&mut item.subtasks, seen);
        }
    }
}

fn next_unique_id(prefix: &str, start: usize, used: &mut HashSet<String>, is_root: bool) -> String {
    let mut n = start.max(1);
    loop {
        let candidate = if is_root {
            format!("t{n}")
        } else {
            format!("{prefix}.{n}")
        };
        let lower = candidate.to_ascii_lowercase();
        if used.insert(lower) {
            return candidate;
        }
        n += 1;
    }
}

fn assign_missing_ids_recursive(
    steps: &mut [StepItem],
    prefix: &str,
    used: &mut HashSet<String>,
    is_root: bool,
) {
    for (idx, item) in steps.iter_mut().enumerate() {
        let need_new = !matches!(item.id.as_deref(), Some(existing) if !existing.is_empty());
        if need_new {
            let assigned =
                if is_root && is_memory_step(&item.title) && used.insert("mem".to_string()) {
                    "mem".to_string()
                } else {
                    next_unique_id(prefix, idx + 1, used, is_root)
                };
            item.id = Some(assigned);
        }
        let my_id = item.id.clone().unwrap_or_default();
        if !item.subtasks.is_empty() {
            assign_missing_ids_recursive(&mut item.subtasks, &my_id, used, false);
        }
    }
}

/// Assign deterministic, stable short IDs (`t1`, `t1.1`, `t2`, `mem`) to any nodes lacking one.
pub fn assign_missing_ids(steps: &mut [StepItem]) {
    let mut seen_once = HashSet::new();
    dedupe_explicit_ids(steps, &mut seen_once);
    let mut used = HashSet::new();
    collect_used_ids(steps, &mut used);
    assign_missing_ids_recursive(steps, "", &mut used, true);
}

fn sync_node_status_recursive(item: &mut StepItem) -> Result<(bool, Vec<String>), String> {
    if item.subtasks.is_empty() {
        let open = !is_memory_step(&item.title)
            && matches!(item.status, StepStatus::Pending | StepStatus::InProgress);
        let in_prog = !is_memory_step(&item.title) && item.status == StepStatus::InProgress;
        let open_labels = if open {
            let tag = item.id.as_deref().unwrap_or("");
            if tag.is_empty() {
                vec![format!("'{}'", item.title)]
            } else {
                vec![format!("[{tag}] '{}'", item.title)]
            }
        } else {
            Vec::new()
        };
        return Ok((in_prog, open_labels));
    }

    let mut any_child_in_prog = false;
    let mut open_descendants = Vec::new();
    for child in &mut item.subtasks {
        let (child_in_prog, child_open) = sync_node_status_recursive(child)?;
        any_child_in_prog |= child_in_prog;
        open_descendants.extend(child_open);
    }

    if item.status == StepStatus::Done && !open_descendants.is_empty() {
        let self_tag = item.id.as_deref().unwrap_or("parent");
        let preview: Vec<&str> = open_descendants.iter().take(4).map(String::as_str).collect();
        return Err(format!(
            "Cannot mark task [{self_tag}] ('{}') as `done` while {} subtask(s) remain pending/in_progress: {}. Complete or skip those subtasks first.",
            item.title,
            open_descendants.len(),
            preview.join(", ")
        ));
    }

    if any_child_in_prog && item.status == StepStatus::Pending {
        item.status = StepStatus::InProgress;
    }

    let self_in_prog = any_child_in_prog || item.status == StepStatus::InProgress;
    if matches!(item.status, StepStatus::Pending | StepStatus::InProgress)
        && open_descendants.is_empty()
    {
        let tag = item.id.as_deref().unwrap_or("");
        let lbl = if tag.is_empty() {
            format!("'{}'", item.title)
        } else {
            format!("[{tag}] '{}'", item.title)
        };
        open_descendants.push(lbl);
    }

    Ok((self_in_prog, open_descendants))
}

fn validate_and_sync_tree_statuses(steps: &mut [StepItem]) -> Result<(), String> {
    for item in steps {
        sync_node_status_recursive(item)?;
    }
    Ok(())
}

/// Validate, normalize, cap, and complete a raw hierarchical checklist.
///
/// Returns a human-readable error (surfaced to the model as a tool failure)
/// when a step is empty, looks like a command, exceeds nesting depth, or tries
/// to mark a parent `done` while subtasks remain open.
pub fn normalize_steps(
    raw: Vec<StepItem>,
    policy: &StepPolicy,
) -> Result<NormalizedSteps, String> {
    if raw.is_empty() {
        return Err("steps array cannot be empty".to_string());
    }
    let level_max = policy.effective_max();
    let total_max = policy.effective_total_max();
    let mut dropped = 0usize;
    let mut memory_step: Option<StepItem> = None;

    let mut cleaned = normalize_branch(raw, 0, policy, &mut memory_step, &mut dropped, "")?;

    let non_mem_total = count_all_nodes(&cleaned);
    if non_mem_total > total_max {
        let mut budget = total_max;
        dropped += trim_tree_to_budget(&mut cleaned, &mut budget);
    }

    let mut memory_step_added = false;
    if policy.auto_memory_step {
        let step = match memory_step {
            Some(mut s) => {
                if !matches!(s.status, StepStatus::Done | StepStatus::Skipped) {
                    s.status = StepStatus::Pending;
                }
                s.subtasks.clear();
                s
            }
            None => {
                memory_step_added = true;
                StepItem {
                    id: Some("mem".to_string()),
                    title: MEMORY_STEP_TITLE.to_string(),
                    status: StepStatus::Pending,
                    note: None,
                    subtasks: Vec::new(),
                }
            }
        };
        cleaned.push(step);
    }

    if cleaned.is_empty() {
        return Err("steps array cannot be empty".to_string());
    }

    assign_missing_ids(&mut cleaned);
    validate_and_sync_tree_statuses(&mut cleaned)?;

    Ok(NormalizedSteps {
        steps: cleaned,
        dropped,
        max_steps: level_max,
        max_total_steps: total_max,
        memory_step_added,
        resumable_parents: Vec::new(),
    })
}

fn title_tokens(title: &str) -> HashSet<String> {
    title
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(str::to_string)
        .collect()
}

fn titles_represent_same_task(a: &str, b: &str) -> bool {
    let la = a.trim().to_lowercase();
    let lb = b.trim().to_lowercase();
    if la == lb {
        return true;
    }
    let ta = title_tokens(&la);
    let tb = title_tokens(&lb);
    if ta.is_empty() || tb.is_empty() {
        return la == lb;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.len() + tb.len() - inter;
    (inter as f64 / union.max(1) as f64) >= 0.45
}

fn collect_incoming_identities(
    steps: &[StepItem],
    ids: &mut HashSet<String>,
    titles: &mut Vec<String>,
) {
    for item in steps {
        if let Some(ref id) = item.id {
            let clean = id.trim().to_ascii_lowercase();
            if !clean.is_empty() {
                ids.insert(clean);
            }
        }
        titles.push(sanitize_title(&item.title));
        collect_incoming_identities(&item.subtasks, ids, titles);
    }
}

fn ensure_no_lost_active_roots(existing: &[StepItem], incoming: &[StepItem]) -> Result<(), String> {
    let unfinished: Vec<&StepItem> = existing
        .iter()
        .filter(|s| !is_memory_step(&s.title) && item_has_open_work(s))
        .collect();
    if unfinished.is_empty() {
        return Ok(());
    }

    let mut incoming_ids = HashSet::new();
    let mut incoming_titles = Vec::new();
    collect_incoming_identities(incoming, &mut incoming_ids, &mut incoming_titles);

    let mut dropped_roots = Vec::new();
    for root in &unfinished {
        let matched_by_id = root
            .id
            .as_deref()
            .is_some_and(|id| incoming_ids.contains(&id.to_ascii_lowercase()));
        let matched_by_title = incoming_titles
            .iter()
            .any(|t| titles_represent_same_task(&root.title, t));
        if !matched_by_id && !matched_by_title {
            let id_label = root.id.as_deref().unwrap_or("root");
            dropped_roots.push(format!(
                "[{id_label}] '{}' ({})",
                root.title,
                root.status.as_str()
            ));
        }
    }

    if dropped_roots.is_empty() {
        return Ok(());
    }

    Err(format!(
        "[checklist guard] Refused destructive overwrite: {} unfinished main task(s) from the active checklist would be lost: {}. \
         Never overwrite the main plan when handling corrections, sub-problems, or side detours. \
         Nest new steps inside the active task via `update_steps(action=\"add_subtasks\", parent_id=\"...\", steps=[...])`, \
         append an independent branch via `action=\"add_tasks\"`, or patch nodes via `action=\"update\"`. \
         Only use `action=\"replace\"` with a `reason` if the user explicitly cancelled the previous plan.",
        dropped_roots.len(),
        dropped_roots.join("; ")
    ))
}

fn parse_dot_path(raw: &str) -> Option<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in trimmed.split('.') {
        let idx: usize = part.parse().ok()?;
        if idx == 0 {
            return None;
        }
        out.push(idx - 1);
    }
    Some(out)
}

fn contains_id(steps: &[StepItem], id_lower: &str) -> bool {
    steps.iter().any(|s| {
        s.id.as_deref()
            .is_some_and(|id| id.to_ascii_lowercase() == id_lower)
            || contains_id(&s.subtasks, id_lower)
    })
}

fn find_by_id_mut<'a>(steps: &'a mut [StepItem], id_lower: &str) -> Option<&'a mut StepItem> {
    for s in steps {
        if s.id
            .as_deref()
            .is_some_and(|id| id.to_ascii_lowercase() == id_lower)
        {
            return Some(s);
        }
        if let Some(found) = find_by_id_mut(&mut s.subtasks, id_lower) {
            return Some(found);
        }
    }
    None
}

fn has_dot_path(mut steps: &[StepItem], path: &[usize]) -> bool {
    let Some((&first, rest)) = path.split_first() else {
        return false;
    };
    let Some(mut current) = steps.get(first) else {
        return false;
    };
    for &idx in rest {
        steps = &current.subtasks;
        let Some(next) = steps.get(idx) else {
            return false;
        };
        current = next;
    }
    true
}

fn get_by_path_mut<'a>(mut steps: &'a mut [StepItem], path: &[usize]) -> Option<&'a mut StepItem> {
    let (&first, rest) = path.split_first()?;
    let mut current = steps.get_mut(first)?;
    for &idx in rest {
        steps = &mut current.subtasks;
        current = steps.get_mut(idx)?;
    }
    Some(current)
}

fn count_title_matches(steps: &[StepItem], title_lower: &str, count: &mut usize) {
    for s in steps {
        if s.title.to_lowercase() == title_lower {
            *count += 1;
        }
        count_title_matches(&s.subtasks, title_lower, count);
    }
}

fn find_by_title_mut<'a>(steps: &'a mut [StepItem], title_lower: &str) -> Option<&'a mut StepItem> {
    for s in steps {
        if s.title.to_lowercase() == title_lower {
            return Some(s);
        }
        if let Some(found) = find_by_title_mut(&mut s.subtasks, title_lower) {
            return Some(found);
        }
    }
    None
}

fn resolve_target_mut<'a>(
    steps: &'a mut [StepItem],
    target: &str,
) -> Result<&'a mut StepItem, String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("target node selector cannot be empty".to_string());
    }
    let lower = trimmed.to_ascii_lowercase();

    if contains_id(steps, &lower) {
        return find_by_id_mut(steps, &lower)
            .ok_or_else(|| format!("target '{trimmed}' not found"));
    }

    if let Some(path) = parse_dot_path(trimmed)
        && has_dot_path(steps, &path)
    {
        return get_by_path_mut(steps, &path)
            .ok_or_else(|| format!("target '{trimmed}' not found"));
    }

    let mut matches = 0usize;
    count_title_matches(steps, &lower, &mut matches);
    if matches == 1 {
        return find_by_title_mut(steps, &lower)
            .ok_or_else(|| format!("target '{trimmed}' not found"));
    }
    if matches > 1 {
        return Err(format!(
            "target title '{trimmed}' matches {matches} steps; use its exact node `id` (e.g. 't2.1') instead"
        ));
    }

    Err(format!(
        "target task/subtask '{trimmed}' not found in the active checklist"
    ))
}

fn find_active_parent_id(steps: &[StepItem]) -> Option<String> {
    fn find_deepest_in_progress(items: &[StepItem]) -> Option<String> {
        for item in items {
            if is_memory_step(&item.title) {
                continue;
            }
            if let Some(child_id) = find_deepest_in_progress(&item.subtasks) {
                return Some(child_id);
            }
            if item.status == StepStatus::InProgress
                && let Some(ref id) = item.id
            {
                return Some(id.clone());
            }
        }
        None
    }

    if let Some(id) = find_deepest_in_progress(steps) {
        return Some(id);
    }
    steps
        .iter()
        .find(|s| !is_memory_step(&s.title) && s.status == StepStatus::Pending)
        .and_then(|s| s.id.clone())
}

fn collect_resumable_parents(
    before: &[StepItem],
    after: &[StepItem],
    out: &mut Vec<(String, String)>,
) {
    fn open_subtask_count(item: &StepItem) -> usize {
        item.subtasks.iter().filter(|c| item_has_open_work(c)).count()
    }
    fn walk_find<'a>(items: &'a [StepItem], id: &str) -> Option<&'a StepItem> {
        for item in items {
            if item.id.as_deref() == Some(id) {
                return Some(item);
            }
            if let Some(found) = walk_find(&item.subtasks, id) {
                return Some(found);
            }
        }
        None
    }
    fn walk_after(after: &[StepItem], before: &[StepItem], out: &mut Vec<(String, String)>) {
        for item in after {
            if !item.subtasks.is_empty()
                && !is_memory_step(&item.title)
                && matches!(item.status, StepStatus::InProgress | StepStatus::Pending)
                && open_subtask_count(item) == 0
                && let Some(ref id) = item.id
            {
                let had_open_before = walk_find(before, id)
                    .map(|prev| open_subtask_count(prev) > 0)
                    .unwrap_or(false);
                if had_open_before {
                    out.push((id.clone(), item.title.clone()));
                }
            }
            if !item.subtasks.is_empty() {
                walk_after(&item.subtasks, before, out);
            }
        }
    }
    walk_after(after, before, out);
}

fn remove_target_recursive(steps: &mut Vec<StepItem>, target: &str) -> bool {
    let lower = target.trim().to_ascii_lowercase();
    let before = steps.len();
    steps.retain(|s| {
        !s.id
            .as_deref()
            .is_some_and(|id| id.to_ascii_lowercase() == lower)
            && s.title.to_lowercase() != lower
    });
    if steps.len() < before {
        return true;
    }
    for s in steps.iter_mut() {
        if remove_target_recursive(&mut s.subtasks, target) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct LeafSnapshot {
    id: String,
    title: String,
    status: StepStatus,
    note: Option<String>,
}

fn collect_ordered_non_memory_leaves(steps: &[StepItem]) -> Vec<LeafSnapshot> {
    fn walk(items: &[StepItem], out: &mut Vec<LeafSnapshot>) {
        for item in items {
            if is_memory_step(&item.title) || is_power_step(&item.title) {
                continue;
            }
            if item.subtasks.is_empty() {
                out.push(LeafSnapshot {
                    id: item.id.clone().unwrap_or_default(),
                    title: item.title.clone(),
                    status: item.status,
                    note: item.note.clone(),
                });
            } else {
                walk(&item.subtasks, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(steps, &mut out);
    out
}

fn prior_status_map(before: &[StepItem]) -> (HashMap<String, StepStatus>, HashMap<String, StepStatus>) {
    let mut by_id = HashMap::new();
    let mut by_title = HashMap::new();
    for leaf in collect_ordered_non_memory_leaves(before) {
        if !leaf.id.is_empty() {
            by_id.insert(leaf.id.to_ascii_lowercase(), leaf.status);
        }
        by_title.insert(leaf.title.trim().to_lowercase(), leaf.status);
    }
    (by_id, by_title)
}

fn previous_leaf_status(
    leaf: &LeafSnapshot,
    by_id: &HashMap<String, StepStatus>,
    by_title: &HashMap<String, StepStatus>,
) -> Option<StepStatus> {
    if !leaf.id.is_empty()
        && let Some(&st) = by_id.get(&leaf.id.to_ascii_lowercase())
    {
        return Some(st);
    }
    by_title.get(&leaf.title.trim().to_lowercase()).copied()
}

/// Return `(id, title)` for every non-memory leaf that transitioned into `Done` between
/// `before` and `after`.
pub fn newly_done_non_memory_leaves(
    before: &[StepItem],
    after: &[StepItem],
) -> Vec<(String, String)> {
    let (by_id, by_title) = prior_status_map(before);
    let mut out = Vec::new();
    for leaf in collect_ordered_non_memory_leaves(after) {
        if leaf.status == StepStatus::Done
            && previous_leaf_status(&leaf, &by_id, &by_title) != Some(StepStatus::Done)
        {
            out.push((leaf.id, leaf.title));
        }
    }
    out
}

/// Return the ID of the currently active (`InProgress`) non-memory leaf node, if any.
pub fn active_non_memory_leaf_id(steps: &[StepItem]) -> Option<String> {
    collect_ordered_non_memory_leaves(steps)
        .into_iter()
        .find(|l| l.status == StepStatus::InProgress && !l.id.is_empty())
        .map(|l| l.id)
}

fn collect_ordered_open_units(steps: &[StepItem]) -> Vec<(String, String, StepStatus, bool)> {
    fn walk(items: &[StepItem], out: &mut Vec<(String, String, StepStatus, bool)>) {
        for item in items {
            if is_memory_step(&item.title) || is_power_step(&item.title) {
                continue;
            }
            if item.subtasks.is_empty() {
                out.push((
                    item.id.clone().unwrap_or_default(),
                    item.title.clone(),
                    item.status,
                    true,
                ));
            } else {
                let before_len = out.len();
                walk(&item.subtasks, out);
                let has_open_child = out[before_len..]
                    .iter()
                    .any(|(_, _, st, _)| matches!(st, StepStatus::Pending | StepStatus::InProgress));
                if !has_open_child && matches!(item.status, StepStatus::Pending | StepStatus::InProgress) {
                    out.push((
                        item.id.clone().unwrap_or_default(),
                        item.title.clone(),
                        item.status,
                        false,
                    ));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(steps, &mut out);
    out
}

fn validate_sequential_invariants(before: &[StepItem], after: &[StepItem]) -> Result<(), String> {
    let (by_id, by_title) = prior_status_map(before);
    let leaves = collect_ordered_non_memory_leaves(after);

    let newly_done: Vec<&LeafSnapshot> = leaves
        .iter()
        .filter(|l| {
            l.status == StepStatus::Done
                && previous_leaf_status(l, &by_id, &by_title) != Some(StepStatus::Done)
        })
        .collect();
    if newly_done.len() > 1 {
        let preview: Vec<String> = newly_done
            .iter()
            .take(4)
            .map(|l| format!("[{}] '{}'", l.id, l.title))
            .collect();
        return Err(format!(
            "[sequential guard] Cannot mark {} leaf steps `done` in a single call ({}). Execute, verify, and close one leaf at a time with a concrete `note`.",
            newly_done.len(),
            preview.join(", ")
        ));
    }

    for leaf in &newly_done {
        if !is_valid_evidence_note(leaf.note.as_deref()) {
            return Err(format!(
                "[sequential guard] Closing leaf [{}] '{}' requires a concrete verification `note` (at least {MIN_EVIDENCE_NOTE_CHARS} chars, 2+ words, not vague text like 'ok'/'listo'/'done') summarizing what changed or what output verified it.",
                leaf.id, leaf.title
            ));
        }
    }

    for leaf in &leaves {
        if leaf.status == StepStatus::Skipped
            && previous_leaf_status(leaf, &by_id, &by_title) != Some(StepStatus::Skipped)
            && !is_valid_skip_note(leaf.note.as_deref())
        {
            return Err(format!(
                "[sequential guard] Marking leaf [{}] '{}' as `skipped` requires a brief `note` (at least {MIN_SKIP_NOTE_CHARS} chars) explaining why it was skipped.",
                leaf.id, leaf.title
            ));
        }
    }

    // Check strict DFS ordering against both leaves and resumable open parents.
    let units = collect_ordered_open_units(after);
    for (idx, (id, title, status, is_leaf)) in units.iter().enumerate() {
        let prev = if *is_leaf {
            let snap = LeafSnapshot {
                id: id.clone(),
                title: title.clone(),
                status: *status,
                note: None,
            };
            previous_leaf_status(&snap, &by_id, &by_title)
        } else {
            None
        };
        let is_newly_done = *is_leaf && *status == StepStatus::Done && prev != Some(StepStatus::Done);
        let is_newly_active = *is_leaf
            && *status == StepStatus::InProgress
            && prev != Some(StepStatus::InProgress);
        if is_newly_done || is_newly_active {
            if let Some((ear_id, ear_title, ear_st, _)) = units[..idx]
                .iter()
                .find(|(_, _, st, _)| matches!(st, StepStatus::Pending | StepStatus::InProgress))
            {
                let verb = if is_newly_done {
                    "close"
                } else {
                    "activate"
                };
                return Err(format!(
                    "[sequential guard] Cannot {verb} [{id}] '{title}' while earlier step [{ear_id}] '{ear_title}' is still `{}`. Finish steps strictly in order (use `action=\"add_subtasks\", prepend=true` for urgent detours).",
                    ear_st.as_str()
                ));
            }
        }
    }

    let active_leaves: Vec<&LeafSnapshot> = leaves
        .iter()
        .filter(|l| l.status == StepStatus::InProgress)
        .collect();
    if active_leaves.len() > 1 {
        let preview: Vec<String> = active_leaves
            .iter()
            .take(4)
            .map(|l| format!("[{}] '{}'", l.id, l.title))
            .collect();
        return Err(format!(
            "[sequential guard] Only one non-memory leaf step can be `in_progress` at a time; found {}: {}. Focus deeply on a single active leaf.",
            active_leaves.len(),
            preview.join(", ")
        ));
    }

    Ok(())
}

fn set_status_by_id(steps: &mut [StepItem], target_id: &str, new_status: StepStatus) -> bool {
    for item in steps {
        if item.id.as_deref() == Some(target_id) {
            item.status = new_status;
            return true;
        }
        if !item.subtasks.is_empty() && set_status_by_id(&mut item.subtasks, target_id, new_status) {
            return true;
        }
    }
    false
}

fn demote_all_non_memory_leaves_in_progress(steps: &mut [StepItem]) {
    for item in steps {
        if is_memory_step(&item.title) {
            continue;
        }
        if item.subtasks.is_empty() {
            if item.status == StepStatus::InProgress {
                item.status = StepStatus::Pending;
            }
        } else {
            demote_all_non_memory_leaves_in_progress(&mut item.subtasks);
        }
    }
}

fn auto_advance_sequential_focus(steps: &mut [StepItem]) {
    let units = collect_ordered_open_units(steps);
    let already_active_leaf = units
        .iter()
        .any(|(_, _, st, is_leaf)| *is_leaf && *st == StepStatus::InProgress);
    if already_active_leaf {
        return;
    }
    if let Some((next_id, _, next_st, _)) = units
        .iter()
        .find(|(_, _, st, _)| matches!(st, StepStatus::Pending | StepStatus::InProgress))
        && *next_st == StepStatus::Pending
        && !next_id.is_empty()
    {
        let target = next_id.clone();
        set_status_by_id(steps, &target, StepStatus::InProgress);
    }
}

/// A power step belongs to the runtime, not to the agent.
///
/// The agent may CANCEL one (mark it `skipped`, or remove it), but it can never
/// complete it, rewrite it or move it: the runtime executes it and closes it.
/// Anything else is refused with an explanation the model can act on.
fn validate_power_step_integrity(before: &[StepItem], after: &[StepItem]) -> Result<(), String> {
    fn collect<'a>(items: &'a [StepItem], out: &mut Vec<&'a StepItem>) {
        for item in items {
            if is_power_step(&item.title) {
                out.push(item);
            }
            collect(&item.subtasks, out);
        }
    }
    let mut before_power = Vec::new();
    collect(before, &mut before_power);
    if before_power.is_empty() {
        return Ok(());
    }
    let mut after_power = Vec::new();
    collect(after, &mut after_power);

    for old in &before_power {
        let was_open = matches!(old.status, StepStatus::Pending | StepStatus::InProgress);
        let Some(new) = after_power.iter().find(|n| n.title == old.title) else {
            // Removed: that is a cancellation, which the agent is allowed to do.
            continue;
        };
        if !was_open {
            continue;
        }
        if matches!(new.status, StepStatus::Done | StepStatus::Failed) {
            return Err(format!(
                "[power guard] El paso '{}' lo ejecuta y lo cierra el runtime, no tú. \
                 No lo marques `done` ni `failed`: si ya no debe ocurrir, cancélalo con \
                 status `skipped` (o elimínalo con action='remove').",
                old.title
            ));
        }
        if new.status == StepStatus::InProgress {
            return Err(format!(
                "[power guard] El paso '{}' no se trabaja: lo ejecuta el runtime al final del turno. \
                 Déjalo en `pending` o cancélalo con `skipped`.",
                old.title
            ));
        }
    }

    // Position is fixed: no work step may cross a power step. Moving the power
    // step earlier would cut the machine's power before work that was planned
    // ahead of it; moving it later would delay it past work that was planned
    // after it. New steps may still be added on either side.
    fn work_titles_around(
        items: &[StepItem],
        title: &str,
    ) -> (Vec<String>, Vec<String>) {
        let mut flat: Vec<&StepItem> = Vec::new();
        fn walk<'a>(items: &'a [StepItem], out: &mut Vec<&'a StepItem>) {
            for item in items {
                if is_memory_step(&item.title) {
                    continue;
                }
                out.push(item);
                walk(&item.subtasks, out);
            }
        }
        walk(items, &mut flat);
        let Some(pos) = flat.iter().position(|s| s.title == title) else {
            return (Vec::new(), Vec::new());
        };
        let before = flat[..pos]
            .iter()
            .filter(|s| !is_power_step(&s.title))
            .map(|s| s.title.clone())
            .collect();
        let after = flat[pos + 1..]
            .iter()
            .filter(|s| !is_power_step(&s.title))
            .map(|s| s.title.clone())
            .collect();
        (before, after)
    }

    for old in &before_power {
        if !after_power.iter().any(|n| n.title == old.title) {
            continue;
        }
        let (before_before, before_after) = work_titles_around(before, &old.title);
        let (after_before, after_after) = work_titles_around(after, &old.title);
        let crossed = before_before.iter().any(|t| after_after.contains(t))
            || before_after.iter().any(|t| after_before.contains(t));
        if crossed {
            return Err(format!(
                "[power guard] No puedes mover el paso '{}' por encima de otro paso: el runtime lo \
                 ejecuta en la posición en que se programó. Si ya no aplica, cancélalo con `skipped`.",
                old.title
            ));
        }
    }
    Ok(())
}

/// Refuse a shutdown that would leave work behind.
///
/// A scheduled shutdown ends the machine, so anything ordered after it never
/// runs. It is only accepted as the final entry of the WORK plan: the trailing
/// memory-evaluation step is appended by the runtime, so a shutdown sitting
/// right before it is already last.
fn validate_power_placement(steps: &[StepItem]) -> Result<(), String> {
    let flat: Vec<&StepItem> = steps.iter().collect();
    let shutdown_at = flat
        .iter()
        .position(|s| s.title.contains(POWER_MARKER) && s.title.to_lowercase().contains("apagar"));
    let Some(index) = shutdown_at else {
        return Ok(());
    };
    let after = flat[index + 1..]
        .iter()
        .filter(|s| !is_memory_step(&s.title))
        .count();
    if after > 0 {
        return Err(format!(
            "a shutdown step must be the LAST entry in the checklist: {after} step(s) are still \
             ordered after it and would never run. Move it to the end (after the memory step) or \
             use a reboot step, which resumes the plan when the machine comes back."
        ));
    }
    Ok(())
}

/// Whether a scheduled power step has reached its turn in the plan.
///
/// A reboot fires once every non-memory, non-power node ordered BEFORE it is
/// closed; a shutdown fires once the whole work plan is closed. Power steps are
/// invisible to the agent's own progress accounting, so this is the only place
/// that decides when the machine actually goes down.
pub fn power_step_ready(steps: &[StepItem], title: &str) -> bool {
    fn walk(items: &[StepItem], out: &mut Vec<(String, StepStatus)>) {
        for item in items {
            if is_memory_step(&item.title) {
                continue;
            }
            out.push((item.title.clone(), item.status));
            walk(&item.subtasks, out);
        }
    }
    let mut flat = Vec::new();
    walk(steps, &mut flat);
    let Some(pos) = flat.iter().position(|(t, _)| t == title) else {
        return false;
    };
    let is_shutdown = title.to_lowercase().contains("apagar");
    if is_shutdown {
        return !flat
            .iter()
            .any(|(t, st)| !is_power_step(t) && matches!(st, StepStatus::Pending | StepStatus::InProgress));
    }
    !flat[..pos]
        .iter()
        .any(|(t, st)| !is_power_step(t) && matches!(st, StepStatus::Pending | StepStatus::InProgress))
}

fn finish_mutation(
    existing: &[StepItem],
    mut norm: NormalizedSteps,
    policy: &StepPolicy,
) -> Result<NormalizedSteps, String> {
    validate_power_placement(&norm.steps)?;
    validate_power_step_integrity(existing, &norm.steps)?;
    if policy.strict_sequential {
        validate_sequential_invariants(existing, &norm.steps)?;
        auto_advance_sequential_focus(&mut norm.steps);
        validate_and_sync_tree_statuses(&mut norm.steps)?;
    }
    collect_resumable_parents(existing, &norm.steps, &mut norm.resumable_parents);
    Ok(norm)
}

/// Apply a [`StepCommand`] against the session's existing checklist, enforcing tree
/// integrity, non-destructive overwrites, sequential execution, outcome validation,
/// and memory-step trailing.
pub fn apply_step_command(
    mut existing: Vec<StepItem>,
    command: StepCommand,
    policy: &StepPolicy,
) -> Result<NormalizedSteps, String> {
    if !existing.is_empty() {
        assign_missing_ids(&mut existing);
    }

    match command {
        StepCommand::Set { steps } => {
            ensure_no_lost_active_roots(&existing, &steps)?;
            let norm = normalize_steps(steps, policy)?;
            finish_mutation(&existing, norm, policy)
        }
        StepCommand::Replace { steps, reason } => {
            if reason.trim().is_empty() {
                return Err(
                    "action='replace' requires a non-empty 'reason' explaining why the previous plan was cancelled or replaced."
                        .to_string(),
                );
            }
            let norm = normalize_steps(steps, policy)?;
            finish_mutation(&existing, norm, policy)
        }
        StepCommand::AddSubtasks {
            parent_id,
            steps,
            prepend,
        } => {
            if existing.is_empty() {
                return Err(
                    "no active checklist exists yet; call `update_steps` with action='set' first."
                        .to_string(),
                );
            }
            if steps.is_empty() {
                return Err("subtasks list cannot be empty".to_string());
            }
            let resolved_target = match parent_id {
                Some(pid) => pid,
                None => find_active_parent_id(&existing).ok_or_else(|| {
                    "no active `in_progress` or `pending` task found to nest subtasks under; specify `parent_id` or call `action='add_tasks'`."
                        .to_string()
                })?,
            };
            let mut working = existing.clone();
            let parent = resolve_target_mut(&mut working, &resolved_target)?;
            if is_memory_step(&parent.title) {
                return Err(
                    "cannot nest subtasks inside the final memory evaluation step".to_string(),
                );
            }
            let adds_open = steps.iter().any(item_has_open_work);
            if adds_open && matches!(parent.status, StepStatus::Done | StepStatus::Skipped) {
                parent.status = StepStatus::InProgress;
            }
            // A detour must never orphan the parent's own objective.
            //
            // When a LEAF task gets subtasks, its title stops being a leaf and
            // becomes a container: the work it described is no longer
            // represented anywhere in the tree. Closing the detour then leaves
            // the parent with no open descendants, so the runtime happily lets
            // it be marked `done` even though its objective was never done —
            // exactly how a whole planned task got dropped after an urgent
            // detour. Preserve the parent's objective as a TRAILING subtask so
            // it stays visible and has to be closed explicitly, after the
            // detour that interrupted it.
            let resume_objective = if parent.subtasks.is_empty() && !is_memory_step(&parent.title) {
                Some(parent.title.clone())
            } else {
                None
            };
            let prepended_sentinel = if prepend {
                steps.first().map(|s| sanitize_title(&s.title).to_lowercase())
            } else {
                None
            };
            if prepend {
                let mut combined = steps;
                combined.append(&mut parent.subtasks);
                parent.subtasks = combined;
            } else {
                parent.subtasks.extend(steps);
            }
            if let Some(title) = resume_objective {
                parent
                    .subtasks
                    .push(StepItem::new(title, StepStatus::Pending));
            }
            if policy.strict_sequential
                && let Some(sentinel) = prepended_sentinel
            {
                let first_open_title = collect_ordered_open_units(&working)
                    .into_iter()
                    .find(|(_, _, st, _)| matches!(st, StepStatus::Pending | StepStatus::InProgress))
                    .map(|(_, t, _, _)| sanitize_title(&t).to_lowercase());
                if first_open_title.as_deref() == Some(sentinel.as_str()) {
                    demote_all_non_memory_leaves_in_progress(&mut working);
                }
            }
            let norm = normalize_steps(working, policy)?;
            finish_mutation(&existing, norm, policy)
        }
        StepCommand::AddTasks { steps, after_id } => {
            if steps.is_empty() {
                return Err("steps array cannot be empty".to_string());
            }
            let mut working = existing.clone();
            let saved_mem = if let Some(last) = working.last()
                && is_memory_step(&last.title)
            {
                working.pop()
            } else {
                None
            };
            if let Some(after) = after_id {
                let lower = after.trim().to_ascii_lowercase();
                let pos = working
                    .iter()
                    .position(|s| {
                        s.id.as_deref()
                            .is_some_and(|id| id.to_ascii_lowercase() == lower)
                            || s.title.to_lowercase() == lower
                    })
                    .or_else(|| {
                        parse_dot_path(&after)
                            .and_then(|p| p.first().copied())
                            .filter(|&i| i < working.len())
                    })
                    .ok_or_else(|| format!("after_id root task '{after}' not found"))?;
                let insert_at = pos + 1;
                working.splice(insert_at..insert_at, steps);
            } else {
                working.extend(steps);
            }
            if let Some(mem) = saved_mem {
                working.push(mem);
            }
            let norm = normalize_steps(working, policy)?;
            finish_mutation(&existing, norm, policy)
        }
        StepCommand::UpdateNodes { updates } => {
            if existing.is_empty() {
                return Err(
                    "no active checklist exists yet; call `update_steps` with action='set' first."
                        .to_string(),
                );
            }
            if updates.is_empty() {
                return Err("'updates' array cannot be empty".to_string());
            }
            let mut working = existing.clone();
            for patch in updates {
                let node = resolve_target_mut(&mut working, &patch.target)?;
                if let Some(title) = patch.title {
                    node.title = title;
                }
                if let Some(status) = patch.status {
                    node.status = status;
                }
                if let Some(note) = patch.note {
                    node.note = Some(note);
                }
                if let Some(new_subs) = patch.subtasks {
                    node.subtasks = new_subs;
                }
                if !patch.add_subtasks.is_empty() {
                    // Same rule as `add_subtasks`: nesting under a leaf must not
                    // orphan the objective that leaf described. The resume
                    // subtask goes LAST, after the work that interrupted it.
                    let resume_objective =
                        if node.subtasks.is_empty() && !is_memory_step(&node.title) {
                            Some(node.title.clone())
                        } else {
                            None
                        };
                    if patch.prepend_subtasks {
                        let mut combined = patch.add_subtasks;
                        combined.append(&mut node.subtasks);
                        node.subtasks = combined;
                    } else {
                        node.subtasks.extend(patch.add_subtasks);
                    }
                    if let Some(title) = resume_objective {
                        node.subtasks
                            .push(StepItem::new(title, StepStatus::Pending));
                    }
                }
            }
            let norm = normalize_steps(working, policy)?;
            finish_mutation(&existing, norm, policy)
        }
        StepCommand::RemoveNodes { ids } => {
            if existing.is_empty() {
                return Err("no active checklist exists".to_string());
            }
            let had_unfinished = has_open_non_memory_nodes(&existing);
            let mut working = existing.clone();
            let mut removed_any = false;
            for id in ids {
                if remove_target_recursive(&mut working, &id) {
                    removed_any = true;
                } else {
                    return Err(format!("node '{id}' not found for removal"));
                }
            }
            if !removed_any {
                return Err("no matching nodes removed".to_string());
            }
            let remaining_non_mem = count_non_memory_nodes(&working);
            if remaining_non_mem == 0 && had_unfinished {
                return Err(
                    "[checklist guard] Removing all tasks from an unfinished checklist is blocked. Use action='replace' with a reason if the user cancelled the task."
                        .to_string(),
                );
            }
            if remaining_non_mem == 0 {
                return Ok(NormalizedSteps {
                    steps: Vec::new(),
                    dropped: 0,
                    max_steps: policy.effective_max(),
                    max_total_steps: policy.effective_total_max(),
                    memory_step_added: false,
                    resumable_parents: Vec::new(),
                });
            }
            let norm = normalize_steps(working, policy)?;
            finish_mutation(&existing, norm, policy)
        }
    }
}

/// Compute aggregate counts across all tasks and nested subtasks.
pub fn tree_stats(steps: &[StepItem]) -> StepTreeStats {
    fn walk(items: &[StepItem], depth: usize, stats: &mut StepTreeStats) {
        for item in items {
            let is_done = matches!(item.status, StepStatus::Done | StepStatus::Skipped);
            stats.total += 1;
            if is_done {
                stats.done += 1;
            }
            match item.status {
                StepStatus::Pending => stats.pending += 1,
                StepStatus::InProgress => stats.in_progress += 1,
                StepStatus::Failed => stats.failed += 1,
                StepStatus::Done | StepStatus::Skipped => {}
            }
            if depth == 0 {
                stats.root_total += 1;
                if is_done {
                    stats.root_done += 1;
                }
            } else {
                stats.subtask_total += 1;
                if is_done {
                    stats.subtask_done += 1;
                }
            }
            if !item.subtasks.is_empty() {
                walk(&item.subtasks, depth + 1, stats);
            }
        }
    }
    let mut stats = StepTreeStats::default();
    walk(steps, 0, &mut stats);
    stats
}

/// Return the active `InProgress` leaf (or first `Pending` node) plus its root/parent title.
pub fn active_node_info(steps: &[StepItem]) -> Option<ActiveNodeInfo> {
    fn find_by_status(
        items: &[StepItem],
        want: StepStatus,
        prefix: &str,
        parent_title: Option<&str>,
        depth: usize,
    ) -> Option<ActiveNodeInfo> {
        for (idx, item) in items.iter().enumerate() {
            let path = if prefix.is_empty() {
                format!("{}", idx + 1)
            } else {
                format!("{prefix}.{}", idx + 1)
            };
            if !item.subtasks.is_empty()
                && let Some(child) =
                    find_by_status(&item.subtasks, want, &path, Some(&item.title), depth + 1)
            {
                return Some(child);
            }
            if item.status == want && !is_power_step(&item.title) {
                return Some(ActiveNodeInfo {
                    id: item.id.clone().unwrap_or_else(|| path.clone()),
                    path,
                    title: item.title.clone(),
                    parent_title: parent_title.map(str::to_string),
                    is_subtask: depth > 0,
                });
            }
        }
        None
    }

    find_by_status(steps, StepStatus::InProgress, "", None, 0)
        .or_else(|| find_by_status(steps, StepStatus::Pending, "", None, 0))
}

/// Collect all unfinished (`Pending` / `InProgress`) non-memory nodes across the entire tree.
pub fn collect_pending_nodes(steps: &[StepItem]) -> Vec<PendingNodeInfo> {
    fn walk(items: &[StepItem], prefix: &str, depth: usize, out: &mut Vec<PendingNodeInfo>) {
        for (idx, item) in items.iter().enumerate() {
            let path = if prefix.is_empty() {
                format!("{}", idx + 1)
            } else {
                format!("{prefix}.{}", idx + 1)
            };
            if !is_memory_step(&item.title)
                && !is_power_step(&item.title)
                && matches!(item.status, StepStatus::Pending | StepStatus::InProgress)
            {
                out.push(PendingNodeInfo {
                    id: item.id.clone().unwrap_or_else(|| path.clone()),
                    path: path.clone(),
                    title: item.title.clone(),
                    status: item.status,
                    depth,
                });
            }
            if !item.subtasks.is_empty() {
                walk(&item.subtasks, &path, depth + 1, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(steps, "", 0, &mut out);
    out
}

/// True if any memory evaluation step in the root list remains `Pending` or `InProgress`.
pub fn has_pending_memory_step(steps: &[StepItem]) -> bool {
    steps.iter().any(|s| {
        is_memory_step(&s.title) && matches!(s.status, StepStatus::Pending | StepStatus::InProgress)
    })
}

/// True if any node in the tree is `StepStatus::InProgress`.
pub fn has_any_in_progress(steps: &[StepItem]) -> bool {
    steps
        .iter()
        .any(|s| s.status == StepStatus::InProgress || has_any_in_progress(&s.subtasks))
}

/// Keep only branches that still have unfinished (`Pending` / `InProgress`) work,
/// preserving hierarchy cleanly for crash recovery and resume prompts.
pub fn extract_open_subtrees(steps: &[StepItem]) -> Vec<StepItem> {
    fn filter_item(item: &StepItem) -> Option<StepItem> {
        let open_children: Vec<StepItem> = item.subtasks.iter().filter_map(filter_item).collect();
        let self_open = matches!(item.status, StepStatus::Pending | StepStatus::InProgress);
        if self_open || !open_children.is_empty() {
            Some(StepItem {
                id: item.id.clone(),
                title: item.title.clone(),
                status: item.status,
                note: item.note.clone(),
                subtasks: open_children,
            })
        } else {
            None
        }
    }
    steps.iter().filter_map(filter_item).collect()
}

fn clip_label(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return text.to_string();
    }
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

fn branch_has_visible_nodes(item: &StepItem, pending_only: bool) -> bool {
    if !pending_only {
        return true;
    }
    matches!(
        item.status,
        StepStatus::Pending | StepStatus::InProgress | StepStatus::Failed
    ) || item
        .subtasks
        .iter()
        .any(|c| branch_has_visible_nodes(c, true))
}

fn subtree_stats_short(item: &StepItem) -> (usize, usize) {
    let mut done = 0usize;
    let mut total = 0usize;
    for child in &item.subtasks {
        total += 1;
        if matches!(child.status, StepStatus::Done | StepStatus::Skipped) {
            done += 1;
        }
        let (cd, ct) = subtree_stats_short(child);
        done += cd;
        total += ct;
    }
    (done, total)
}

#[allow(clippy::too_many_arguments)]
fn render_node_recursive(
    item: &StepItem,
    num_label: &str,
    ancestor_prefix: &str,
    is_last: bool,
    depth: usize,
    opts: &TreeRenderOpts,
    focus_collapse_queued_subs: bool,
    lines: &mut Vec<(String, bool)>,
) {
    let id_tag = if opts.show_ids {
        item.id
            .as_deref()
            .filter(|id| !id.is_empty())
            .map(|id| format!("{id} · "))
            .unwrap_or_default()
    } else {
        String::new()
    };

    let (sub_done, sub_total) = if item.subtasks.is_empty() {
        (0, 0)
    } else {
        subtree_stats_short(item)
    };
    let sub_tag = if opts.show_branch_counts && sub_total > 0 {
        format!(" [{sub_done}/{sub_total}]")
    } else {
        String::new()
    };

    let title_budget = opts.max_title_chars.saturating_sub(depth * 4).max(20);
    let title = clip_label(
        &item.title,
        if opts.max_title_chars == 0 {
            0
        } else {
            title_budget
        },
    );

    let visible_children: Vec<(usize, &StepItem)> = item
        .subtasks
        .iter()
        .enumerate()
        .filter(|(_, c)| branch_has_visible_nodes(c, opts.pending_only))
        .collect();

    let collapse_children = focus_collapse_queued_subs
        && depth == 0
        && item.status == StepStatus::Pending
        && !visible_children.is_empty();

    let extra_queued_note = if collapse_children {
        format!(" (+{} subtareas pendientes)", visible_children.len())
    } else {
        String::new()
    };

    let line = if depth == 0 {
        format!(
            "{num_label}. {} {id_tag}{title}{sub_tag}{extra_queued_note}",
            item.status.symbol()
        )
    } else {
        let branch = if is_last { "└─" } else { "├─" };
        format!(
            "{ancestor_prefix}{branch} {} {id_tag}{title}{sub_tag}{extra_queued_note}",
            item.status.symbol()
        )
    };

    let is_open = matches!(
        item.status,
        StepStatus::Pending | StepStatus::InProgress | StepStatus::Failed
    );
    lines.push((line, is_open));

    if collapse_children {
        return;
    }

    let child_prefix = if depth == 0 {
        "  ".to_string()
    } else if is_last {
        format!("{ancestor_prefix}  ")
    } else {
        format!("{ancestor_prefix}│ ")
    };

    let vis_count = visible_children.len();
    for (vis_idx, (orig_idx, child)) in visible_children.into_iter().enumerate() {
        let child_num = format!("{num_label}.{}", orig_idx + 1);
        render_node_recursive(
            child,
            &child_num,
            &child_prefix,
            vis_idx + 1 == vis_count,
            depth + 1,
            opts,
            focus_collapse_queued_subs,
            lines,
        );
    }
}

fn fit_rendered_lines(
    raw_lines: Vec<(String, bool)>,
    collapsed_done_roots: usize,
    total_pending: usize,
    max_lines: Option<usize>,
    max_chars: Option<usize>,
) -> TreeRenderOutput {
    let mut out_lines: Vec<String> = Vec::new();
    let mut total_chars = 0usize;
    let total_raw = raw_lines.len();
    let line_limit = max_lines.unwrap_or(usize::MAX);
    let char_limit = max_chars.unwrap_or(usize::MAX);

    let reserve_footer = total_raw > line_limit
        || raw_lines
            .iter()
            .map(|(l, _)| l.chars().count() + 1)
            .sum::<usize>()
            > char_limit;
    let footer_reserve_chars = if reserve_footer { 44 } else { 0 };
    let line_cap = if reserve_footer && line_limit > 1 {
        line_limit - 1
    } else {
        line_limit
    };

    let mut shown = 0usize;
    for (line, _) in &raw_lines {
        let line_len = line.chars().count() + usize::from(!out_lines.is_empty());
        if out_lines.len() >= line_cap
            || total_chars + line_len + footer_reserve_chars > char_limit
        {
            break;
        }
        total_chars += line_len;
        out_lines.push(line.clone());
        shown += 1;
    }

    let hidden_pending = raw_lines[shown..].iter().filter(|(_, open)| *open).count();
    let hidden_lines = total_raw.saturating_sub(shown);
    if hidden_lines > 0 {
        let suffix = if hidden_pending > 0 {
            format!("… +{hidden_pending} pendientes más (usa /tasks)")
        } else {
            format!("… +{hidden_lines} más (usa /tasks)")
        };
        out_lines.push(suffix);
    }

    TreeRenderOutput {
        lines: out_lines,
        total_pending,
        hidden_pending,
        collapsed_done_roots,
    }
}

/// Render a hierarchical checklist into compact indented lines.
///
/// Tries full expansion of all matching branches first; if a strict channel budget
/// would clip remaining main tasks behind one massive queued subtask block, falls
/// back to collapsing distant queued root subtasks while expanding the active branch.
pub fn render_tree_lines(steps: &[StepItem], opts: &TreeRenderOpts) -> TreeRenderOutput {
    let stats = tree_stats(steps);
    let total_pending = stats.pending + stats.in_progress + stats.failed;
    let visible_roots: Vec<(usize, &StepItem)> = steps
        .iter()
        .enumerate()
        .filter(|(_, r)| branch_has_visible_nodes(r, opts.pending_only))
        .collect();
    let collapsed_done_roots = steps.len().saturating_sub(visible_roots.len());

    let build = |collapse_queued: bool| -> Vec<(String, bool)> {
        let mut raw_lines = Vec::new();
        if opts.pending_only && collapsed_done_roots > 0 && visible_roots.is_empty() {
            return raw_lines;
        }
        let r_count = visible_roots.len();
        for (vis_idx, (orig_idx, root)) in visible_roots.iter().enumerate() {
            let num = format!("{}", orig_idx + 1);
            render_node_recursive(
                root,
                &num,
                "",
                vis_idx + 1 == r_count,
                0,
                opts,
                collapse_queued,
                &mut raw_lines,
            );
        }
        raw_lines
    };

    let full_lines = build(false);
    let full_chars: usize = full_lines
        .iter()
        .map(|(l, _)| l.chars().count() + 1)
        .sum();
    let fits_full = opts.max_lines.is_none_or(|m| full_lines.len() <= m)
        && opts.max_chars.is_none_or(|c| full_chars <= c);

    if fits_full || !opts.pending_only {
        return fit_rendered_lines(
            full_lines,
            collapsed_done_roots,
            total_pending,
            opts.max_lines,
            opts.max_chars,
        );
    }

    let focused_lines = build(true);
    fit_rendered_lines(
        focused_lines,
        collapsed_done_roots,
        total_pending,
        opts.max_lines,
        opts.max_chars,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(title: &str, status: StepStatus) -> StepItem {
        StepItem::new(title, status)
    }

    fn step_with(title: &str, status: StepStatus, subtasks: Vec<StepItem>) -> StepItem {
        StepItem::with_subtasks(title, status, subtasks)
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
    fn zero_config_means_unlimited_steps() {
        let policy = StepPolicy {
            max_steps: 0,
            max_total_steps: 0,
            ..StepPolicy::default()
        };
        assert_eq!(policy.effective_max(), usize::MAX);
        assert_eq!(policy.effective_total_max(), usize::MAX);
        let raw: Vec<StepItem> = (0..300)
            .map(|i| step(&format!("Paso atómico número {i}"), StepStatus::Pending))
            .collect();
        let out = normalize_steps(raw, &policy).unwrap();
        assert_eq!(out.dropped, 0);
        assert_eq!(out.steps.len(), 301); // 300 + memory step
    }

    #[test]
    fn explicit_large_step_limit_is_not_clamped() {
        let policy = StepPolicy {
            max_steps: 10_000,
            max_total_steps: 50_000,
            ..StepPolicy::default()
        };
        assert_eq!(policy.effective_max(), 10_000);
        assert_eq!(policy.effective_total_max(), 50_000);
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

    #[test]
    fn supports_large_hierarchical_tree_12_by_8_without_dropping() {
        let roots: Vec<StepItem> = (1..=12)
            .map(|r| {
                let subs: Vec<StepItem> = (1..=8)
                    .map(|s| step(&format!("Subtarea {s} de fase {r}"), StepStatus::Pending))
                    .collect();
                step_with(
                    &format!("Fase principal número {r}"),
                    if r == 1 {
                        StepStatus::InProgress
                    } else {
                        StepStatus::Pending
                    },
                    subs,
                )
            })
            .collect();
        let out = normalize_steps(roots, &StepPolicy::default()).unwrap();
        assert_eq!(out.dropped, 0);
        let stats = tree_stats(&out.steps);
        assert_eq!(stats.root_total, 13); // 12 main + memory step
        assert_eq!(stats.subtask_total, 96);
        assert_eq!(stats.total, 109);
        assert_eq!(out.steps[0].id.as_deref(), Some("t1"));
        assert_eq!(out.steps[0].subtasks[0].id.as_deref(), Some("t1.1"));
        assert_eq!(out.steps.last().unwrap().id.as_deref(), Some("mem"));
    }

    #[test]
    fn blocks_marking_parent_done_while_subtasks_remain_open() {
        let raw = vec![step_with(
            "Desarrollar módulo de pagos",
            StepStatus::Done,
            vec![
                step("Diseñar esquema SQL", StepStatus::Done),
                step("Implementar webhook Stripe", StepStatus::Pending),
            ],
        )];
        let err = normalize_steps(raw, &StepPolicy::default()).unwrap_err();
        assert!(err.contains("subtask(s) remain pending/in_progress"), "err: {err}");
    }

    #[test]
    fn promotes_pending_parent_when_subtask_is_in_progress() {
        let raw = vec![step_with(
            "Construir backend de usuarios",
            StepStatus::Pending,
            vec![step("Crear endpoint de registro", StepStatus::InProgress)],
        )];
        let out = normalize_steps(raw, &StepPolicy::default()).unwrap();
        assert_eq!(out.steps[0].status, StepStatus::InProgress);
    }

    #[test]
    fn guards_against_destructive_set_overwrite_and_nests_detours() {
        let policy = StepPolicy::default();
        let mut api_done = step("Crear API del proyecto", StepStatus::Done);
        api_done.note = Some("API base compilada y endpoint health verificado".into());
        let initial = apply_step_command(
            Vec::new(),
            StepCommand::Set {
                steps: vec![
                    api_done,
                    step("Implementar autenticación", StepStatus::InProgress),
                    step("Desplegar interfaz web", StepStatus::Pending),
                ],
            },
            &policy,
        )
        .unwrap()
        .steps;

        // Flat unrelated overwrite must be refused while main tasks remain open.
        let err = apply_step_command(
            initial.clone(),
            StepCommand::Set {
                steps: vec![
                    step("Revisar página web externa", StepStatus::InProgress),
                    step("Resumir hallazgos", StepStatus::Pending),
                ],
            },
            &policy,
        )
        .unwrap_err();
        assert!(err.contains("Refused destructive overwrite"), "got: {err}");

        // Adding the detour as subtasks under the active task preserves main work.
        let nested = apply_step_command(
            initial,
            StepCommand::AddSubtasks {
                parent_id: None, // auto-selects t2
                steps: vec![
                    step("Inspeccionar página web solicitada", StepStatus::InProgress),
                    step("Responder duda puntual del sitio", StepStatus::Pending),
                ],
                prepend: false,
            },
            &policy,
        )
        .unwrap();
        assert_eq!(nested.steps.len(), 4); // t1, t2, t3, mem
        // Three subtasks: the two added, plus the resume subtask that keeps
        // t2's own objective alive now that t2 stopped being a leaf.
        assert_eq!(nested.steps[1].subtasks.len(), 3);
        assert_eq!(
            nested.steps[1].subtasks[2].title,
            "Implementar autenticación",
            "the parent's objective must survive as a trailing resume subtask"
        );
        assert_eq!(nested.steps[2].title, "Desplegar interfaz web");

        // Bulk-closing both leaves in one call is rejected.
        let bulk_err = apply_step_command(
            nested.steps.clone(),
            StepCommand::UpdateNodes {
                updates: vec![
                    NodePatch {
                        target: "t2.1".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        note: Some("Página revisada y DOM extraído sin errores".into()),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                    NodePatch {
                        target: "t2.2".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        note: Some("Duda puntual validada contra documentación oficial".into()),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                ],
            },
            &policy,
        )
        .unwrap_err();
        assert!(bulk_err.contains("Cannot mark 2 leaf steps"), "got: {bulk_err}");

        // Closing without concrete verification evidence is rejected.
        let note_err = apply_step_command(
            nested.steps.clone(),
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2.1".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("listo".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap_err();
        assert!(note_err.contains("concrete verification `note`"), "got: {note_err}");

        // Out-of-order jump to t2.2 or t3 is rejected.
        let order_err = apply_step_command(
            nested.steps.clone(),
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t3".into(),
                    title: None,
                    status: Some(StepStatus::InProgress),
                    note: None,
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap_err();
        assert!(order_err.contains("earlier step [t2.1]"), "got: {order_err}");

        // Close t2.1 alone -> auto-advances t2.2 to in_progress.
        let step1 = apply_step_command(
            nested.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2.1".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("Página revisada y respuesta HTTP 200 confirmada".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(step1.steps[1].subtasks[0].status, StepStatus::Done);
        assert_eq!(step1.steps[1].subtasks[1].status, StepStatus::InProgress);
        assert!(step1.notes(2).contains("[ACTIVE STEP FOCUS]"));

        // Close t2.2 -> the parent's own objective (t2.3, the resume subtask)
        // is still open, so t2 is NOT resumable yet: the detour did not eat the
        // work it interrupted.
        let resumed = apply_step_command(
            step1.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2.2".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("Resumen puntual entregado con rutas verificadas".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(
            resumed.steps[1].subtasks[2].status,
            StepStatus::InProgress,
            "the resume subtask must become the active leaf"
        );
        assert_eq!(
            resumed.steps[1].subtasks[2].title,
            "Implementar autenticación"
        );
        assert_eq!(resumed.steps[2].status, StepStatus::Pending);

        // Closing the resume subtask leaves the parent resumable.
        let resumed = apply_step_command(
            resumed.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2.3".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("Autenticación implementada y probada en local".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(resumed.resumable_parents.len(), 1);
        assert_eq!(resumed.resumable_parents[0].0, "t2");
        assert_eq!(resumed.steps[2].status, StepStatus::Pending);
        assert!(resumed.notes(2).contains("[checklist resume]"));

        // Closing parent t2 auto-advances main task t3 to in_progress.
        let closed = apply_step_command(
            resumed.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: None,
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(closed.steps[1].status, StepStatus::Done);
        assert_eq!(closed.steps[2].status, StepStatus::InProgress);
    }

    #[test]
    fn deserializes_legacy_flat_json_without_id_or_subtasks() {
        let raw = r#"[{"title":"Paso antiguo","status":"pending"}]"#;
        let parsed: Vec<StepItem> = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].title, "Paso antiguo");
        assert!(parsed[0].id.is_none());
        assert!(parsed[0].subtasks.is_empty());
    }

    #[test]
    fn render_tree_shows_full_pending_hierarchy() {
        let steps = vec![
            step("Fase ya terminada", StepStatus::Done),
            step_with(
                "Construir aplicación",
                StepStatus::InProgress,
                vec![
                    step("Configurar servidor", StepStatus::Done),
                    step("Corregir error de red", StepStatus::InProgress),
                ],
            ),
            step("Publicar versión final", StepStatus::Pending),
        ];
        let mut norm = normalize_steps(steps, &StepPolicy::default()).unwrap().steps;
        assign_missing_ids(&mut norm);
        let rendered = render_tree_lines(&norm, &TreeRenderOpts::default());
        let joined = rendered.lines.join("\n");
        assert!(!joined.contains("Fase ya terminada"), "done root collapsed: {joined}");
        assert!(joined.contains("2. ◐ t2 · Construir aplicación [1/2]"), "got: {joined}");
        assert!(joined.contains("└─ ◐ t2.2 · Corregir error de red"), "got: {joined}");
        assert!(joined.contains("3. ○ t3 · Publicar versión final"), "got: {joined}");
    }

    /// A detour nested under a leaf task must not orphan that task's own
    /// objective. Before this, prepending a detour turned the leaf into a
    /// container and its title stopped being represented anywhere, so closing
    /// the detour left the parent with no open descendants and the runtime let
    /// it be marked `done` without ever doing the work — exactly how a whole
    /// planned task got dropped after an urgent detour.
    #[test]
    fn detour_under_a_leaf_preserves_the_parent_objective() {
        let policy = StepPolicy::default();
        let initial = apply_step_command(
            Vec::new(),
            StepCommand::Set {
                steps: vec![
                    step("Reorganizar el menú de ajustes", StepStatus::InProgress),
                    step("Publicar en GitHub", StepStatus::Pending),
                ],
            },
            &policy,
        )
        .unwrap()
        .steps;

        // Urgent detour prepended under the active leaf t1.
        let detoured = apply_step_command(
            initial,
            StepCommand::AddSubtasks {
                parent_id: Some("t1".into()),
                steps: vec![step("Arreglar el volumen del teclado", StepStatus::Pending)],
                prepend: true,
            },
            &policy,
        )
        .unwrap();

        let subs = &detoured.steps[0].subtasks;
        assert_eq!(subs.len(), 2, "detour + resume subtask");
        assert_eq!(subs[0].title, "Arreglar el volumen del teclado");
        assert_eq!(
            subs[1].title, "Reorganizar el menú de ajustes",
            "the parent's objective must survive as a trailing subtask"
        );
        assert_eq!(subs[1].status, StepStatus::Pending);

        // Closing the detour must NOT let the parent be closed: its own
        // objective is still open.
        let after_detour = apply_step_command(
            detoured.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t1.1".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("Volumen arreglado y verificado con las teclas reales".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(
            after_detour.steps[0].subtasks[1].status,
            StepStatus::InProgress,
            "the resume subtask must become the active leaf"
        );
        let close_err = apply_step_command(
            after_detour.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t1".into(),
                    title: None,
                    status: Some(StepStatus::Done),
                    note: Some("Todo listo y publicado en el repositorio".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap_err();
        assert!(
            close_err.contains("remain pending/in_progress"),
            "closing the parent with its objective still open must be refused, got: {close_err}"
        );
    }

    #[test]
    fn prepend_detour_switches_focus_and_future_clarification_edits_stay_allowed() {
        let policy = StepPolicy::default();
        let initial = apply_step_command(
            Vec::new(),
            StepCommand::Set {
                steps: vec![
                    step_with(
                        "Construir backend",
                        StepStatus::InProgress,
                        vec![step("Implementar servicio principal", StepStatus::InProgress)],
                    ),
                    step("Preparar despliegue final", StepStatus::Pending),
                ],
            },
            &policy,
        )
        .unwrap()
        .steps;

        // Clarifying future task t2 (title + pending subtask) succeeds without losing focus on t1.1.
        let clarified = apply_step_command(
            initial,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: "t2".into(),
                    title: Some("Preparar despliegue con rollback".into()),
                    status: None,
                    note: None,
                    subtasks: None,
                    add_subtasks: vec![step("Validar migración reversible", StepStatus::Pending)],
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(active_non_memory_leaf_id(&clarified.steps).as_deref(), Some("t1.1"));
        assert_eq!(clarified.steps[1].title, "Preparar despliegue con rollback");
        // Two subtasks: the one that was added, plus the resume subtask that
        // preserves t2's own objective now that it stopped being a leaf.
        assert_eq!(clarified.steps[1].subtasks.len(), 2);
        assert_eq!(
            clarified.steps[1].subtasks[0].title,
            "Validar migración reversible"
        );
        assert_eq!(
            clarified.steps[1].subtasks[1].title,
            "Preparar despliegue con rollback",
            "the parent's objective must survive as a resume subtask"
        );

        // Prepending urgent detour on active t1 switches focus to the new detour leaf.
        let detoured = apply_step_command(
            clarified.steps,
            StepCommand::AddSubtasks {
                parent_id: Some("t1".into()),
                steps: vec![step("Atender regresión urgente en API", StepStatus::Pending)],
                prepend: true,
            },
            &policy,
        )
        .unwrap();
        let first_sub = &detoured.steps[0].subtasks[0];
        let old_sub = &detoured.steps[0].subtasks[1];
        assert_eq!(first_sub.title, "Atender regresión urgente en API");
        assert_eq!(first_sub.status, StepStatus::InProgress);
        assert_eq!(old_sub.status, StepStatus::Pending);
        let first_sub_id = first_sub.id.clone().unwrap();

        // Evidence note validation rejects vague text and single-word strings.
        assert!(!is_valid_evidence_note(Some("listo")));
        assert!(!is_valid_evidence_note(Some("todo bien ok")));
        assert!(!is_valid_evidence_note(Some("aaaaaaaaaaaaaaa")));
        assert!(is_valid_evidence_note(Some("Compilado y 24 pruebas en verde")));

        // Skipped leaf requires a brief reason (>= 8 chars).
        let skip_err = apply_step_command(
            detoured.steps,
            StepCommand::UpdateNodes {
                updates: vec![NodePatch {
                    target: first_sub_id,
                    title: None,
                    status: Some(StepStatus::Skipped),
                    note: Some("no".into()),
                    subtasks: None,
                    add_subtasks: Vec::new(),
                    prepend_subtasks: false,
                }],
            },
            &policy,
        )
        .unwrap_err();
        assert!(skip_err.contains("requires a brief `note`"), "got: {skip_err}");
    }
}

#[cfg(test)]
mod power_placement_tests {
    use super::*;

    #[test]
    fn shutdown_must_be_last() {
        let ok = vec![
            StepItem::new("Compilar", StepStatus::Pending),
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
        ];
        assert!(validate_power_placement(&ok).is_ok());

        let bad = vec![
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
            StepItem::new("Compilar", StepStatus::Pending),
        ];
        let err = validate_power_placement(&bad).unwrap_err();
        assert!(err.contains("LAST entry"), "{err}");
    }

    #[test]
    fn reboot_may_sit_anywhere() {
        let steps = vec![
            StepItem::new("[power] Reiniciar el equipo y continuar", StepStatus::Pending),
            StepItem::new("Compilar", StepStatus::Pending),
            StepItem::new("Guardar memoria y evaluar workflows", StepStatus::Pending),
        ];
        assert!(validate_power_placement(&steps).is_ok());
    }

    #[test]
    fn a_plan_without_power_steps_is_untouched() {
        let steps = vec![StepItem::new("Compilar", StepStatus::Pending)];
        assert!(validate_power_placement(&steps).is_ok());
    }

    #[test]
    fn shutdown_before_the_trailing_memory_step_is_already_last() {
        let steps = vec![
            StepItem::new("Compilar", StepStatus::Done),
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
            StepItem::new("Guardar en memoria lo aprendido", StepStatus::Pending),
        ];
        assert!(validate_power_placement(&steps).is_ok());
    }

    #[test]
    fn the_agent_cannot_complete_or_move_a_power_step() {
        let before = vec![
            StepItem::new("Compilar", StepStatus::Done),
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
        ];
        let mut done = before.clone();
        done[1].status = StepStatus::Done;
        let err = validate_power_step_integrity(&before, &done).unwrap_err();
        assert!(err.contains("power guard"), "{err}");

        let mut moved = vec![
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
            StepItem::new("Compilar", StepStatus::Done),
        ];
        moved[0].status = StepStatus::Pending;
        assert!(validate_power_step_integrity(&before, &moved).is_err());

        // Cancelling is allowed: skipped or removed.
        let mut skipped = before.clone();
        skipped[1].status = StepStatus::Skipped;
        assert!(validate_power_step_integrity(&before, &skipped).is_ok());
        let removed = vec![StepItem::new("Compilar", StepStatus::Done)];
        assert!(validate_power_step_integrity(&before, &removed).is_ok());
    }

    #[test]
    fn a_pending_power_step_is_not_work_the_agent_owes() {
        let steps = vec![
            StepItem::new("Compilar", StepStatus::Done),
            StepItem::new("[power] Apagar el equipo al terminar", StepStatus::Pending),
        ];
        assert!(!has_open_non_memory_nodes(&steps));
        assert!(has_pending_power_step(&steps));
        assert!(collect_pending_nodes(&steps).is_empty());
        assert!(active_node_info(&steps).is_none());
    }

    #[test]
    fn a_shutdown_fires_once_the_work_plan_is_closed() {
        let title = "[power] Apagar el equipo al terminar";
        let open = vec![
            StepItem::new("Compilar", StepStatus::InProgress),
            StepItem::new(title, StepStatus::Pending),
        ];
        assert!(!power_step_ready(&open, title));
        let closed = vec![
            StepItem::new("Compilar", StepStatus::Done),
            StepItem::new(title, StepStatus::Pending),
        ];
        assert!(power_step_ready(&closed, title));
    }

    #[test]
    fn a_reboot_fires_when_the_work_before_it_is_closed() {
        let title = "[power] Reiniciar el equipo y continuar el plan";
        let steps = vec![
            StepItem::new("Compilar", StepStatus::Done),
            StepItem::new(title, StepStatus::Pending),
            StepItem::new("Publicar", StepStatus::Pending),
        ];
        assert!(power_step_ready(&steps, title));
        let blocked = vec![
            StepItem::new("Compilar", StepStatus::InProgress),
            StepItem::new(title, StepStatus::Pending),
            StepItem::new("Publicar", StepStatus::Pending),
        ];
        assert!(!power_step_ready(&blocked, title));
    }
}

#[cfg(test)]
mod workflow_nesting_tests {
    use super::*;

    fn policy() -> StepPolicy {
        StepPolicy::default()
    }

    #[test]
    fn workflow_steps_nest_under_the_active_task() {
        // A plan with step 4 still open: the workflow must expand INSIDE it,
        // not replace the whole list.
        let plan = vec![
            StepItem::new("Preparar el entorno", StepStatus::Done),
            StepItem::new("Compilar la app", StepStatus::InProgress),
            StepItem::new("Publicar", StepStatus::Pending),
        ];
        let active = active_node_info(&plan).expect("an active task exists");
        let children = vec![
            StepItem::new("Ejecutar gradle assembleDebug", StepStatus::Pending),
            StepItem::new("Instalar el APK", StepStatus::Pending),
        ];
        let out = apply_step_command(
            plan,
            StepCommand::AddSubtasks {
                parent_id: Some(active.id),
                steps: children,
                prepend: false,
            },
            &policy(),
        )
        .expect("nesting must be accepted");

        // The three original steps survive, plus the auto-appended memory step.
        assert_eq!(out.steps.len(), 4, "{:?}", out.steps);
        assert!(
            out.steps.iter().any(|s| is_memory_step(&s.title)),
            "the memory step is still appended last"
        );
        let compile = out
            .steps
            .iter()
            .find(|s| s.title.contains("Compilar"))
            .expect("the compile step still exists");
        assert!(
            compile.subtasks.iter().any(|s| s.title.contains("gradle")),
            "the workflow steps expanded inside the compile step: {:?}",
            compile.subtasks
        );
    }

    #[test]
    fn a_workflow_on_an_empty_plan_becomes_the_plan() {
        let children = vec![StepItem::new("Paso uno", StepStatus::Pending)];
        let out = apply_step_command(
            Vec::new(),
            StepCommand::Set { steps: children },
            &policy(),
        )
        .expect("set on an empty plan is fine");
        // The plan keeps its own step and gains the trailing memory step.
        assert_eq!(out.steps.len(), 2, "{:?}", out.steps);
        assert_eq!(out.steps[0].title, "Paso uno");
    }
}
