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
use std::collections::HashSet;

/// Absolute ceiling per sibling list level (root or direct subtasks of one node).
pub const HARD_MAX_STEPS: usize = 200;
/// Default ceiling per sibling list level when config does not override it.
pub const DEFAULT_MAX_STEPS: usize = 60;
/// Absolute ceiling for total nodes across the entire hierarchical task tree.
pub const HARD_MAX_TOTAL_STEPS: usize = 500;
/// Default ceiling for total nodes across the entire tree (e.g. 12 main tasks + 80+ subtasks).
pub const DEFAULT_MAX_TOTAL_STEPS: usize = 250;
/// Maximum allowed nesting depth (0 = root, up to 5 = nested sub-subtasks).
pub const MAX_TREE_DEPTH: usize = 6;
/// Default minimum plan size suggested to the model for non-trivial work.
pub const DEFAULT_MIN_PLAN_STEPS: usize = 8;
/// Longest accepted step title, in characters.
pub const MAX_TITLE_CHARS: usize = 140;
/// Longest accepted explicit step id, in characters.
pub const MAX_ID_CHARS: usize = 32;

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
    /// Maximum number of sibling steps accepted at any single level (clamped to [`HARD_MAX_STEPS`]).
    pub max_steps: usize,
    /// Maximum number of total nodes across the entire tree (clamped to [`HARD_MAX_TOTAL_STEPS`]).
    pub max_total_steps: usize,
    /// Append (or move to the end of root) the mandatory memory-evaluation step.
    pub auto_memory_step: bool,
    /// Reject titles that look like shell commands, flags, or tool names.
    pub reject_command_steps: bool,
}

impl Default for StepPolicy {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_total_steps: DEFAULT_MAX_TOTAL_STEPS,
            auto_memory_step: true,
            reject_command_steps: true,
        }
    }
}

impl StepPolicy {
    /// Per-level ceiling actually applied, always inside `1..=HARD_MAX_STEPS`.
    pub fn effective_max(&self) -> usize {
        self.max_steps.clamp(1, HARD_MAX_STEPS)
    }

    /// Total-tree ceiling actually applied across all tasks and subtasks.
    pub fn effective_total_max(&self) -> usize {
        let level_max = self.effective_max();
        if self.max_total_steps == 0 {
            level_max
                .saturating_mul(4)
                .clamp(DEFAULT_MAX_TOTAL_STEPS, HARD_MAX_TOTAL_STEPS)
        } else {
            self.max_total_steps.clamp(level_max, HARD_MAX_TOTAL_STEPS)
        }
    }
}

/// Targeted node mutation inside [`StepCommand::UpdateNodes`].
#[derive(Debug, Clone)]
pub struct NodePatch {
    pub target: String,
    pub title: Option<String>,
    pub status: Option<StepStatus>,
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
    /// Extra guidance appended to the tool result so the model self-corrects or resumes parents.
    pub fn notes(&self, min_plan_steps: usize) -> String {
        let mut out = String::new();
        if self.dropped > 0 {
            out.push_str(&format!(
                "\n[checklist] {} step(s) dropped: per-level ceiling is {} and total tree ceiling is {}. Merge micro-actions instead of exceeding tree capacity.",
                self.dropped, self.max_steps, self.max_total_steps
            ));
        }
        if self.memory_step_added {
            out.push_str(
                "\n[checklist] A final root step to evaluate Kaede Memory, Credential Vault, and Workflows was appended automatically: \
                 persist durable facts (`memory_write`/`memory_update`) or secrets (`credential`), and evaluate the workflow \
                 (if a matched workflow was 100% exact confirm via `workflow(action='record_run')`, otherwise minimize/edit steps via `workflow(action='optimize')`, \
                 or save a new repeatable flow via `workflow(action='save')`; mark `skipped` if one-off).",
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

fn parse_step_item_json(item: &Value, depth: usize) -> Result<StepItem, String> {
    if depth >= MAX_TREE_DEPTH {
        return Err(format!(
            "task tree exceeds maximum nesting depth of {MAX_TREE_DEPTH}"
        ));
    }
    let obj = item
        .as_object()
        .ok_or_else(|| "each step must be a JSON object".to_string())?;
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
    let raw_subs = obj
        .get("subtasks")
        .or_else(|| obj.get("children"))
        .and_then(|v| v.as_array());
    let mut subtasks = Vec::new();
    if let Some(arr) = raw_subs {
        if arr.len() > HARD_MAX_STEPS {
            return Err(format!(
                "maximum {HARD_MAX_STEPS} subtasks allowed at one level, got {}",
                arr.len()
            ));
        }
        subtasks.reserve(arr.len());
        for sub in arr {
            subtasks.push(parse_step_item_json(sub, depth + 1)?);
        }
    }
    Ok(StepItem {
        id,
        title,
        status,
        subtasks,
    })
}

fn parse_step_array_json(arr: &[Value], depth: usize) -> Result<Vec<StepItem>, String> {
    if arr.len() > HARD_MAX_STEPS {
        return Err(format!(
            "maximum {HARD_MAX_STEPS} steps allowed at one level, got {}",
            arr.len()
        ));
    }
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
            let self_count = usize::from(!is_memory_step(&s.title));
            self_count + count_non_memory_nodes(&s.subtasks)
        })
        .sum()
}

/// True when any non-memory node in the subtree is `Pending` or `InProgress`.
pub fn item_has_open_work(item: &StepItem) -> bool {
    let self_open = !is_memory_step(&item.title)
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

        if policy.auto_memory_step && is_memory_step(&title) && norm_subs.is_empty() {
            if depth == 0 || memory_step.is_none() {
                *memory_step = Some(StepItem {
                    id,
                    title,
                    status: item.status,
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

/// Apply a [`StepCommand`] against the session's existing checklist, enforcing tree
/// integrity, non-destructive overwrites, outcome validation, and memory-step trailing.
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
            normalize_steps(steps, policy)
        }
        StepCommand::Replace { steps, reason } => {
            if reason.trim().is_empty() {
                return Err(
                    "action='replace' requires a non-empty 'reason' explaining why the previous plan was cancelled or replaced."
                        .to_string(),
                );
            }
            normalize_steps(steps, policy)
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
            if prepend {
                let mut combined = steps;
                combined.append(&mut parent.subtasks);
                parent.subtasks = combined;
            } else {
                parent.subtasks.extend(steps);
            }
            let mut norm = normalize_steps(working, policy)?;
            collect_resumable_parents(&existing, &norm.steps, &mut norm.resumable_parents);
            Ok(norm)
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
            let mut norm = normalize_steps(working, policy)?;
            collect_resumable_parents(&existing, &norm.steps, &mut norm.resumable_parents);
            Ok(norm)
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
                if let Some(new_subs) = patch.subtasks {
                    node.subtasks = new_subs;
                }
                if !patch.add_subtasks.is_empty() {
                    if patch.prepend_subtasks {
                        let mut combined = patch.add_subtasks;
                        combined.append(&mut node.subtasks);
                        node.subtasks = combined;
                    } else {
                        node.subtasks.extend(patch.add_subtasks);
                    }
                }
            }
            let mut norm = normalize_steps(working, policy)?;
            collect_resumable_parents(&existing, &norm.steps, &mut norm.resumable_parents);
            Ok(norm)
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
            let mut norm = normalize_steps(working, policy)?;
            collect_resumable_parents(&existing, &norm.steps, &mut norm.resumable_parents);
            Ok(norm)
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
            if item.status == want {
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
        let initial = apply_step_command(
            Vec::new(),
            StepCommand::Set {
                steps: vec![
                    step("Crear API del proyecto", StepStatus::Done),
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
        assert_eq!(nested.steps[1].subtasks.len(), 2);
        assert_eq!(nested.steps[2].title, "Desplegar interfaz web");

        // Complete subtasks while leaving parent t2 open -> triggers resume cue.
        let resumed = apply_step_command(
            nested.steps,
            StepCommand::UpdateNodes {
                updates: vec![
                    NodePatch {
                        target: "t2.1".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                    NodePatch {
                        target: "t2.2".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                ],
            },
            &policy,
        )
        .unwrap();
        assert_eq!(resumed.resumable_parents.len(), 1);
        assert_eq!(resumed.resumable_parents[0].0, "t2");
        assert!(resumed.notes(2).contains("[checklist resume]"));

        // Batch-complete leaf, close parent, and advance main root in one call.
        let closed = apply_step_command(
            resumed.steps,
            StepCommand::UpdateNodes {
                updates: vec![
                    NodePatch {
                        target: "t2".into(),
                        title: None,
                        status: Some(StepStatus::Done),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                    NodePatch {
                        target: "t3".into(),
                        title: None,
                        status: Some(StepStatus::InProgress),
                        subtasks: None,
                        add_subtasks: Vec::new(),
                        prepend_subtasks: false,
                    },
                ],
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
}
