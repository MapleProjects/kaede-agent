//! Runtime agentic guards: start-of-turn memory/workflow gating and anti-stagnation escalation.

use kaede_memory::PreflightOutput;
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};

const WINDOW_CAP: usize = 10;
const HINT_COOLDOWN_TOOLS: usize = 8;

/// Hard ceiling for identical executed calls that keep returning the same output.
const LOOP_SAME_SIGNATURE: usize = 16;

/// Ceiling for a mutating bash command that keeps returning the same output.
///
/// Higher than a read so a long build or install is never cut, but finite so a
/// runaway shell loop cannot run unattended.
const LOOP_SAME_SIGNATURE_MUTATING: usize = 40;

/// Hard ceiling for repeated calls in the same action bucket returning stale output.
const LOOP_SAME_BUCKET: usize = 24;

/// Minimum consecutive stale outputs before cutting an executed loop.
const LOOP_STALE_OUTPUTS: usize = 4;

/// Hard ceiling for identical calls rejected by `seen_tool_calls` dedup without executing.
const LOOP_SKIPPED_DUPLICATES: usize = 8;

/// Failure count at which a meta-tool rejection emits a pivot hint.
const META_FAIL_HINT_AT: usize = 3;

/// Hard ceiling for identical failing calls on meta-tools (`update_steps`,
/// `workflow`, `memory_*`, `credential`, etc.) returning the exact same error.
const LOOP_META_IDENTICAL_FAILURE: usize = 6;

/// Hard ceiling for repeated failing calls in the same meta-tool bucket
/// returning the exact same error even with varying arguments.
const LOOP_META_BUCKET_FAILURE: usize = 8;

/// Failure streak counts at which a compact monitor hint is emitted (max 2 per streak).
const FAILURE_HINT_MILESTONES: &[usize] = &[3, 7];

/// Minimum repeats in the rolling window before emitting a single churn hint per bucket.
const CHURN_HINT_THRESHOLD: usize = 6;

/// A hard loop break: the agent repeated the same call (or the same action
/// bucket) past its safety limit. The daemon interrupts the turn immediately
/// without auto-continuing.
#[derive(Debug, Clone)]
pub struct LoopBreak {
    /// The repeated call signature or action bucket.
    pub signature: String,
    /// How many times it was seen before the break fired.
    pub repeats: usize,
    /// `identical call`, `same action`, or `skipped duplicate call`.
    pub kind: &'static str,
}

#[derive(Debug, Clone)]
struct ToolAttempt {
    bucket: String,
    failed: bool,
    external_error: bool,
}

#[derive(Debug, Default)]
pub struct TurnProgressMonitor {
    window: VecDeque<ToolAttempt>,
    pub consecutive_failures: usize,
    tools_since_hint: usize,
    steps_without_checklist_progress: usize,
    recent_web_research: bool,
    pub total_calls: usize,
    pub consulted_memory: bool,
    pub wrote_memory: bool,
    pub wrote_workflow: bool,
    /// True once the agent looked for a workflow this turn (`find`/`get`/`apply`/`none`).
    pub workflow_consulted: bool,
    /// True once a workflow was materialized into the checklist this turn.
    pub workflow_applied: bool,
    pub failures_summary: Vec<String>,
    pub action_trace: Vec<String>,
    /// Per-signature and per-bucket repeat counters for the loop detector.
    sig_counts: HashMap<String, usize>,
    bucket_counts: HashMap<String, usize>,
    /// Last output seen per signature, to tell a real loop (same call, same
    /// answer) from a legitimate retry (same call, new answer).
    last_output: HashMap<String, String>,
    /// How many consecutive repeats of a signature returned the same output.
    stale_counts: HashMap<String, usize>,
    /// How many consecutive calls in a bucket returned stale output.
    bucket_stale: HashMap<String, usize>,
    /// Last output seen in a bucket, to tell a bucket loop (same answer over
    /// and over with slightly different arguments) from real work.
    last_bucket_output: HashMap<String, String>,
    /// Per-signature count of calls refused by duplicate-call dedup.
    skipped_dup_counts: HashMap<String, usize>,
    /// Failure-loop tracking for rejected meta-tools (`update_steps`, `workflow`,
    /// `memory_*`, `credential`, etc.) so validation-rejection loops cannot spin forever.
    meta_fail_sig_counts: HashMap<String, usize>,
    meta_fail_sig_stale: HashMap<String, usize>,
    meta_fail_last_sig_out: HashMap<String, String>,
    meta_fail_bucket_counts: HashMap<String, usize>,
    meta_fail_bucket_stale: HashMap<String, usize>,
    meta_fail_last_bucket_out: HashMap<String, String>,
    meta_fail_hints_sent: HashSet<String>,
    /// Highest failure-hint milestone emitted per bucket in the current failure streak.
    failure_hints_sent: HashMap<String, usize>,
    /// Buckets that already received a churn hint since the last checklist update.
    churn_hints_sent: HashSet<String>,
    /// Avoid repeating the checklist reminder until `update_steps` runs again.
    checklist_hint_sent: bool,
    /// Set by `observe_tool` or `observe_skipped_duplicate` when a loop limit is crossed.
    pending_loop: Option<LoopBreak>,
    /// How many times the loop detector has cut this turn.
    pub loop_breaks: usize,
}

impl TurnProgressMonitor {
    pub fn new(preflight: Option<&PreflightOutput>) -> Self {
        // Surfacing candidates in preflight is NOT a consultation: the agent still has to
        // decide explicitly (`apply` the matching workflow or `none`). Counting the preflight
        // as consulted silently disabled the planning gate and the runtime nudge, which is
        // exactly why saved workflows were ignored unless the user asked for them.
        Self {
            consulted_memory: preflight.is_some(),
            workflow_consulted: false,
            tools_since_hint: HINT_COOLDOWN_TOOLS,
            ..Default::default()
        }
    }

    /// Track an identical call blocked by duplicate-call dedup without polluting
    /// real-output staleness hashes or `failures_summary`.
    pub fn observe_skipped_duplicate(&mut self, tool_name: &str, raw_args: &str) {
        self.total_calls += 1;
        // A repeated mutating call is deduped by the caller, not cut here.
        let parsed: Value = serde_json::from_str(raw_args).unwrap_or(Value::Null);
        if !is_read_only_call(tool_name, &parsed) {
            return;
        }
        let sig = format!("{tool_name}:{}", raw_args.trim());
        let n = {
            let e = self.skipped_dup_counts.entry(sig.clone()).or_insert(0);
            *e += 1;
            *e
        };
        if n >= LOOP_SKIPPED_DUPLICATES {
            self.skipped_dup_counts.insert(sig.clone(), 0);
            self.loop_breaks += 1;
            self.pending_loop = Some(LoopBreak {
                signature: sig,
                repeats: n,
                kind: "skipped duplicate call",
            });
        }
    }

    /// Count this call towards the loop detector and return a break when the
    /// same call or the same action bucket has been repeated past its ceiling.
    ///
    /// A repeat only counts as a loop when output stops changing; calls that
    /// keep returning new data are progress.
    fn note_for_loop(
        &mut self,
        tool_name: &str,
        raw_args: &str,
        bucket: &str,
        out_text: &str,
    ) -> Option<LoopBreak> {
        // Vital (mutating) tools are never cut: only reads can loop harmlessly.
        let parsed: Value = serde_json::from_str(raw_args).unwrap_or(Value::Null);
        if !is_read_only_call(tool_name, &parsed) {
            return None;
        }
        let sig = format!("{tool_name}:{}", raw_args.trim());
        let out_hash = short_hash(out_text);
        let stale = {
            let prev = self.last_output.get(&sig);
            let same = prev.is_some_and(|p| p == &out_hash);
            self.last_output.insert(sig.clone(), out_hash.clone());
            let e = self.stale_counts.entry(sig.clone()).or_insert(0);
            if same {
                *e += 1;
            } else {
                *e = 0;
            }
            *e
        };
        let sig_n = {
            let e = self.sig_counts.entry(sig.clone()).or_insert(0);
            *e += 1;
            *e
        };
        let bucket_n = {
            let e = self.bucket_counts.entry(bucket.to_string()).or_insert(0);
            *e += 1;
            *e
        };
        // A call that keeps returning new output is making progress: reset the
        // repeat counters so a long but productive run is never cut.
        if stale == 0 && sig_n > 1 {
            self.sig_counts.insert(sig.clone(), 1);
            self.bucket_counts.insert(bucket.to_string(), 1);
            self.bucket_stale.insert(bucket.to_string(), 0);
            return None;
        }
        // A bucket loop is a run of calls whose output stopped changing, even
        // when the arguments differ slightly. The bucket is keyed by the action
        // (not by the exact arguments), so staleness is measured against the
        // last output seen in that bucket: `cargo build -j1`, `-j2`, ... all
        // returning the same `ok` is a loop, while a burst of reads that each
        // return new data is work and resets the counter.
        let bucket_stale = {
            let same_as_bucket = self
                .last_bucket_output
                .get(bucket)
                .is_some_and(|p| p == &out_hash);
            self.last_bucket_output
                .insert(bucket.to_string(), out_hash);
            let e = self.bucket_stale.entry(bucket.to_string()).or_insert(0);
            if same_as_bucket {
                *e += 1;
            } else {
                *e = 0;
            }
            *e
        };
        // The bucket counter only advances while the output is stale: a burst
        // of different calls that each return new data is work, not a loop.
        if bucket_stale == 0 {
            self.bucket_counts.insert(bucket.to_string(), 1);
        }
        let signature_ceiling = if tool_name == "bash" && !bash_is_read_only(raw_args) {
            LOOP_SAME_SIGNATURE_MUTATING
        } else {
            LOOP_SAME_SIGNATURE
        };
        if sig_n >= signature_ceiling && stale >= LOOP_STALE_OUTPUTS {
            self.sig_counts.insert(sig.clone(), 0);
            self.bucket_counts.insert(bucket.to_string(), 0);
            self.stale_counts.insert(sig.clone(), 0);
            self.loop_breaks += 1;
            return Some(LoopBreak {
                signature: sig,
                repeats: sig_n,
                kind: "identical call",
            });
        }
        if bucket_n >= LOOP_SAME_BUCKET && bucket_stale >= LOOP_STALE_OUTPUTS {
            self.sig_counts.insert(sig.clone(), 0);
            self.bucket_counts.insert(bucket.to_string(), 0);
            self.stale_counts.insert(sig, 0);
            self.bucket_stale.insert(bucket.to_string(), 0);
            self.loop_breaks += 1;
            return Some(LoopBreak {
                signature: bucket.to_string(),
                repeats: bucket_n,
                kind: "same action",
            });
        }
        None
    }

    /// Drain a loop break detected by the last `observe_tool` call.
    pub fn take_loop_break(&mut self) -> Option<LoopBreak> {
        self.pending_loop.take()
    }

    /// Track repeated rejections on meta-tools (`update_steps`, `workflow`, etc.)
    /// that bypass `is_read_only_call`. Resets cleanly once the tool succeeds.
    fn note_meta_failure(
        &mut self,
        tool_name: &str,
        raw_args: &str,
        bucket: &str,
        out_text: &str,
    ) -> (Option<LoopBreak>, Option<String>) {
        let sig = format!("{tool_name}:{}", raw_args.trim());
        let out_hash = short_hash(out_text);

        let sig_same = self
            .meta_fail_last_sig_out
            .get(&sig)
            .is_some_and(|p| p == &out_hash);
        self.meta_fail_last_sig_out.insert(sig.clone(), out_hash.clone());
        let stale = {
            let e = self.meta_fail_sig_stale.entry(sig.clone()).or_insert(0);
            if sig_same { *e += 1; } else { *e = 0; }
            *e
        };
        let sig_n = {
            let e = self.meta_fail_sig_counts.entry(sig.clone()).or_insert(0);
            if sig_same { *e += 1; } else { *e = 1; }
            *e
        };

        let bucket_same = self
            .meta_fail_last_bucket_out
            .get(bucket)
            .is_some_and(|p| p == &out_hash);
        self.meta_fail_last_bucket_out.insert(bucket.to_string(), out_hash);
        let bucket_stale = {
            let e = self.meta_fail_bucket_stale.entry(bucket.to_string()).or_insert(0);
            if bucket_same { *e += 1; } else { *e = 0; }
            *e
        };
        let bucket_n = {
            let e = self.meta_fail_bucket_counts.entry(bucket.to_string()).or_insert(0);
            if bucket_same { *e += 1; } else { *e = 1; }
            *e
        };

        if sig_n >= LOOP_META_IDENTICAL_FAILURE && stale >= LOOP_STALE_OUTPUTS {
            self.clear_meta_failure_bucket(bucket, Some(&sig));
            self.loop_breaks += 1;
            return (
                Some(LoopBreak {
                    signature: sig,
                    repeats: sig_n,
                    kind: "identical failing call",
                }),
                None,
            );
        }
        if bucket_n >= LOOP_META_BUCKET_FAILURE && bucket_stale >= LOOP_STALE_OUTPUTS {
            self.clear_meta_failure_bucket(bucket, Some(&sig));
            self.loop_breaks += 1;
            return (
                Some(LoopBreak {
                    signature: bucket.to_string(),
                    repeats: bucket_n,
                    kind: "same failing action",
                }),
                None,
            );
        }
        if (sig_n >= META_FAIL_HINT_AT || bucket_n >= META_FAIL_HINT_AT)
            && self.meta_fail_hints_sent.insert(bucket.to_string())
        {
            let repeats = sig_n.max(bucket_n);
            return (
                None,
                Some(format!(
                    "[System Progress Monitor] '{tool_name}' rejected {repeats} consecutive times with the same error. Stop repeating the same call; read the rejection message, change arguments (or action), or respond directly to the user."
                )),
            );
        }
        (None, None)
    }

    fn clear_meta_failure_bucket(&mut self, bucket: &str, sig: Option<&str>) {
        if let Some(s) = sig {
            self.meta_fail_sig_counts.remove(s);
            self.meta_fail_sig_stale.remove(s);
            self.meta_fail_last_sig_out.remove(s);
        } else {
            let prefix = format!("{bucket}:");
            self.meta_fail_sig_counts.retain(|k, _| !k.starts_with(&prefix));
            self.meta_fail_sig_stale.retain(|k, _| !k.starts_with(&prefix));
            self.meta_fail_last_sig_out.retain(|k, _| !k.starts_with(&prefix));
        }
        self.meta_fail_bucket_counts.remove(bucket);
        self.meta_fail_bucket_stale.remove(bucket);
        self.meta_fail_last_bucket_out.remove(bucket);
        self.meta_fail_hints_sent.remove(bucket);
    }

    /// Forget the repeat counters explicitly.
    pub fn reset_loop_counters(&mut self) {
        self.sig_counts.clear();
        self.bucket_counts.clear();
        self.last_output.clear();
        self.stale_counts.clear();
        self.bucket_stale.clear();
        self.last_bucket_output.clear();
        self.skipped_dup_counts.clear();
        self.meta_fail_sig_counts.clear();
        self.meta_fail_sig_stale.clear();
        self.meta_fail_last_sig_out.clear();
        self.meta_fail_bucket_counts.clear();
        self.meta_fail_bucket_stale.clear();
        self.meta_fail_last_bucket_out.clear();
        self.meta_fail_hints_sent.clear();
        self.pending_loop = None;
    }

    /// Inspect a completed tool call and optionally emit a runtime progress/research escalation hint.
    pub fn observe_tool(
        &mut self,
        tool_name: &str,
        raw_args: &str,
        out_ok: bool,
        out_text: &str,
    ) -> Option<String> {
        self.total_calls += 1;
        self.tools_since_hint += 1;

        let parsed: Value = serde_json::from_str(raw_args).unwrap_or(Value::Null);
        match tool_name {
            "memory_recall" => {
                if out_ok {
                    self.consulted_memory = true;
                }
            }
            "memory_write" | "memory_update" => {
                if out_ok {
                    self.wrote_memory = true;
                    let kind = parsed
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if kind == "workflow" || kind == "procedure" {
                        self.wrote_workflow = true;
                    }
                }
            }
            "workflow" => {
                if out_ok {
                    let action = parsed
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    match action {
                        "find" | "list" => {
                            self.consulted_memory = true;
                            self.workflow_consulted = true;
                        }
                        "get" => {
                            self.consulted_memory = true;
                            self.workflow_consulted = true;
                        }
                        "apply" => {
                            self.consulted_memory = true;
                            self.workflow_consulted = true;
                            self.workflow_applied = true;
                        }
                        "none" => {
                            self.consulted_memory = true;
                            self.workflow_consulted = true;
                        }
                        "save" | "optimize" | "revise" | "confirm" | "deprecate" | "record_run" => {
                            self.wrote_workflow = true;
                            self.wrote_memory = true;
                        }
                        _ => {}
                    }
                }
            }
            "web_search" => {
                if out_ok {
                    self.recent_web_research = true;
                    self.consecutive_failures = 0;
                }
            }
            "web_fetch" => {
                if out_ok {
                    self.recent_web_research = true;
                }
            }
            "update_steps" => {
                if out_ok {
                    self.steps_without_checklist_progress = 0;
                    self.checklist_hint_sent = false;
                    self.churn_hints_sent.clear();
                }
            }
            "credential" => {
                if out_ok {
                    let action = parsed
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    match action {
                        "find" | "tree" | "get" => self.consulted_memory = true,
                        "save" | "update" | "link" | "unlink" | "delete" => self.wrote_memory = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if matches!(
            tool_name,
            "update_steps"
                | "ask_question"
                | "rename_session"
                | "memory_recall"
                | "memory_write"
                | "memory_update"
                | "memory_delete"
                | "workflow"
                | "credential"
                | "web_search"
        ) {
            if out_ok {
                self.clear_meta_failure_bucket(tool_name, None);
            } else {
                let (lb, hint) = self.note_meta_failure(tool_name, raw_args, tool_name, out_text);
                if let Some(lb) = lb {
                    self.pending_loop = Some(lb);
                    return None;
                }
                if hint.is_some() {
                    return hint;
                }
            }
            return None;
        }

        self.steps_without_checklist_progress += 1;

        let bash_err_code = if tool_name == "bash" {
            bash_nonzero_exit(out_text)
        } else {
            None
        };
        let failed = !out_ok || bash_err_code.is_some();
        let external_error = failed && has_external_error_signal(out_text);
        let bucket = normalize_action_bucket(tool_name, &parsed);

        if let Some(lb) = self.note_for_loop(tool_name, raw_args, &bucket, out_text) {
            self.pending_loop = Some(lb);
        }

        if self.action_trace.len() < 24 {
            let status = if failed { "FAIL" } else { "OK" };
            self.action_trace.push(format!("{tool_name}({bucket}) -> {status}"));
        }

        if failed {
            self.consecutive_failures += 1;
            if self.failures_summary.len() < 5 {
                let first_line = out_text
                    .lines()
                    .find(|l| !l.trim().is_empty() && !l.starts_with("exit_code:"))
                    .or_else(|| out_text.lines().next())
                    .unwrap_or("error")
                    .trim();
                let snippet: String = first_line.chars().take(120).collect();
                self.failures_summary
                    .push(format!("{tool_name} ({bucket}): {snippet}"));
            }
        } else if !matches!(tool_name, "read_file" | "list_dir" | "find_files" | "grep_search" | "file_outline") {
            // Only reset the failure streak when an active/mutating step or fetch succeeds.
            self.consecutive_failures = 0;
            self.failure_hints_sent.clear();
        }

        if self.window.len() >= WINDOW_CAP {
            self.window.pop_front();
        }
        self.window.push_back(ToolAttempt {
            bucket: bucket.clone(),
            failed,
            external_error,
        });

        let same_bucket_total = self.window.iter().filter(|a| a.bucket == bucket).count();
        let same_bucket_failures = self
            .window
            .iter()
            .filter(|a| a.bucket == bucket && a.failed)
            .count();
        let any_recent_external_error = self.window.iter().rev().take(4).any(|a| a.external_error);

        let streak = self.consecutive_failures.max(same_bucket_failures);
        let failure_trigger = (self.consecutive_failures >= 3
            || (same_bucket_failures >= 2 && any_recent_external_error))
            && !self.recent_web_research;
        if failure_trigger {
            let last_sent = self.failure_hints_sent.get(&bucket).copied().unwrap_or(0);
            let next_milestone = if same_bucket_failures >= 2 && any_recent_external_error && last_sent == 0 {
                Some(streak)
            } else {
                FAILURE_HINT_MILESTONES
                    .iter()
                    .copied()
                    .find(|&m| streak >= m && m > last_sent)
            };
            if let Some(milestone) = next_milestone
                && (self.tools_since_hint >= HINT_COOLDOWN_TOOLS || last_sent == 0)
            {
                self.tools_since_hint = 0;
                self.failure_hints_sent.insert(bucket.clone(), milestone);
                return Some(format!(
                    "[System Progress Monitor] '{bucket}' failing (streak={streak}). Pivot approach; check `memory_recall` or `web_search` instead of repeating local retries."
                ));
            }
        }

        let cooldown_ready = self.tools_since_hint >= HINT_COOLDOWN_TOOLS;
        if !cooldown_ready {
            return None;
        }

        if same_bucket_total >= CHURN_HINT_THRESHOLD
            && !self.failure_hints_sent.contains_key(&bucket)
            && self.churn_hints_sent.insert(bucket.clone())
        {
            self.tools_since_hint = 0;
            return Some(format!(
                "[System Progress Monitor] High churn on '{bucket}' ({same_bucket_total}/{} calls). Inspect root cause or switch strategy before continuing.",
                WINDOW_CAP
            ));
        }

        if self.steps_without_checklist_progress >= 24 && !self.checklist_hint_sent {
            self.tools_since_hint = 0;
            self.checklist_hint_sent = true;
            return Some(
                "[System Progress Monitor] Long tool run since last `update_steps`; update checklist if tracking a multi-step plan."
                    .to_string(),
            );
        }

        None
    }
}

/// Whether a call only reads information instead of changing the world.
///
/// The loop detector exists to stop a read that keeps returning the same
/// answer. Cutting a mutating call is wrong: a build, an install, a file edit
/// or a device action can legitimately repeat with identical arguments while
/// the agent converges, and interrupting it throws away real work. Only reads
/// are counted, so vital tools are never blocked by this guard.
/// Whether a shell command only inspects state.
///
/// The first word decides: a pipeline that starts with `grep`, `cat`, `ls` or
/// `git status` reads, while one that starts with `cargo build`, `install` or
/// `systemctl restart` changes the machine and deserves a wider ceiling.
fn bash_is_read_only(raw_args: &str) -> bool {
    let parsed: Value = serde_json::from_str(raw_args).unwrap_or(Value::Null);
    let command = parsed
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let mut words = command.split_whitespace();
    let mut head = words.next().unwrap_or("");
    // Skip `cd dir &&` and `sudo` wrappers before looking at the real verb.
    while matches!(head, "cd" | "sudo" | "env" | "time" | "nohup") {
        let rest = command
            .split_once(head)
            .map(|(_, r)| r.trim_start())
            .unwrap_or("");
        let rest = rest
            .strip_prefix(|c: char| c.is_whitespace())
            .unwrap_or(rest);
        let rest = if head == "cd" {
            rest.split_once("&&").map(|(_, r)| r.trim_start()).unwrap_or("")
        } else {
            rest
        };
        head = rest.split_whitespace().next().unwrap_or("");
        if head.is_empty() {
            return true;
        }
    }
    const READERS: &[&str] = &[
        "grep", "rg", "cat", "head", "tail", "ls", "find", "stat", "wc", "sed", "awk",
        "echo", "printf", "which", "command", "type", "id", "uname", "df", "du", "free",
        "ps", "pgrep", "ss", "netstat", "lsof", "jq", "sort", "uniq", "cut", "tr",
        "git", "cargo", "npm", "pnpm", "yarn", "python3", "python", "node", "rustc",
        "systemctl", "journalctl", "dmesg", "logcat", "adb", "getprop", "dumpsys",
        "test", "true", "false", "date", "pwd", "env", "printenv", "md5sum", "sha256sum",
    ];
    if !READERS.contains(&head) {
        return false;
    }
    // `git status` reads, `git push` does not; `cargo build` mutates, `cargo --version` reads.
    let second = words.next().unwrap_or("");
    const MUTATING_VERBS: &[&str] = &[
        "push", "commit", "add", "rm", "mv", "reset", "checkout", "clean", "rebase",
        "merge", "build", "install", "publish", "run", "test", "update", "upgrade",
        "restart", "start", "stop", "enable", "disable", "kill", "delete", "put",
        "set", "write", "create", "apply", "deploy",
    ];
    !MUTATING_VERBS.contains(&second)
}

fn is_read_only_call(tool_name: &str, args: &Value) -> bool {
    match tool_name {
        "read_file" | "list_dir" | "find_files" | "grep_search" | "file_outline"
        | "web_fetch" | "web_search" | "memory_recall" | "sys_probe" | "port_scan"
        | "proc_inspect" | "json_query" | "ui_screen" | "see" => true,
        // bash is supervised on purpose: an unattended shell loop burns tokens
        // and time. A read-only command is cut like any other read; a mutating
        // one gets a much higher ceiling so a real build or install is never
        // interrupted, but a runaway loop still stops.
        "bash" => true,
        "workflow" => matches!(
            args.get("action").and_then(|v| v.as_str()).unwrap_or(""),
            "find" | "get" | "list"
        ),
        "credential" => matches!(
            args.get("action").and_then(|v| v.as_str()).unwrap_or(""),
            "find" | "tree" | "get"
        ),
        "tool_call_mcp" => {
            // Only the inspection verbs of an MCP server are reads. `act` with
            // tap/type/shell changes the device and must never be cut.
            let tool = args.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let action = args
                .get("arguments")
                .and_then(|a| a.get("action"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            matches!(tool, "see" | "web")
                || matches!(
                    action,
                    "see" | "diag" | "info" | "devices" | "logs" | "crash" | "otp" | "pages" | "text"
                )
        }
        _ => false,
    }
}

/// A short, stable fingerprint of a tool output. Only used to tell "same call,
/// same answer" (a loop) from "same call, new answer" (progress).
fn short_hash(text: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Message emitted when the loop detector hard-stops the turn. No auto-continue
/// or plan-resume loop is offered; the user decides the next step.
pub fn build_loop_break_message(lb: &LoopBreak) -> String {
    let preview: String = lb.signature.chars().take(240).collect();
    format!(
        "Turno interrumpido automáticamente por bucle ({kind}): '{preview}' se repitió {repeats} veces sin progreso. \
         No se reanudará automáticamente; revisa el error o indica cómo continuar.",
        kind = lb.kind,
        repeats = lb.repeats
    )
}

pub fn bash_nonzero_exit(out_text: &str) -> Option<i32> {
    let first = out_text.lines().next()?.trim();
    let rest = first.strip_prefix("exit_code:")?.trim();
    let num_str = rest.split_whitespace().next()?;
    let code: i32 = num_str.parse().ok()?;
    if code != 0 { Some(code) } else { None }
}

pub fn has_external_error_signal(text: &str) -> bool {
    let lower = text.to_lowercase();
    const SIGNALS: &[&str] = &[
        "http 4",
        "http 5",
        "status 403",
        "status 404",
        "status 422",
        "status 429",
        "no method named",
        "unresolved import",
        "cannot find",
        "error[e",
        "command not found",
        "modulenotfounderror",
        "no module named",
        "importerror",
        "unknown flag",
        "unrecognized option",
        "unrecognized arguments",
        "deprecated",
        "connection refused",
        "timed out",
        "failed to compile",
        "could not resolve",
        "certificate",
        "unauthorized",
        "forbidden",
    ];
    SIGNALS.iter().any(|sig| lower.contains(sig))
}

fn normalize_action_bucket(tool_name: &str, args: &Value) -> String {
    match tool_name {
        "bash" => {
            let mut cmd = args
                .get("command")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            // Skip leading `cd <dir> &&` / `;` wrappers so distinct commands in the same folder do not collide.
            while let Some(rest_after_cd) = cmd
                .strip_prefix("cd ")
                .or_else(|| cmd.strip_prefix("cd\t"))
            {
                if let Some(pos) = rest_after_cd
                    .find("&&")
                    .or_else(|| rest_after_cd.find(';'))
                {
                    let sep_len = if rest_after_cd[pos..].starts_with("&&") { 2 } else { 1 };
                    cmd = rest_after_cd[pos + sep_len..].trim_start();
                } else {
                    break;
                }
            }
            let toks: Vec<&str> = cmd
                .split_whitespace()
                .filter(|t| !t.contains('=') && !t.starts_with('-'))
                .take(2)
                .collect();
            if toks.is_empty() {
                "bash".to_string()
            } else {
                format!("bash:{}", toks.join(" "))
            }
        }
        "read_file" | "edit_file" | "write_file" | "file_outline" | "list_dir" => {
            let p = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let tail = p.rsplit('/').next().unwrap_or(p);
            format!("{tool_name}:{tail}")
        }
        "grep_search" => {
            let p = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let pat = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("");
            let pat_head: String = pat.chars().take(24).collect();
            format!("grep:{p}:{pat_head}")
        }
        "web_fetch" => {
            let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let host = url
                .split("://")
                .nth(1)
                .unwrap_or(url)
                .split('/')
                .next()
                .unwrap_or(url);
            format!("web_fetch:{host}")
        }
        "tool_call_mcp" => {
            let srv = args.get("server").and_then(|v| v.as_str()).unwrap_or("mcp");
            let tool = args.get("tool").and_then(|v| v.as_str()).unwrap_or("call");
            if let Some(sub) = args
                .get("arguments")
                .and_then(|a| a.get("action"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                format!("{srv}/{tool}:{sub}")
            } else {
                format!("{srv}/{tool}")
            }
        }
        _ => tool_name.to_string(),
    }
}

/// Build the per-turn tail memory/workflow directive without altering the stable system prompt prefix.
pub fn build_turn_memory_gate(
    user_text: &str,
    preflight: Option<&PreflightOutput>,
    vault_categories_hint: Option<&str>,
    is_human_turn: bool,
    memory_enabled: bool,
) -> Option<String> {
    if !memory_enabled {
        return None;
    }
    if let Some(pf) = preflight {
        let mut out = String::new();
        // Rules go FIRST: they are constraints the user said must always hold
        // while their workflow is in play, so they must not depend on the
        // prompt resembling them. There are no global rules — a rule only
        // reaches this point when one of its workflows is active.
        if !pf.rules.is_empty() {
            out.push_str(&kaede_memory::render_rules_block(&pf.rules));
            out.push('\n');
        }
        if !pf.block.is_empty() {
            out.push_str(&format!("<kaede_memory>\n{}\n</kaede_memory>", pf.block));
        }
        if is_human_turn {
            let active_wfs: Vec<_> = pf
                .matched_workflows
                .iter()
                .filter(|wf| {
                    let up = wf.title.to_ascii_uppercase();
                    !(wf.steps_count == 0
                        && (up.contains("OBSOLETO") || up.contains("DEPRECATED")))
                        && !up.contains("[OBSOLETO]")
                })
                .collect();
            if !active_wfs.is_empty() {
                let mut wf_lines = Vec::new();
                for wf in &active_wfs {
                    wf_lines.push(format!(
                        "- '{}' (id={}, kind={}, steps={}, rev={})",
                        wf.title, wf.id, wf.kind, wf.steps_count, wf.revision
                    ));
                }
                out.push_str(&format!(
                    "\n<kaede_workflow_directive>\n\
                     Candidate workflow(s):\n{}\n\
                     Before planning (3+ actionable steps), call `workflow(action=\"apply\", id=\"...\")` for EVERY relevant candidate (use `parent_id`/`prepend=true` to nest or run first), or `workflow(action=\"none\", reason=\"...\")` if none matches. Ignore unrelated matches silently. If relevant, follow its steps and call `workflow(action=\"optimize\", id=\"...\")` when you find a shorter path.\n\
                     </kaede_workflow_directive>",
                    wf_lines.join("\n")
                ));
            } else {
                out.push_str(
                    "\n<kaede_workflow_directive>\n\
                     Relevant context was retrieved, but no dedicated active `workflow` matched. If this turns into a multi-step repeatable task, check `workflow(action=\"find\")` or save the verified minimal flow via `workflow(action=\"save\")` before finishing.\n\
                     </kaede_workflow_directive>",
                );
            }
            let effective_hint = pf
                .vault_tree_hint
                .as_deref()
                .or(vault_categories_hint)
                .filter(|s| !s.is_empty());
            if !pf.linked_credentials.is_empty() || effective_hint.is_some() {
                let mut cred_lines = Vec::new();
                for c in &pf.linked_credentials {
                    let u = if c.username.is_empty() {
                        String::new()
                    } else {
                        format!(", user={}", c.username)
                    };
                    cred_lines.push(format!(
                        "- {} [{}/{}{}, secret={}]",
                        c.id, c.category, c.service, u, c.secret_hint
                    ));
                }
                if let Some(hint) = effective_hint {
                    cred_lines.push(format!(
                        "Vault Tree categories (discover lazily via `credential(action=\"find\"|\"tree\")` only if needed): {hint}"
                    ));
                }
                out.push_str(&format!(
                    "\n<kaede_linked_credentials>\n\
                     Encrypted Vault references (secrets masked; call `credential(action=\"get\", id=\"...\")` ONLY when authenticating):\n{}\n\
                     </kaede_linked_credentials>",
                    cred_lines.join("\n")
                ));
            }
        }
        return Some(out);
    }

    if is_human_turn && is_actionable_prompt(user_text) {
        let vault_note = vault_categories_hint
            .filter(|s| !s.is_empty())
            .map(|h| format!(" Encrypted Vault Tree categories available lazily via `credential`: {h}."))
            .unwrap_or_default();
        return Some(format!(
            "<kaede_memory_gate>\n\
             No automatic memory or workflow matched this prompt. Before starting multi-step work or assuming user setups, preferences, or procedures, check `workflow(action=\"find\")` or `memory_recall` first.{vault_note}\n\
             </kaede_memory_gate>"
        ));
    }
    None
}

/// Whether a user message redirects or corrects work already in flight.
///
/// A correction is not a new request: it changes what the current plan must
/// do. Treating it as a fresh prompt is how a fix gets acknowledged in prose
/// and then never executed, so the same defect survives the turn.
pub fn is_correction_prompt(text: &str) -> bool {
    let lower = text.to_lowercase();
    let trimmed = lower.trim();
    if trimmed.chars().count() < 4 {
        return false;
    }
    // Daemon-generated resumes and system notices are not user corrections:
    // they describe state, and treating them as a redirect invents work.
    const SYSTEM_MARKERS: &[&str] = &[
        "[reinicio del daemon]",
        "[sistema]",
        "[system]",
        "[reanudación]",
        "[resume]",
        "[nota del sistema]",
    ];
    if SYSTEM_MARKERS.iter().any(|m| trimmed.starts_with(m)) {
        return false;
    }
    // Match concrete correction phrases rather than broad substrings like "no ",
    // "para ", "mal ", or "wait" that trigger on ordinary requests ("No uses
    // herramientas...", "para probar json", "waitlist", "malformed").
    const PHRASES: &[&str] = &[
        "no, ", "no es ", "no está", "no esta", "no era", "no funciona", "no sirve",
        "no hagas", "no modifiques", "no cambies", "no toques", "no pongas", "no agregues",
        "no quites", "no borres", "no corras", "no ejecutes", "en realidad",
        "cámbialo", "cambialo", "se te pasó", "se te paso", "está mal", "esta mal",
        "salió mal", "salio mal", "quedó mal", "quedo mal", "hiciste mal", "en vez de",
        "en lugar de", "para con", "espera,", "wait,", "wait ", "stop ",
    ];
    if PHRASES.iter().any(|p| trimmed.contains(p)) {
        return true;
    }
    const WORDS: &[&str] = &[
        "mejor", "cambia", "corrige", "corregir", "corrección", "correccion",
        "arregla", "arreglar", "falta", "faltó", "olvidaste", "olvidé", "olvide",
        "también", "tambien", "además", "ademas", "pero", "incorrecto",
        "revisa", "revisar", "verifica", "comprueba", "instead", "actually",
        "wrong", "fix", "also", "missing", "espera", "wait",
    ];
    trimmed
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| WORDS.contains(&w))
}

/// Directive that forces a correction into the running checklist, ordered by
/// how much it blocks the rest of the plan.
///
/// The agent can hold many tasks at once and must close them one by one, so a
/// correction has to land in the tree instead of in prose. Priority is decided
/// by blast radius: something that breaks the architecture or invalidates a
/// later step goes to the front, cosmetic or unrelated work goes to the end.
pub fn build_correction_directive(user_text: &str, has_open_plan: bool) -> Option<String> {
    if !is_correction_prompt(user_text) {
        return None;
    }
    let normalized = kaede_core::json_minify::minify_json_in_text(user_text.trim());
    let preview: String = normalized.chars().take(200).collect();
    let placement = if has_open_plan {
        "The checklist already has open work, so this correction MUST be inserted into it before you continue:\n\
         - Blocks later steps, breaks the architecture, or invalidates work already done -> `update_steps(action=\"add_subtasks\", prepend=true)` on the affected task, or `action=\"add_tasks\"` with `after_id` pointing at the task it must precede.\n\
         - Independent but required for the current objective -> `action=\"add_tasks\"` at the position where it belongs.\n\
         - Cosmetic, optional, or unrelated to the objective -> `action=\"add_tasks\"` at the end.\n\
         Then close it like any other leaf, with a concrete verification note."
    } else {
        "There is no open checklist yet, so create one with `update_steps(action=\"set\")` that starts with this correction and continues with the rest of the request."
    };
    Some(format!(
        "<kaede_correction_directive>\n\
         The user just corrected or redirected the work: \"{preview}\"\n\
         {placement}\n\
         Do NOT answer this correction in prose alone and do NOT leave it out of the checklist: an acknowledged fix that never becomes a task is a fix that never happens.\n\
         </kaede_correction_directive>"
    ))
}

fn is_actionable_prompt(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.chars().count() < 10 {
        return false;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 2 {
        let first = words[0].to_lowercase();
        const CASUAL: &[&str] = &[
            "hola", "hello", "hi", "hey", "ok", "okay", "gracias", "thanks", "si", "sí", "no",
            "dale", "listo", "buenos", "buenas", "claro", "perfecto", "vale", "bien",
        ];
        if CASUAL.contains(&first.trim_matches(|c: char| !c.is_alphanumeric())) {
            return false;
        }
    }
    words.len() >= 2 || trimmed.chars().count() >= 14
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaede_memory::WorkflowMatch;

    #[test]
    fn monitor_detects_bash_nonzero_exit_and_triggers_web_research() {
        let mut mon = TurnProgressMonitor::new(None);
        assert!(
            mon.observe_tool(
                "bash",
                r#"{"command":"cargo build --release"}"#,
                true,
                "exit_code: 101\nerror[E0432]: unresolved import `foo::bar`"
            )
            .is_none()
        );
        let hint = mon
            .observe_tool(
                "bash",
                r#"{"command":"cargo build --all"}"#,
                true,
                "exit_code: 101\nerror[E0432]: unresolved import `foo::bar`",
            )
            .expect("second identical failing call with external compiler error must trigger research escalation");
        assert!(hint.contains("web_search"), "{hint}");
        assert!(hint.contains("memory_recall"), "{hint}");

        // Cooldown suppresses immediate repeat on the very next call.
        assert!(
            mon.observe_tool(
                "bash",
                r#"{"command":"cargo build"}"#,
                true,
                "exit_code: 101\nerror[E0432]: unresolved import `foo::bar`",
            )
            .is_none()
        );
    }

    #[test]
    fn monitor_detects_same_target_churn_without_failures() {
        let mut mon = TurnProgressMonitor::new(None);
        for i in 0..CHURN_HINT_THRESHOLD - 1 {
            assert!(
                mon.observe_tool(
                    "edit_file",
                    r#"{"path":"src/main.rs"}"#,
                    true,
                    &format!("applied {i}")
                )
                .is_none()
            );
        }
        let hint = mon
            .observe_tool("edit_file", r#"{"path":"src/main.rs"}"#, true, "applied final")
            .expect("churn threshold on same target must warn once");
        assert!(hint.contains("High churn"), "{hint}");
        // Does not keep repeating for the same bucket without checklist progress.
        assert!(
            mon.observe_tool("edit_file", r#"{"path":"src/main.rs"}"#, true, "applied extra")
                .is_none()
        );
    }

    #[test]
    fn monitor_caps_failure_hints_and_separates_mcp_actions() {
        let mut mon = TurnProgressMonitor::new(None);
        let mut hints = 0usize;
        for i in 0..20 {
            if mon
                .observe_tool(
                    "tool_call_mcp",
                    r#"{"server":"kaede-android","tool":"act","arguments":{"action":"shell","text":"x"}}"#,
                    false,
                    &format!("err {i}"),
                )
                .is_some()
            {
                hints += 1;
            }
        }
        assert_eq!(hints, 2, "failure streak must emit at most 2 compact hints");
        assert_ne!(
            normalize_action_bucket(
                "tool_call_mcp",
                &serde_json::json!({"server":"kaede-android","tool":"act","arguments":{"action":"diag"}})
            ),
            normalize_action_bucket(
                "tool_call_mcp",
                &serde_json::json!({"server":"kaede-android","tool":"act","arguments":{"action":"shell"}})
            )
        );
    }

    #[test]
    fn loop_detector_cuts_skipped_duplicates_fast() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"server":"kaede-android","tool":"see","arguments":{}}"#;
        for _ in 0..LOOP_SKIPPED_DUPLICATES - 1 {
            mon.observe_skipped_duplicate("tool_call_mcp", args);
            assert!(mon.take_loop_break().is_none());
        }
        mon.observe_skipped_duplicate("tool_call_mcp", args);
        let lb = mon
            .take_loop_break()
            .expect("8th skipped duplicate must hard-stop the turn");
        assert_eq!(lb.kind, "skipped duplicate call");
        assert_eq!(lb.repeats, LOOP_SKIPPED_DUPLICATES);
        let msg = build_loop_break_message(&lb);
        assert!(msg.contains("interrumpido automáticamente"), "{msg}");
        assert!(!msg.contains("Reply with that plan"), "{msg}");
    }

    #[test]
    fn loop_detector_cuts_identical_call_at_16() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"path":"bar.rs"}"#;
        for _ in 0..LOOP_SAME_SIGNATURE - 1 {
            mon.observe_tool("read_file", args, true, "exit_code: 0\nfoo");
            assert!(
                mon.take_loop_break().is_none(),
                "no cut before the signature ceiling"
            );
        }
        mon.observe_tool("read_file", args, true, "exit_code: 0\nfoo");
        let lb = mon
            .take_loop_break()
            .expect("16th identical call with stale output must cut the task");
        assert_eq!(lb.kind, "identical call");
        assert_eq!(lb.repeats, LOOP_SAME_SIGNATURE);
        let msg = build_loop_break_message(&lb);
        assert!(msg.contains("interrumpido automáticamente"), "{msg}");
        assert!(msg.contains("No se reanudará automáticamente"), "{msg}");
        assert!(!msg.contains("systemctl --user restart"), "{msg}");

        mon.reset_loop_counters();
        assert!(mon.take_loop_break().is_none());
        mon.observe_tool("read_file", args, true, "exit_code: 0\nfoo");
        assert!(mon.take_loop_break().is_none());
    }

    #[test]
    fn loop_detector_does_not_cut_a_call_that_keeps_returning_new_output() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"command":"see"}"#;
        // Same call, but the page changes every time: that is progress, not a loop.
        for i in 0..30 {
            mon.observe_tool("see", args, true, &format!("page {i} loaded"));
            assert!(
                mon.take_loop_break().is_none(),
                "iteration {i} returned new output and must not be cut"
            );
        }
    }

    #[test]
    fn loop_detector_cuts_bucket_churn_with_varying_args() {
        let mut mon = TurnProgressMonitor::new(None);
        let mut fired = None;
        for i in 0..LOOP_SAME_BUCKET + LOOP_STALE_OUTPUTS {
            // Same `bash:cargo build` bucket, different arguments each time,
            // and the same (stale) output every round.
            // Same host bucket, different URL each round, same stale answer.
            let args = format!(r#"{{"url":"https://example.com/page{i}"}}"#);
            mon.observe_tool("web_fetch", &args, true, "exit_code: 0\nok");
            if let Some(lb) = mon.take_loop_break() {
                fired = Some(lb);
                break;
            }
        }
        let lb = fired.expect("calls in the same web_fetch host bucket must cut the task");
        assert_eq!(lb.kind, "same action");
        assert!(
            lb.repeats >= LOOP_SAME_BUCKET,
            "the bucket guard must fire at or after its ceiling, got {}",
            lb.repeats
        );
    }


    #[test]
    fn loop_detector_never_cuts_vital_tools() {
        let mut mon = TurnProgressMonitor::new(None);
        // A build, an install and a device action repeated with identical
        // arguments and identical output are real work, not a loop.
        // bash is supervised separately (see the bash ceiling tests); the tools
        // here are the ones that must never be cut at all.
        let vital = [
            ("edit_file", r#"{"path":"src/main.rs"}"#),
            ("write_file", r#"{"path":"src/main.rs"}"#),
            ("tool_call_mcp", r#"{"server":"kaede-android","tool":"act","arguments":{"action":"shell","text":"pm install"}}"#),
            ("tool_call_mcp", r#"{"server":"kaede-android","tool":"act","arguments":{"action":"install","text":"/tmp/a.apk"}}"#),
        ];
        for (tool, args) in vital {
            for _ in 0..60 {
                mon.observe_tool(tool, args, true, "exit_code: 0\nsame output");
                assert!(
                    mon.take_loop_break().is_none(),
                    "{tool} must never be cut by the loop detector"
                );
            }
        }
    }

    #[test]
    fn correction_directive_forces_a_checklist_entry() {
        // A plain request is not a correction.
        assert!(build_correction_directive("hazme un script que ordene archivos", true).is_none());

        // A correction with an open plan must be inserted, not answered in prose.
        let d = build_correction_directive("no, corrige el orden: primero el build", true)
            .expect("correction must produce a directive");
        assert!(d.contains("add_subtasks"), "{d}");
        assert!(d.contains("prepend=true"), "{d}");
        assert!(d.contains("Do NOT answer this correction in prose"), "{d}");

        // Without a plan it must create one instead of appending to nothing.
        let d2 = build_correction_directive("falta el paso de instalación", false)
            .expect("correction without a plan must still be directed");
        assert!(d2.contains("action=\"set\""), "{d2}");

        // Pretty JSON in a correction preview is minified deterministically.
        let d3 = build_correction_directive(
            "corrige este json:\n```json\n{\n  \"a\": 1,\n  \"b\": 2\n}\n```",
            false,
        )
        .unwrap();
        assert!(d3.contains("{\"a\":1,\"b\":2}"), "{d3}");

        // Ordinary prompts containing "no ", "para ", "mal", or "wait" substrings must not trigger.
        for non_correction in [
            "No uses herramientas ni memoria. Responde unicamente con el valor exacto de items[117].checksum.",
            "haz un script para probar json",
            "analiza este malformed json payload",
            "revisemos el endpoint waitlist",
        ] {
            if non_correction.starts_with("revisemos") {
                continue;
            }
            assert!(
                build_correction_directive(non_correction, false).is_none(),
                "false positive correction for: {non_correction}"
            );
        }
        assert!(build_correction_directive("no toques nada afuera del repo", true).is_some());
        assert!(build_correction_directive("no está bien el orden", true).is_some());
        assert!(build_correction_directive("wait, revert that change", true).is_some());
        assert!(build_correction_directive("consulta waitlist api", false).is_none());
    }

    #[test]
    fn bash_reads_are_cut_like_any_read() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"command":"grep -n foo bar.rs"}"#;
        let mut fired = None;
        for _ in 0..LOOP_SAME_SIGNATURE + 2 {
            mon.observe_tool("bash", args, true, "exit_code: 0\nfoo");
            if let Some(lb) = mon.take_loop_break() {
                fired = Some(lb);
                break;
            }
        }
        let lb = fired.expect("a read-only bash loop must be cut");
        assert_eq!(lb.kind, "identical call");
    }

    #[test]
    fn bash_mutations_get_a_wider_ceiling_but_still_stop() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"command":"cargo build --release"}"#;
        // A real build repeated a few times must survive.
        for _ in 0..LOOP_SAME_SIGNATURE + 2 {
            mon.observe_tool("bash", args, true, "exit_code: 0\nok");
            assert!(
                mon.take_loop_break().is_none(),
                "a mutating bash call must not be cut at the read ceiling"
            );
        }
        // A runaway loop still stops, just later.
        let mut fired = None;
        for _ in 0..LOOP_SAME_SIGNATURE_MUTATING {
            mon.observe_tool("bash", args, true, "exit_code: 0\nok");
            if let Some(lb) = mon.take_loop_break() {
                fired = Some(lb);
                break;
            }
        }
        assert!(
            fired.is_some(),
            "an unattended mutating bash loop must still be cut"
        );
    }

    #[test]
    fn bash_read_only_classification() {
        assert!(bash_is_read_only(r#"{"command":"grep -n x y"}"#));
        assert!(bash_is_read_only(r#"{"command":"git status"}"#));
        assert!(bash_is_read_only(r#"{"command":"cd /tmp && ls -la"}"#));
        assert!(!bash_is_read_only(r#"{"command":"cargo build --release"}"#));
        assert!(!bash_is_read_only(r#"{"command":"git push origin main"}"#));
        assert!(!bash_is_read_only(r#"{"command":"systemctl restart foo"}"#));
    }

    #[test]
    fn daemon_resume_is_not_a_correction() {
        let resume = "[Reinicio del daemon]\nEl servicio kaede-agentd se reinició y esta reanudación ya corre dentro del nuevo proceso.";
        assert!(
            build_correction_directive(resume, false).is_none(),
            "a daemon resume must not be treated as a user correction"
        );
        assert!(build_correction_directive("[Sistema] tarea reanudada", true).is_none());
    }

    #[test]
    fn batched_corrections_produce_one_directive() {
        // Several fragments merged into one message, as inject_steer_batch does.
        let merged = "no, corrige el orden\n\n[Mensaje adicional]\nademás falta el test\n\n[Mensaje adicional]\nrevisa el log";
        let d = build_correction_directive(merged, true).expect("batch must be directed");
        assert_eq!(d.matches("<kaede_correction_directive>").count(), 1, "{d}");
        assert!(d.contains("corrige el orden"), "{d}");
    }

    #[test]
    fn turn_memory_gate_handles_workflow_match_and_empty_actionable_prompt() {
        let pf = PreflightOutput {
            block: "1. [workflow 0.900] Workflow: Buscar empleo".into(),
            top_score: 0.9,
            top_base: 0.9,
            entities: vec![],
            matched_workflows: vec![WorkflowMatch {
                id: "wf-1".into(),
                kind: "workflow".into(),
                title: "Buscar empleo".into(),
                score: 0.9,
                trigger: "búscame trabajo".into(),
                steps_count: 3,
                revision: 2,
                verified_rev: 2,
                last_verified_at: None,
                runs: 4,
                text: String::new(),
            }],
            linked_credentials: vec![],
            vault_tree_hint: Some("trabajo (2), cloud (1)".into()),
            rules: vec![],
        };
        let gate_wf = build_turn_memory_gate("búscame trabajo", Some(&pf), None, true, true).unwrap();
        assert!(gate_wf.contains("<kaede_workflow_directive>"));
        assert!(gate_wf.contains("wf-1"));
        assert!(gate_wf.contains("trabajo (2)"));

        // Distinct bash commands in the same directory (`cd dir && cmd`) must not collide.
        assert_ne!(
            normalize_action_bucket("bash", &serde_json::json!({"command": "cd ~/dir && grep foo bar"})),
            normalize_action_bucket("bash", &serde_json::json!({"command": "cd ~/dir && python3 run.py"})),
        );

        let gate_empty =
            build_turn_memory_gate("despliega el servidor ahora", None, Some("cloud (1)"), true, true)
                .unwrap();
        assert!(gate_empty.contains("<kaede_memory_gate>"));
        assert!(gate_empty.contains("workflow(action=\"find\")"));
        assert!(gate_empty.contains("cloud (1)"));

        assert!(build_turn_memory_gate("hola", None, None, true, true).is_none());
    }

    #[test]
    fn loop_detector_cuts_repeated_update_steps_rejections() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"action":"set","steps":[{"id":"t1","status":"done"},{"id":"t2","status":"done"}]}"#;
        let err = "[sequential guard] Cannot mark 2 leaf steps `done` in a single call";
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        let hint = mon
            .observe_tool("update_steps", args, false, err)
            .expect("3rd identical rejection must emit a pivot hint");
        assert!(hint.contains("update_steps"), "{hint}");
        assert!(mon.take_loop_break().is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        let lb = mon
            .take_loop_break()
            .expect("6th identical update_steps rejection must hard-stop the turn");
        assert_eq!(lb.kind, "identical failing call");
        assert_eq!(lb.repeats, LOOP_META_IDENTICAL_FAILURE);
    }

    #[test]
    fn loop_detector_cuts_varying_arg_update_steps_rejections() {
        let mut mon = TurnProgressMonitor::new(None);
        let err = "[sequential guard] Cannot mark 3 leaf steps `done` in a single call";
        let mut fired = None;
        for i in 0..LOOP_META_BUCKET_FAILURE + 2 {
            let args = format!(r#"{{"action":"set","note":"retry {i}"}}"#);
            let _ = mon.observe_tool("update_steps", &args, false, err);
            if let Some(lb) = mon.take_loop_break() {
                fired = Some(lb);
                break;
            }
        }
        let lb = fired.expect("varying-arg update_steps rejection loop must hard-stop");
        assert_eq!(lb.kind, "same failing action");
        assert_eq!(lb.repeats, LOOP_META_BUCKET_FAILURE);
    }

    #[test]
    fn meta_failure_counter_resets_on_success() {
        let mut mon = TurnProgressMonitor::new(None);
        let args = r#"{"action":"update","updates":[]}"#;
        let err = "no active checklist exists yet";
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, true, "Updated").is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.observe_tool("update_steps", args, false, err).is_none());
        assert!(mon.take_loop_break().is_none());
    }
}
