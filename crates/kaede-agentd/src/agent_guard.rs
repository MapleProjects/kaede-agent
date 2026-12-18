//! Runtime agentic guards: start-of-turn memory/workflow gating and anti-stagnation escalation.

use kaede_memory::PreflightOutput;
use serde_json::Value;
use std::collections::VecDeque;

const WINDOW_CAP: usize = 10;
const HINT_COOLDOWN_TOOLS: usize = 4;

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
    pub failures_summary: Vec<String>,
    pub action_trace: Vec<String>,
}

impl TurnProgressMonitor {
    pub fn new(preflight: Option<&PreflightOutput>) -> Self {
        Self {
            consulted_memory: preflight.is_some(),
            tools_since_hint: HINT_COOLDOWN_TOOLS,
            ..Default::default()
        }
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
                        "find" | "list" => self.consulted_memory = true,
                        "save" | "optimize" | "record_run" => {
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

        let cooldown_ready = self.tools_since_hint >= HINT_COOLDOWN_TOOLS;
        if !cooldown_ready {
            return None;
        }

        if (self.consecutive_failures >= 3 || (same_bucket_failures >= 2 && any_recent_external_error))
            && !self.recent_web_research
        {
            self.tools_since_hint = 0;
            return Some(format!(
                "[System Progress Monitor] Repeated failures detected on '{bucket}' (streak={}). \
                 Do not repeat similar local variations. Use `web_search` and `web_fetch` to look up official documentation, \
                 current API/CLI behavior, or the exact error message, and check `memory_recall` for past fixes before retrying.",
                self.consecutive_failures.max(same_bucket_failures)
            ));
        }

        if same_bucket_total >= 4 || self.consecutive_failures >= 3 {
            self.tools_since_hint = 0;
            self.recent_web_research = false;
            return Some(format!(
                "[System Progress Monitor] Minimal forward progress around '{bucket}' (repeated={same_bucket_total}, failures={}). \
                 Pause and pivot: inspect root cause with `get_code_snippet`/`read_file`, consult `workflow(action=\"find\")` or `memory_recall`, \
                 or search docs online with `web_search` instead of repeating similar steps.",
                self.consecutive_failures
            ));
        }

        if self.steps_without_checklist_progress >= 18 {
            self.tools_since_hint = 0;
            return Some(
                "[System Progress Monitor] Extensive tool work since last checklist update; call `update_steps` if tracking a multi-step plan."
                    .to_string(),
            );
        }

        None
    }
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
            format!("{srv}/{tool}")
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
        let mut out = format!("<kaede_memory>\n{}\n</kaede_memory>", pf.block);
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
                     Candidate workflow match(es) retrieved:\n{}\n\
                     Verify FIRST whether a listed workflow actually matches this request. If unrelated, ignore it silently without mentioning or repeating that it is a false positive. \
                     Only if genuinely relevant, follow its steps in `update_steps` while avoiding listed pitfalls, and optimize/minimize steps with `workflow(action=\"optimize\", id=\"...\")` if you find shorter/better paths before finishing.\n\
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
        assert!(hint.contains("web_fetch"), "{hint}");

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
        for i in 0..3 {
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
            .observe_tool("edit_file", r#"{"path":"src/main.rs"}"#, true, "applied 3")
            .expect("4th similar edit on same target must warn");
        assert!(hint.contains("Minimal forward progress"), "{hint}");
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
                steps_count: 3,
                revision: 2,
                runs: 4,
                text: "...".into(),
            }],
            linked_credentials: vec![],
            vault_tree_hint: Some("trabajo (2), cloud (1)".into()),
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
}
