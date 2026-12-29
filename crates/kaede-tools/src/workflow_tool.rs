//! Native `workflow` tool backed directly by `KaedeMemory` (`kind = "workflow"`).

use crate::registry::ToolOutput;
use anyhow::{Context, bail};
use kaede_memory::{
    KaedeMemory, WorkflowOptimizeRequest, WorkflowSaveRequest, contains_possible_secret,
};
use serde_json::{Value, json};

pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "workflow",
        "Find, save, evolve/optimize, or list reusable task workflows stored inside Kaede Memory. \
         Always check `find` before starting non-trivial recurring tasks, follow matched steps, \
         and call `optimize` when you discover a shorter path, changed requirement, or error to avoid. \
         Several workflows can be in play at the same time: call `apply` once per matching workflow \
         (each one nests its own steps), and use `parent_id`/`prepend` to hang a procedure on a \
         specific step of the plan or schedule it before the rest of that step.",
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["find", "get", "apply", "none", "save", "optimize", "confirm", "deprecate", "record_run", "list"],
                    "description": "Operation: find matching workflows (headers only), get one workflow's full body by id, apply a workflow (materialize its steps into the checklist), none (declare no workflow applies), save a new workflow, optimize/revise an existing one, confirm a 100% exact run (no edits), deprecate an obsolete one, or list active workflows."
                },
                "id": { "type": "string", "description": "Workflow memory id (required for optimize and record_run)." },
                "parent_id": { "type": "string", "description": "apply only: id of the task whose subtasks should receive the workflow steps (default: the active task). Use it to hang a procedure on a specific step of the plan." },
                "prepend": { "type": "boolean", "description": "apply only: put the workflow steps at the START of the target task's subtasks instead of the end. Use it when the procedure must run before the rest of that task." },
                "query": { "type": "string", "description": "Search query for action='find'." },
                "title": { "type": "string", "description": "Clear workflow title (required for save, optional for optimize)." },
                "trigger": { "type": "string", "description": "When/why this workflow applies (user intent phrases)." },
                "steps": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Minimal ordered list of atomic steps. Always aim to minimize total steps."
                },
                "observations": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Verified shortcuts, working endpoints/flags, or prerequisites learned."
                },
                "avoid": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Failed approaches, deprecated paths, or pitfalls to skip in future runs."
                },
                "replace_observations": { "type": "boolean", "description": "Replace instead of merging observations (optimize only)." },
                "replace_avoid": { "type": "boolean", "description": "Replace instead of merging avoid entries (optimize only)." },
                "reason": { "type": "string", "description": "Why this workflow was created or optimized (e.g. 'Removed redundant check after error 403')." },
                "entities": { "type": "string", "description": "Comma separated entities/keywords." },
                "tags": { "type": "string", "description": "Comma separated tags." },
                "scope": { "type": "string", "description": "Scope, default 'global'." },
                "project": { "type": "string", "description": "Optional project id." },
                "limit": { "type": "integer", "description": "Max items for find/list." }
            },
            "required": ["action"]
        }),
    )
}

fn str_list(args: &Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn opt_str_list(args: &Value, key: &str) -> Option<Vec<String>> {
    args.get(key).map(|_| str_list(args, key))
}

fn csv_list(args: &Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub async fn call(memory: &KaedeMemory, args: &Value) -> anyhow::Result<ToolOutput> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .context("workflow requires 'action'")?
        .trim();

    match action {
        "confirm" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='confirm' requires 'id'")?;
            // confirm never edits: reject any editing field so the contract stays explicit.
            for forbidden in ["steps", "observations", "avoid", "trigger", "title"] {
                if args.get(forbidden).is_some() {
                    bail!(
                        "workflow action='confirm' only stamps verification; it does not edit '{forbidden}'. Use action='revise' with a reason to change the workflow."
                    );
                }
            }
            match memory.confirm_workflow(id).await? {
                Some(rev) => Ok(ToolOutput::ok(format!(
                    "Confirmed workflow {id} as 100% exact at rev {rev} (verified_rev={rev}). Nothing was edited."
                ))),
                None => Ok(ToolOutput::ok(format!("No workflow found with id '{id}'."))),
            }
        }
        "deprecate" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='deprecate' requires 'id'")?;
            let reason = args
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if reason.is_empty() {
                bail!("workflow action='deprecate' requires a non-empty 'reason'");
            }
            if memory.deprecate_workflow(id, &reason).await? {
                Ok(ToolOutput::ok(format!(
                    "Deprecated workflow {id}: {reason}. It will no longer be offered by preflight or find."
                )))
            } else {
                Ok(ToolOutput::ok(format!("No workflow found with id '{id}'.")))
            }
        }
        "get" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='get' requires 'id'")?;
            match memory.get_workflow(id).await? {
                Some(m) => {
                    let verified = if m.verified_rev == m.revision && m.revision > 0 {
                        "verified"
                    } else {
                        "unverified"
                    };
                    let mut lines = vec![format!(
                        "[{}] {} (id={}, steps={}, rev={}, {})",
                        m.kind, m.title, m.id, m.steps_count, m.revision, verified
                    )];
                    let body = m.text.trim();
                    // The rendered body already starts with `Trigger: ...`; only print the
                    // header line when the body does not carry it (legacy/empty bodies).
                    if !m.trigger.is_empty()
                        && !body.lines().any(|l| l.trim_start().starts_with("Trigger:"))
                    {
                        lines.push(format!("Trigger: {}", m.trigger));
                    }
                    lines.push(String::new());
                    lines.push(body.to_string());
                    Ok(ToolOutput::ok(lines.join("\n")))
                }
                None => Ok(ToolOutput::ok(format!("No workflow found with id '{id}'."))),
            }
        }
        "find" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='find' requires 'query'")?;
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let matches = memory.find_workflows(query, limit).await?;
            if matches.is_empty() {
                return Ok(ToolOutput::ok(format!(
                    "No saved workflow matched '{query}'. Proceed carefully and save one with workflow(action='save') if this task is repeatable."
                )));
            }
            let mut lines = vec![format!("Found {} workflow(s):", matches.len())];
            for (idx, m) in matches.iter().enumerate() {
                let verified = if m.verified_rev == m.revision && m.revision > 0 {
                    "verified"
                } else {
                    "unverified"
                };
                lines.push(format!(
                    "\n{}. [{}] {} (id={}, score={:.3}, steps={}, rev={}, {})\n   trigger: {}",
                    idx + 1,
                    m.kind,
                    m.title,
                    m.id,
                    m.score,
                    m.steps_count,
                    m.revision,
                    verified,
                    if m.trigger.is_empty() { "-" } else { m.trigger.as_str() }
                ));
            }
            lines.push(
                "\nHeaders only. Call `workflow(action=\"get\", id=\"...\")` to read the full steps of the one you pick."
                    .to_string(),
            );
            let wf_ids: Vec<String> = matches.iter().map(|m| m.id.clone()).collect();
            let mut ctx_parts = vec![query.to_string()];
            for m in &matches {
                ctx_parts.push(m.title.clone());
                ctx_parts.push(m.text.clone());
            }
            let ctx_blob = ctx_parts.join("\n");
            let creds = memory.contextual_credentials_for_hits(&wf_ids, &ctx_blob, &[], 6);
            if !creds.is_empty() {
                lines.push("\nContextual Vault Credentials (masked; call `credential(action=\"get\", id=...)` ONLY when authenticating):".to_string());
                for c in creds {
                    let user_s = if c.username.is_empty() { String::new() } else { format!(" user={}", c.username) };
                    lines.push(format!(
                        "- id={} [{}/{}]{} secret={} links=[{}]",
                        c.id, c.category, c.service, user_s, c.secret_hint, c.linked_ids.join(",")
                    ));
                }
            }
            if let Some(tree_hint) = memory.vault_category_summary() {
                lines.push(format!("\nVault Tree categories: {tree_hint}"));
            }
            Ok(ToolOutput::ok(lines.join("\n")))
        }
        "list" => {
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(15) as usize;
            let list = memory.list_workflows(limit).await?;
            if list.is_empty() {
                return Ok(ToolOutput::ok("No saved workflows yet.".to_string()));
            }
            let mut lines = vec![format!("Active workflows ({}):", list.len())];
            for m in list {
                lines.push(format!(
                    "- id={} [{}] {} (steps={}, rev={}, runs={})",
                    m.id, m.kind, m.title, m.steps_count, m.revision, m.runs
                ));
            }
            Ok(ToolOutput::ok(lines.join("\n")))
        }
        "save" => {
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='save' requires 'title'")?
                .to_string();
            let steps = str_list(args, "steps");
            if steps.is_empty() {
                bail!("workflow action='save' requires non-empty 'steps' array");
            }
            let trigger = args
                .get("trigger")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let observations = str_list(args, "observations");
            let avoid = str_list(args, "avoid");
            let sec_blob = format!(
                "{}\n{}\n{}",
                steps.join("\n"),
                observations.join("\n"),
                avoid.join("\n")
            );
            let res = memory
                .save_workflow(WorkflowSaveRequest {
                    title,
                    trigger,
                    steps,
                    observations,
                    avoid,
                    entities: csv_list(args, "entities"),
                    tags: csv_list(args, "tags"),
                    scope: args
                        .get("scope")
                        .and_then(|v| v.as_str())
                        .unwrap_or("global")
                        .to_string(),
                    project: args.get("project").and_then(|v| v.as_str()).map(str::to_string),
                    reason: args.get("reason").and_then(|v| v.as_str()).map(str::to_string),
                    source: Some("agent".to_string()),
                })
                .await?;
            let mut msg = if res.updated_existing {
                let delta = res
                    .previous_steps_count
                    .map(|p| format!(" (steps {p} -> {})", res.steps_count))
                    .unwrap_or_default();
                format!(
                    "Updated existing workflow '{}' id={}, rev {}{}",
                    res.title, res.id, res.revision, delta
                )
            } else {
                format!(
                    "Saved workflow '{}' id={}, steps={}, rev={}",
                    res.title, res.id, res.steps_count, res.revision
                )
            };
            if let Some(kind_hint) = contains_possible_secret(&sec_blob) {
                msg.push_str(&format!(
                    "\n[security] Detected possible plaintext secret ({kind_hint}). Store passwords/keys via `credential(action=\"save\", linked_ids=\"{}\")` instead of workflow text.",
                    res.id
                ));
            }
            if !res.related.is_empty() {
                msg.push_str("\nRelated workflows:");
                for r in res.related {
                    msg.push_str(&format!("\n  - {} sim={:.3}: {}", r.id, r.score, r.summary));
                }
            }
            Ok(ToolOutput::ok(msg))
        }
        "optimize" | "revise" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='optimize' requires 'id'")?
                .to_string();
            let replace_obs = args
                .get("replace_observations")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let replace_av = args
                .get("replace_avoid")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let obs_list = opt_str_list(args, "observations");
            let avoid_list = opt_str_list(args, "avoid");

            let (add_observations, replace_observations) = if replace_obs {
                (Vec::new(), obs_list)
            } else {
                (obs_list.unwrap_or_default(), None)
            };
            let (add_avoid, replace_avoid) = if replace_av {
                (Vec::new(), avoid_list)
            } else {
                (avoid_list.unwrap_or_default(), None)
            };

            let res = memory
                .optimize_workflow(WorkflowOptimizeRequest {
                    id: id.clone(),
                    title: args.get("title").and_then(|v| v.as_str()).map(str::to_string),
                    trigger: args.get("trigger").and_then(|v| v.as_str()).map(str::to_string),
                    steps: opt_str_list(args, "steps"),
                    add_observations,
                    add_avoid,
                    replace_observations,
                    replace_avoid,
                    entities: args.get("entities").map(|_| csv_list(args, "entities")),
                    tags: args.get("tags").map(|_| csv_list(args, "tags")),
                    reason: args.get("reason").and_then(|v| v.as_str()).map(str::to_string),
                    increment_runs: true,
                })
                .await?;
            match res {
                Some(r) => {
                    let prev = r.previous_steps_count.unwrap_or(r.steps_count);
                    let diff = r.steps_count as isize - prev as isize;
                    Ok(ToolOutput::ok(format!(
                        "Optimized workflow '{}' id={}, steps {} -> {} ({:+}), rev {}",
                        r.title, r.id, prev, r.steps_count, diff, r.revision
                    )))
                }
                None => Ok(ToolOutput::ok(format!("No workflow found with id '{id}'."))),
            }
        }
        "record_run" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("workflow action='record_run' requires 'id'")?;
            let exact = args.get("exact").and_then(|v| v.as_bool()).unwrap_or(true);
            if !exact {
                return Ok(ToolOutput::ok(format!(
                    "Workflow {id} was marked as NOT 100% exact. Call `workflow(action=\"optimize\", id=\"{id}\", steps=[...], observations=[...], avoid=[...], reason=...)` to eliminate extra steps or errors."
                )));
            }
            if memory.record_workflow_run(id).await? {
                Ok(ToolOutput::ok(format!(
                    "Confirmed 100% exact run for workflow {id} (runs incremented)."
                )))
            } else {
                Ok(ToolOutput::ok(format!("No workflow found with id '{id}'.")))
            }
        }
        other => bail!("unknown workflow action '{other}'"),
    }
}
