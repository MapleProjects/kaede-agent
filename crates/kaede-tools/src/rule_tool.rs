//! Native `rule` tool: constraints the user said must ALWAYS hold.
//!
//! A rule is its own memory node (`kind = "rule"`) linked to one or more
//! workflows. It is NOT a flag copied into every workflow: three workflows that
//! share the same rule link to ONE rule node, so the rule is written once and
//! cannot drift between copies.
//!
//! There are no global rules. A rule must belong to at least one workflow, and
//! it activates together with that workflow — so a rule for a workflow you are
//! not running never reaches the prompt.

use crate::registry::ToolOutput;
use anyhow::{Context, bail};
use kaede_memory::KaedeMemory;
use serde_json::{Value, json};

pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "rule",
        "Save or list RULES: constraints the user said must ALWAYS hold (e.g. 'always install kaede-agent after building', 'never push without tests'). \
         A rule is linked to one or more workflows and activates together with them, so it is injected into the prompt when that workflow is in play. \
         There are no global rules: a rule must belong to at least one workflow. \
         Use `save` when the user states a rule, `list` to see the existing ones.",
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["save", "list"],
                    "description": "Operation: save a rule linked to workflows, or list the existing rules."
                },
                "text": {
                    "type": "string",
                    "description": "The rule itself, as the user stated it (required for save)."
                },
                "workflows": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Workflow ids this rule belongs to (required for save, at least one). The rule activates when one of them is applied."
                },
                "project": {
                    "type": "string",
                    "description": "Optional project id. A rule scoped to a project only applies inside it."
                },
                "scope": {
                    "type": "string",
                    "description": "Scope, default 'global'."
                },
                "commands": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Shell command patterns this rule gates (substring match on the command line, e.g. 'parec', 'ffplay'). When a bash command matches one, the rule is enforced before the command runs. Omit for an advisory-only rule."
                },
                "kind": {
                    "type": "string",
                    "enum": ["deny", "confirm"],
                    "description": "What happens when a command matches: 'deny' blocks it outright and it can never run; 'confirm' asks the user first and only runs it if they approve. Default 'confirm'."
                },
                "limit": {
                    "type": "integer",
                    "description": "Max items for list."
                }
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
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

pub async fn call(memory: &KaedeMemory, args: &Value) -> anyhow::Result<ToolOutput> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .context("rule requires 'action'")?;

    match action {
        "save" => {
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("rule action='save' requires 'text'")?
                .to_string();
            let workflows = str_list(args, "workflows");
            if workflows.is_empty() {
                bail!(
                    "rule action='save' requires 'workflows' with at least one workflow id. \
                     There are no global rules: a rule that applies to everything would be \
                     injected on every turn and would flood the context."
                );
            }
            let project = args
                .get("project")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let scope = args
                .get("scope")
                .and_then(|v| v.as_str())
                .unwrap_or("global");
            let commands = str_list(args, "commands");
            let kind = match args.get("kind").and_then(|v| v.as_str()) {
                Some(raw) => kaede_memory::RuleKind::parse(raw).ok_or_else(|| {
                    anyhow::anyhow!(
                        "unknown rule kind '{raw}'; expected 'deny' or 'confirm'"
                    )
                })?,
                None => kaede_memory::RuleKind::Confirm,
            };
            let id = memory
                .save_rule_with_commands(&text, &workflows, project, scope, &commands, kind)
                .await?;
            let gate = if commands.is_empty() {
                String::new()
            } else {
                format!(
                    "\nIt {} shell commands matching: {}",
                    match kind {
                        kaede_memory::RuleKind::Deny => "BLOCKS",
                        kaede_memory::RuleKind::Confirm => "ASKS YOU BEFORE RUNNING",
                    },
                    commands.join(", ")
                )
            };
            Ok(ToolOutput::ok(format!(
                "Saved rule id={id} linked to {} workflow(s): {}\n\
                 It will be injected into the prompt when one of those workflows is applied.{gate}",
                workflows.len(),
                workflows.join(", ")
            )))
        }
        "list" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(50) as usize;
            let rules = memory.list_rules(limit).await?;
            if rules.is_empty() {
                return Ok(ToolOutput::ok("No rules saved yet.".to_string()));
            }
            let mut lines = vec![format!("Rules ({}):", rules.len())];
            for r in rules {
                let wf = if r.workflows.is_empty() {
                    "(no workflow — data error)".to_string()
                } else {
                    r.workflows.join(", ")
                };
                lines.push(format!("- {} id={} workflows=[{}]", r.text, r.id, wf));
            }
            Ok(ToolOutput::ok(lines.join("\n")))
        }
        other => bail!("unknown rule action '{other}'; expected save or list"),
    }
}
