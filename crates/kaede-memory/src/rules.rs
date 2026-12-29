//! Rules: constraints the user said must ALWAYS hold.
//!
//! A rule is its own memory node (`kind = "rule"`), not a flag copied into
//! every workflow. That matters because several workflows often share the same
//! rule ("always install kaede-agent after building" applies to the build
//! workflow, the deploy workflow and the release workflow). With a flag, the
//! rule text would be duplicated three times and could drift between copies.
//! With a node, it is written once and the workflows link to it.
//!
//! # When a rule is active
//!
//! A rule is ALWAYS linked to at least one workflow. There are no global rules:
//! a rule that applied to everything would be injected on every turn and would
//! flood the context. A rule activates together with the workflows it belongs
//! to — when a workflow is applied, its rules come with it.
//!
//! That is what keeps the context small: a rule that belongs to a workflow you
//! are not running is never injected. Only the rules of the workflows in play
//! reach the prompt.
//!
//! # Scope
//!
//! A rule carries `project` like any other memory. A rule scoped to another
//! project is never injected, so 1000 rules across 1000 projects cost nothing
//! outside their project.

use crate::engine::KaedeMemory;
use crate::types::{BackendFilter, RecallRequest, WriteRequest};
use anyhow::bail;
use serde_json::json;
use std::collections::HashSet;

/// Hard cap on how many rules can reach the prompt in one turn.
///
/// Rules are injected unconditionally once active, so without a cap a large
/// collection would flood the context. With the cap the cost per turn is
/// bounded no matter how many rules exist; the most relevant ones win the
/// slots.
pub const RULES_LIMIT: usize = 8;

/// What happens when a command matches a rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleKind {
    /// The command is always blocked. It cannot be run at all.
    Deny,
    /// The command needs the user's explicit approval before it runs.
    Confirm,
}

impl RuleKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RuleKind::Deny => "deny",
            RuleKind::Confirm => "confirm",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "deny" | "prohibit" | "prohibitive" | "block" | "forbid" => Some(RuleKind::Deny),
            "confirm" | "ask" | "approve" | "evaluation" => Some(RuleKind::Confirm),
            _ => None,
        }
    }
}

/// One rule as the prompt sees it.
#[derive(Debug, Clone)]
pub struct Rule {
    pub id: String,
    pub text: String,
    /// Workflows this rule is linked to. Empty = global rule.
    pub workflows: Vec<String>,
    pub project: Option<String>,
    /// Command patterns that trigger this rule (substring match on the shell
    /// command). Empty = the rule is advisory only and blocks nothing.
    pub commands: Vec<String>,
    /// Whether a matching command is blocked outright or needs confirmation.
    pub kind: RuleKind,
}

/// Tag prefix that stores a command pattern on the rule node.
const CMD_TAG_PREFIX: &str = "cmd:";
/// Tag that stores the rule kind on the rule node.
const KIND_TAG_PREFIX: &str = "rule-kind:";

/// Read the command patterns and kind out of a rule node's tags.
fn parse_rule_tags(tags: &[String]) -> (Vec<String>, RuleKind) {
    let mut commands = Vec::new();
    let mut kind = RuleKind::Confirm;
    for tag in tags {
        if let Some(cmd) = tag.strip_prefix(CMD_TAG_PREFIX) {
            let cmd = cmd.trim();
            if !cmd.is_empty() {
                commands.push(cmd.to_string());
            }
        } else if let Some(raw) = tag.strip_prefix(KIND_TAG_PREFIX)
            && let Some(parsed) = RuleKind::parse(raw)
        {
            kind = parsed;
        }
    }
    (commands, kind)
}

/// Tags of a point payload, as plain strings.
fn payload_tags(payload: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
    payload
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Lowercase alphanumeric tokens of length >= 3, for cheap relevance ranking.
fn tokens(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(str::to_string)
        .collect()
}

impl KaedeMemory {
    /// Save a rule, or update the existing one with the same text.
    ///
    /// `workflows` are the workflow ids this rule belongs to. Empty means the
    /// rule is global and always active.
    pub async fn save_rule(
        &self,
        text: &str,
        workflows: &[String],
        project: Option<&str>,
        scope: &str,
    ) -> anyhow::Result<String> {
        self.save_rule_with_commands(text, workflows, project, scope, &[], RuleKind::Confirm)
            .await
    }

    /// Save a rule that also blocks or gates shell commands.
    ///
    /// `commands` are substring patterns matched against the shell command
    /// line. `kind` decides whether a match is blocked outright (`Deny`) or
    /// needs the user's approval (`Confirm`).
    pub async fn save_rule_with_commands(
        &self,
        text: &str,
        workflows: &[String],
        project: Option<&str>,
        scope: &str,
        commands: &[String],
        kind: RuleKind,
    ) -> anyhow::Result<String> {
        let text = text.trim();
        if text.is_empty() {
            bail!("Rule text cannot be empty");
        }
        // A rule must belong to at least one workflow. There are no global
        // rules: one that applied to everything would be injected on every
        // turn and would flood the context.
        let workflows: Vec<&String> = workflows.iter().filter(|w| !w.trim().is_empty()).collect();
        if workflows.is_empty() {
            bail!(
                "A rule must be linked to at least one workflow id. There are no global rules: \
                 a rule that applies to everything would be injected on every turn."
            );
        }
        let mut tags = vec!["rule".to_string()];
        for cmd in commands {
            let cmd = cmd.trim();
            if !cmd.is_empty() {
                tags.push(format!("{CMD_TAG_PREFIX}{cmd}"));
            }
        }
        if !commands.is_empty() {
            tags.push(format!("{KIND_TAG_PREFIX}{}", kind.as_str()));
        }
        let res = self
            .write_node(WriteRequest {
                kind: "rule".to_string(),
                text: text.to_string(),
                summary: Some(text.to_string()),
                scope: if scope.trim().is_empty() {
                    "global".to_string()
                } else {
                    scope.trim().to_string()
                },
                project: project.map(str::to_string),
                tags,
                entities: Vec::new(),
                links: Vec::new(),
                supersedes_id: None,
                source: Some("agent".to_string()),
            })
            .await?;
        // Link the rule to its workflows. The edge is stored on the rule node
        // (`edges`) and mirrored as a backlink on the workflow, so both
        // directions can be walked.
        for wf in workflows {
            let wf = wf.trim();
            if wf.is_empty() {
                continue;
            }
            self.link_rule(&res.id, wf).await?;
        }
        Ok(res.id)
    }

    /// Link a rule to a workflow (idempotent).
    pub async fn link_rule(&self, rule_id: &str, workflow_id: &str) -> anyhow::Result<()> {
        self.link(rule_id, "applies_to", workflow_id).await
    }

    /// Every rule that applies to this turn.
    ///
    /// `active_workflows` are the workflow ids in play (the one applied this
    /// turn, plus any the caller wants to include). A rule is returned when:
    ///
    ///   * it is global (no workflow links), or
    ///   * it is linked to one of `active_workflows`.
    ///
    /// Rules scoped to another project are dropped. The result is ranked by
    /// token overlap with `query` and capped at `limit`.
    pub async fn active_rules(
        &self,
        project: Option<&str>,
        active_workflows: &[String],
        query: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<Rule>> {
        self.ensure_ready().await?;
        let cap = limit.max(1);
        let filter = BackendFilter {
            kinds: vec!["rule".to_string()],
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let (points, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), 512, None, false)
            .await?;

        let query_tokens = tokens(query);
        let mut scored: Vec<(usize, Rule)> = points
            .into_iter()
            .filter_map(|p| {
                let rule_project = p
                    .payload
                    .get("project")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                // A rule scoped to another project never applies.
                if let Some(rp) = rule_project
                    && Some(rp) != project
                {
                    return None;
                }
                let text = p
                    .payload
                    .get("text")
                    .or_else(|| p.payload.get("document"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    return None;
                }
                // Workflows this rule belongs to: the `applies_to` edges.
                let workflows: Vec<String> = p
                    .payload
                    .get("edges")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|e| {
                                e.get("rel").and_then(|v| v.as_str()) == Some("applies_to")
                            })
                            .filter_map(|e| e.get("to").and_then(|v| v.as_str()).map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let (commands, kind) = parse_rule_tags(&payload_tags(&p.payload));
                let rule = Rule {
                    id: p.id.clone(),
                    text,
                    workflows,
                    project: rule_project.map(str::to_string),
                    commands,
                    kind,
                };
                // A rule only applies when one of its workflows is in play.
                // There are no global rules: an unlinked rule is a data error
                // and is skipped rather than injected everywhere.
                let applies = rule
                    .workflows
                    .iter()
                    .any(|w| active_workflows.iter().any(|a| a == w));
                if !applies {
                    return None;
                }
                let hay = tokens(&rule.text);
                let overlap = query_tokens.intersection(&hay).count();
                Some((overlap, rule))
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.text.cmp(&b.1.text)));
        Ok(scored.into_iter().take(cap).map(|(_, r)| r).collect())
    }

    /// Every rule linked to a workflow, for `workflow(action="get")`.
    pub async fn rules_for_workflow(&self, workflow_id: &str) -> anyhow::Result<Vec<Rule>> {
        self.ensure_ready().await?;
        let filter = BackendFilter {
            kinds: vec!["rule".to_string()],
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let (points, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), 512, None, false)
            .await?;
        Ok(points
            .into_iter()
            .filter_map(|p| {
                let workflows: Vec<String> = p
                    .payload
                    .get("edges")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|e| {
                                e.get("rel").and_then(|v| v.as_str()) == Some("applies_to")
                            })
                            .filter_map(|e| e.get("to").and_then(|v| v.as_str()).map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                if !workflows.iter().any(|w| w == workflow_id) {
                    return None;
                }
                let text = p
                    .payload
                    .get("text")
                    .or_else(|| p.payload.get("document"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    return None;
                }
                let (commands, kind) = parse_rule_tags(&payload_tags(&p.payload));
                Some(Rule {
                    id: p.id.clone(),
                    text,
                    workflows,
                    project: p
                        .payload
                        .get("project")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    commands,
                    kind,
                })
            })
            .collect())
    }

    /// List every active rule, for `workflow(action="list")` and debugging.
    pub async fn list_rules(&self, limit: usize) -> anyhow::Result<Vec<Rule>> {
        self.ensure_ready().await?;
        let filter = BackendFilter {
            kinds: vec!["rule".to_string()],
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let (points, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), limit.max(1), None, false)
            .await?;
        Ok(points
            .into_iter()
            .filter_map(|p| {
                let text = p
                    .payload
                    .get("text")
                    .or_else(|| p.payload.get("document"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    return None;
                }
                let workflows: Vec<String> = p
                    .payload
                    .get("edges")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|e| {
                                e.get("rel").and_then(|v| v.as_str()) == Some("applies_to")
                            })
                            .filter_map(|e| e.get("to").and_then(|v| v.as_str()).map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let (commands, kind) = parse_rule_tags(&payload_tags(&p.payload));
                Some(Rule {
                    id: p.id.clone(),
                    text,
                    workflows,
                    project: p
                        .payload
                        .get("project")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    commands,
                    kind,
                })
            })
            .collect())
    }
}

/// A rule that matches a shell command, with the reason it matched.
#[derive(Debug, Clone)]
pub struct CommandRuleHit {
    pub rule: Rule,
    /// The command pattern that matched.
    pub pattern: String,
}

impl KaedeMemory {
    /// Rules whose command patterns match `command`.
    ///
    /// Matching is a case-insensitive substring test, so a rule for `parec`
    /// catches `parec --device=...` too. Rules without command patterns are
    /// advisory only and never match. A `Deny` hit wins over a `Confirm` hit.
    pub async fn rules_blocking_command(
        &self,
        command: &str,
        project: Option<&str>,
    ) -> anyhow::Result<Vec<CommandRuleHit>> {
        let rules = self.list_rules(512).await?;
        let needle = command.to_lowercase();
        let mut hits = Vec::new();
        for rule in rules {
            if let Some(rp) = rule.project.as_deref()
                && Some(rp) != project
            {
                continue;
            }
            for pattern in &rule.commands {
                if command_matches(&needle, pattern) {
                    hits.push(CommandRuleHit {
                        rule: rule.clone(),
                        pattern: pattern.clone(),
                    });
                    break;
                }
            }
        }
        // A hard block always wins, so the caller only has to look at the first.
        hits.sort_by_key(|h| match h.rule.kind {
            RuleKind::Deny => 0,
            RuleKind::Confirm => 1,
        });
        Ok(hits)
    }
}

/// Does `command` (already lowercased) really invoke `pattern`?
///
/// A plain substring test is too eager: a `python3 - <<EOF` whose heredoc
/// merely *mentions* the pattern got blocked, and so did any command that
/// touched a file named after it. The pattern only counts when it appears as
/// the start of a command segment (after `;`, `&&`, `||`, `|`, `(` or at the
/// beginning) and is followed by a word boundary.
fn command_matches(command: &str, pattern: &str) -> bool {
    let pat = pattern.trim().to_lowercase();
    if pat.is_empty() {
        return false;
    }
    // Un patron con espacios o flags se busca tal cual: es una invocacion
    // concreta, no un nombre suelto.
    if pat.contains(' ') {
        return command.contains(&pat);
    }
    let bytes = command.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = command[from..].find(&pat) {
        let start = from + rel;
        let end = start + pat.len();
        // Frontera izquierda: inicio de la linea o un separador de comandos.
        let left_ok = if start == 0 {
            true
        } else {
            let prev = command[..start].trim_end();
            prev.is_empty()
                || prev.ends_with(';')
                || prev.ends_with('&')
                || prev.ends_with('|')
                || prev.ends_with('(')
                || prev.ends_with('`')
                || prev.ends_with('$')
        };
        // Frontera derecha: fin, espacio o separador. Evita que `mpv` case
        // dentro de `mpvfoo` o de una ruta.
        let right_ok = end >= bytes.len()
            || matches!(bytes[end], b' ' | b'\t' | b'\n' | b';' | b'&' | b'|' | b')' | b'`');
        if left_ok && right_ok {
            return true;
        }
        from = end;
    }
    false
}

/// Render the rules block for the prompt. Empty when there are no rules.
pub fn render_rules_block(rules: &[Rule]) -> String {
    if rules.is_empty() {
        return String::new();
    }
    let mut lines = Vec::new();
    for r in rules {
        let mut line = format!(
            "- {} (id={}, applies with {} workflow(s))",
            r.text,
            r.id,
            r.workflows.len()
        );
        if !r.commands.is_empty() {
            let verb = match r.kind {
                RuleKind::Deny => "BLOCKS",
                RuleKind::Confirm => "ASKS BEFORE RUNNING",
            };
            line.push_str(&format!(
                " [{} commands matching: {}]",
                verb,
                r.commands.join(", ")
            ));
        }
        lines.push(line);
    }
    format!(
        "<kaede_rules>\n\
         RULES the user said must ALWAYS hold while their workflow is in play. Obey them without being reminded. \
         If one conflicts with the current request, say so explicitly instead of silently ignoring it.\n\
         {}\n\
         </kaede_rules>",
        lines.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::test_helpers::MockVectorBackend;
    use crate::embeddings::test_helpers::TestHashEmbedder;
    use kaede_core::config::MemoryConfig;
    use std::sync::Arc;

    fn test_memory() -> KaedeMemory {
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        KaedeMemory::with_components(cfg, backend, embedder)
    }

    #[tokio::test]
    async fn a_rule_only_applies_when_its_workflow_is_active() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Compilar y publicar maple-shell".into(),
                trigger: "cuando hay que compilar maple-shell".into(),
                steps: vec!["Compilar el binario".into(), "Publicar en GitHub".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "global".into(),
                project: None,
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        let rule_id = mem
            .save_rule(
                "Siempre instalar el binario tras compilar",
                &[wf.id.clone()],
                None,
                "global",
            )
            .await
            .unwrap();

        // With the workflow active, the rule applies.
        let active = mem
            .active_rules(None, &[wf.id.clone()], "compilar maple-shell", 8)
            .await
            .unwrap();
        assert_eq!(active.len(), 1, "the rule must apply with its workflow");
        assert_eq!(active[0].id, rule_id);

        // With no workflow active, the rule does NOT apply: there are no global
        // rules, so nothing is injected.
        let inactive = mem
            .active_rules(None, &[], "compilar maple-shell", 8)
            .await
            .unwrap();
        assert!(
            inactive.is_empty(),
            "a rule must not apply when its workflow is not in play"
        );

        // With a different workflow active, the rule still does not apply.
        let other = mem
            .active_rules(None, &["otro-workflow".to_string()], "compilar maple-shell", 8)
            .await
            .unwrap();
        assert!(other.is_empty(), "a rule from another workflow must not leak");
    }

    #[tokio::test]
    async fn a_rule_scoped_to_another_project_never_applies() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Compilar y publicar maple-shell".into(),
                trigger: "cuando hay que compilar maple-shell".into(),
                steps: vec!["Compilar el binario".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "project".into(),
                project: Some("maple-shell".into()),
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        mem.save_rule(
            "Siempre instalar el binario tras compilar",
            &[wf.id.clone()],
            Some("maple-shell"),
            "project",
        )
        .await
        .unwrap();

        // Inside the project: applies.
        let inside = mem
            .active_rules(Some("maple-shell"), &[wf.id.clone()], "compilar", 8)
            .await
            .unwrap();
        assert_eq!(inside.len(), 1);

        // Outside the project: never.
        let outside = mem
            .active_rules(Some("otro-proyecto"), &[wf.id.clone()], "compilar", 8)
            .await
            .unwrap();
        assert!(
            outside.is_empty(),
            "a rule scoped to another project must never be injected"
        );
    }

    #[tokio::test]
    async fn save_rule_requires_a_workflow() {
        let mem = test_memory();
        let err = mem
            .save_rule("regla global", &[], None, "global")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("at least one workflow"),
            "a rule without a workflow must be rejected, got: {err}"
        );
    }

    #[tokio::test]
    async fn rules_are_capped_by_limit() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Workflow con muchas reglas".into(),
                trigger: "cuando se aplica".into(),
                steps: vec!["Paso uno".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "global".into(),
                project: None,
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        for i in 0..12 {
            mem.save_rule(
                &format!("regla numero {i} sobre compilar"),
                &[wf.id.clone()],
                None,
                "global",
            )
            .await
            .unwrap();
        }
        let got = mem
            .active_rules(None, &[wf.id.clone()], "compilar", 3)
            .await
            .unwrap();
        assert_eq!(got.len(), 3, "the limit must cap how many rules reach the prompt");
    }

    #[test]
    fn a_rule_without_workflows_is_never_rendered_as_global() {
        // There are no global rules: an unlinked rule is a data error. The
        // renderer must still show it as workflow-scoped, never as a rule that
        // applies everywhere.
        let r = Rule {
            id: "r1".into(),
            text: "always install kaede-agent after building".into(),
            workflows: Vec::new(),
            project: None,
            commands: Vec::new(),
            kind: RuleKind::Confirm,
        };
        let out = render_rules_block(&[r]);
        assert!(out.contains("applies with 0 workflow(s)"));
    }

    #[test]
    fn render_block_is_empty_without_rules() {
        assert!(render_rules_block(&[]).is_empty());
    }

    #[test]
    fn render_block_lists_every_rule() {
        let rules = vec![
            Rule {
                id: "r1".into(),
                text: "always install kaede-agent after building".into(),
                workflows: vec!["wf-build".into()],
                project: None,
                commands: Vec::new(),
                kind: RuleKind::Confirm,
            },
            Rule {
                id: "r2".into(),
                text: "never push without tests".into(),
                workflows: vec!["wf-1".into(), "wf-2".into()],
                project: None,
                commands: Vec::new(),
                kind: RuleKind::Confirm,
            },
        ];
        let out = render_rules_block(&rules);
        assert!(out.contains("<kaede_rules>"));
        assert!(out.contains("always install kaede-agent after building"));
        assert!(out.contains("never push without tests"));
        assert!(out.contains("applies with 2 workflow(s)"));
    }

    #[test]
    fn tokens_ignore_short_words() {
        let t = tokens("Always install kaede-agent after building");
        assert!(t.contains("always"));
        assert!(t.contains("install"));
        assert!(!t.contains("ka")); // too short
    }

    #[test]
    fn rule_kind_parses_its_aliases() {
        assert_eq!(RuleKind::parse("deny"), Some(RuleKind::Deny));
        assert_eq!(RuleKind::parse("prohibit"), Some(RuleKind::Deny));
        assert_eq!(RuleKind::parse("confirm"), Some(RuleKind::Confirm));
        assert_eq!(RuleKind::parse("ask"), Some(RuleKind::Confirm));
        assert_eq!(RuleKind::parse("nonsense"), None);
    }

    #[test]
    fn rule_tags_round_trip_commands_and_kind() {
        let tags = vec![
            "rule".to_string(),
            "cmd:parec".to_string(),
            "cmd:ffplay".to_string(),
            "rule-kind:deny".to_string(),
        ];
        let (commands, kind) = parse_rule_tags(&tags);
        assert_eq!(commands, vec!["parec".to_string(), "ffplay".to_string()]);
        assert_eq!(kind, RuleKind::Deny);
    }

    #[test]
    fn rule_tags_default_to_confirm_without_commands() {
        let (commands, kind) = parse_rule_tags(&["rule".to_string()]);
        assert!(commands.is_empty());
        assert_eq!(kind, RuleKind::Confirm);
    }

    #[tokio::test]
    async fn a_deny_rule_matches_a_command_by_substring() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Medir audio".into(),
                trigger: "cuando hay que medir audio".into(),
                steps: vec!["Medir".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "global".into(),
                project: None,
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        mem.save_rule_with_commands(
            "never play audio without asking",
            &[wf.id.clone()],
            None,
            "global",
            &["parec".to_string()],
            RuleKind::Deny,
        )
        .await
        .unwrap();

        let hits = mem
            .rules_blocking_command("parec --device=@DEFAULT_MONITOR@ --format=s16le", None)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].pattern, "parec");
        assert_eq!(hits[0].rule.kind, RuleKind::Deny);

        // A command that does not match is untouched.
        let none = mem.rules_blocking_command("ls -la", None).await.unwrap();
        assert!(none.is_empty());
    }

    #[tokio::test]
    async fn a_deny_rule_wins_over_a_confirm_rule() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Medir audio".into(),
                trigger: "cuando hay que medir audio".into(),
                steps: vec!["Medir".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "global".into(),
                project: None,
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        mem.save_rule_with_commands(
            "ask before recording",
            &[wf.id.clone()],
            None,
            "global",
            &["parec".to_string()],
            RuleKind::Confirm,
        )
        .await
        .unwrap();
        mem.save_rule_with_commands(
            "never record",
            &[wf.id.clone()],
            None,
            "global",
            &["parec".to_string()],
            RuleKind::Deny,
        )
        .await
        .unwrap();

        let hits = mem
            .rules_blocking_command("parec out.wav", None)
            .await
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].rule.kind, RuleKind::Deny);
    }

    #[tokio::test]
    async fn a_rule_without_commands_blocks_nothing() {
        let mem = test_memory();
        let wf = mem
            .save_workflow(crate::types::WorkflowSaveRequest {
                title: "Medir audio".into(),
                trigger: "cuando hay que medir audio".into(),
                steps: vec!["Medir".into()],
                observations: Vec::new(),
                avoid: Vec::new(),
                entities: Vec::new(),
                tags: Vec::new(),
                scope: "global".into(),
                project: None,
                reason: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        mem.save_rule("always be careful", &[wf.id.clone()], None, "global")
            .await
            .unwrap();
        let hits = mem
            .rules_blocking_command("parec out.wav", None)
            .await
            .unwrap();
        assert!(hits.is_empty());
    }

    #[test]
    fn pattern_matches_only_a_real_invocation() {
        // El patron suelto casa cuando es el comando.
        assert!(command_matches("mpv --fs movie.mkv", "mpv"));
        assert!(command_matches("cd /x && mpv --fs a.mkv", "mpv"));
        assert!(command_matches("ffmpeg -i a | mpv -", "mpv"));
        // No casa dentro de otra palabra ni de una ruta.
        assert!(!command_matches("mpvfoo --bar", "mpv"));
        assert!(!command_matches("ls /home/x/mpv", "mpv"));
        // No casa cuando solo se menciona en un heredoc o comentario.
        assert!(!command_matches("python3 - <<EOF\n# usa mpv aqui\nEOF", "mpv"));
        // Un patron con flags se busca tal cual.
        assert!(command_matches("mpv --fs a.mkv", "mpv --fs"));
    }

}
