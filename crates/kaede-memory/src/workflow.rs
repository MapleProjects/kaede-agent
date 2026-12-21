use crate::embeddings::EmbedKind;
use crate::engine::KaedeMemory;
use crate::entities::{extract_identifiers, merge_entities};
use crate::ids::{content_hash, point_id_for};
use crate::types::{
    BackendFilter, BackendPoint, RecallHit, RecallRequest, Verify, WorkflowMatch,
    WorkflowOptimizeRequest, WorkflowSaveRequest, WorkflowSaveResult,
};
use anyhow::bail;
use chrono::Utc;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

const MAX_WORKFLOW_STEPS: usize = 24;
const MAX_WORKFLOW_OBS: usize = 16;
const MAX_WORKFLOW_AVOID: usize = 16;
const WORKFLOW_DEDUP_SCORE: f32 = 0.88;

/// Normalize a list of step or observation lines, trimming bullets/numbers and deduplicating.
pub fn normalize_items(
    raw: Vec<String>,
    max_items: usize,
    max_chars: usize,
    strip_numbering: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in raw {
        let mut s = item.trim().to_string();
        if strip_numbering {
            s = strip_list_prefix(&s);
        }
        let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
        let trimmed = collapsed.trim();
        if trimmed.is_empty() {
            continue;
        }
        let clipped: String = if trimmed.chars().count() > max_chars {
            let mut c: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
            c.push('…');
            c
        } else {
            trimmed.to_string()
        };
        let key = clipped.to_lowercase();
        if seen.insert(key) {
            out.push(clipped);
            if out.len() >= max_items {
                break;
            }
        }
    }
    out
}

fn strip_list_prefix(raw: &str) -> String {
    let s = raw.trim();
    if let Some(rest) = s
        .strip_prefix("- ")
        .or_else(|| s.strip_prefix("* "))
        .or_else(|| s.strip_prefix("• "))
    {
        return rest.trim().to_string();
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b')') {
        return s[i + 1..].trim().to_string();
    }
    s.to_string()
}

fn merge_unique(existing: Vec<String>, additions: Vec<String>, max_items: usize) -> Vec<String> {
    let mut merged = normalize_items(existing, max_items * 2, 240, true);
    let mut seen: HashSet<String> = merged.iter().map(|s| s.to_lowercase()).collect();
    for add in normalize_items(additions, max_items, 240, true) {
        let key = add.to_lowercase();
        if seen.insert(key) {
            merged.push(add);
        }
    }
    if merged.len() > max_items {
        let keep_from = merged.len() - max_items;
        merged.drain(0..keep_from);
    }
    merged
}

/// Build the text that gets embedded for a workflow: title + trigger + step titles.
///
/// The body (checks, observations, avoid rules) is deliberately excluded: the vector must
/// represent *when* the workflow applies so semantic recall can pick the right candidate from
/// thousands, and the body is only paid for when the workflow is actually used.
pub fn workflow_descriptor(title: &str, trigger: &str, steps: &[String]) -> String {
    let mut parts = Vec::new();
    parts.push(title.trim().to_string());
    if !trigger.trim().is_empty() {
        parts.push(trigger.trim().to_string());
    }
    let step_titles: Vec<String> = steps
        .iter()
        .take(12)
        .map(|s| {
            let clean = s.trim();
            let chars: Vec<char> = clean.chars().collect();
            if chars.len() > 90 {
                chars[..90].iter().collect::<String>().trim_end().to_string()
            } else {
                clean.to_string()
            }
        })
        .filter(|s| !s.is_empty())
        .collect();
    if !step_titles.is_empty() {
        parts.push(step_titles.join(" · "));
    }
    parts.join("\n")
}

pub fn render_workflow_summary(title: &str, steps_count: usize, revision: u64) -> String {
    let clean_title = title.trim();
    let label = format!("Workflow: {clean_title} ({steps_count} steps, rev {revision})");
    if label.chars().count() > 220 {
        let mut s: String = label.chars().take(219).collect();
        s.push('…');
        s
    } else {
        label
    }
}

pub fn render_workflow_body(
    trigger: &str,
    steps: &[String],
    observations: &[String],
    avoid: &[String],
    revision: u64,
    runs: u64,
    last_change: Option<&str>,
) -> String {
    let mut lines = Vec::new();
    if !trigger.trim().is_empty() {
        lines.push(format!("Trigger: {}", trigger.trim()));
    }
    lines.push(format!(
        "Revision: {revision} | Steps: {} | Runs: {runs}",
        steps.len()
    ));
    if let Some(change) = last_change
        && !change.trim().is_empty()
    {
        lines.push(format!("Last change: {}", change.trim()));
    }
    if !steps.is_empty() {
        lines.push(String::new());
        lines.push("Steps:".to_string());
        for (idx, step) in steps.iter().enumerate() {
            lines.push(format!("{}. {step}", idx + 1));
        }
    }
    if !observations.is_empty() {
        lines.push(String::new());
        lines.push("Observations & Shortcuts:".to_string());
        for obs in observations {
            lines.push(format!("- {obs}"));
        }
    }
    if !avoid.is_empty() {
        lines.push(String::new());
        lines.push("Avoid (Errors & Dead Paths):".to_string());
        for item in avoid {
            lines.push(format!("- {item}"));
        }
    }
    lines.join("\n")
}

fn json_str_vec(payload: &Map<String, Value>, key: &str) -> Vec<String> {
    payload
        .get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_legacy_steps_from_text(text: &str) -> Vec<String> {
    let mut steps = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        let bytes = t.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > 0 && i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b')') {
            let clean = t[i + 1..].trim();
            if !clean.is_empty() {
                steps.push(clean.to_string());
            }
        }
    }
    normalize_items(steps, MAX_WORKFLOW_STEPS, 220, true)
}

pub(crate) fn workflow_match_from_payload(
    id: &str,
    score: f32,
    payload: &Map<String, Value>,
    text_fallback: &str,
) -> WorkflowMatch {
    let kind = payload
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("workflow")
        .to_string();
    let title = payload
        .get("workflow_title")
        .or_else(|| payload.get("summary"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| text_fallback.lines().next().unwrap_or("Workflow").trim().to_string());
    let steps = json_str_vec(payload, "workflow_steps");
    let steps_count = payload
        .get("workflow_steps_count")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or_else(|| {
            if !steps.is_empty() {
                steps.len()
            } else {
                parse_legacy_steps_from_text(text_fallback).len()
            }
        });
    let revision = payload
        .get("workflow_revision")
        .and_then(|v| v.as_u64())
        .unwrap_or(1);
    let runs = payload
        .get("workflow_runs")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let trigger = payload
        .get("workflow_trigger")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let verified_rev = payload
        .get("workflow_verified_rev")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let last_verified_at = payload
        .get("workflow_last_verified_at")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    WorkflowMatch {
        id: id.to_string(),
        kind,
        title,
        score,
        trigger,
        steps_count,
        revision,
        verified_rev,
        last_verified_at,
        runs,
        // Headers only: the body is fetched on demand via `workflow(action="get")`.
        text: String::new(),
    }
}

pub(crate) fn workflow_match_from_hit(hit: &RecallHit) -> WorkflowMatch {
    workflow_match_from_payload(&hit.id, hit.score, &hit.payload, &hit.text)
}

pub(crate) fn workflow_match_from_point(point: &BackendPoint) -> WorkflowMatch {
    let text = point
        .payload
        .get("text")
        .or_else(|| point.payload.get("document"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    workflow_match_from_payload(&point.id, point.score, &point.payload, text)
}

fn title_overlap(a: &str, b: &str) -> f32 {
    let tok = |s: &str| -> HashSet<String> {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 3)
            .map(|w| w.to_lowercase())
            .collect()
    };
    let ta = tok(a);
    let tb = tok(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    ta.intersection(&tb).count() as f32 / ta.union(&tb).count() as f32
}

impl KaedeMemory {
    /// Fetch a single workflow with its full body (steps, observations, avoid rules).
    /// This is the only path that returns the body: preflight/find surface headers only.
    pub async fn get_workflow(&self, id: &str) -> anyhow::Result<Option<WorkflowMatch>> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(None);
        };
        if Self::is_dead(&point.payload) {
            return Ok(None);
        }
        let text = point
            .payload
            .get("text")
            .or_else(|| point.payload.get("document"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut m = workflow_match_from_payload(&point.id, 1.0, &point.payload, &text);
        m.text = text;
        Ok(Some(m))
    }

    /// Search saved `workflow` and legacy `procedure` memories matching `query`.
    pub async fn find_workflows(
        &self,
        query: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<WorkflowMatch>> {
        let req = RecallRequest {
            query: Some(query.trim().to_string()),
            kinds: Some(vec!["workflow".to_string(), "procedure".to_string()]),
            limit: limit.max(1),
            max_chars: 6000,
            ..Default::default()
        };
        let (hits, _) = self.recall_with_hits(&req).await?;
        Ok(hits.iter().map(workflow_match_from_hit).collect())
    }

    /// List active `workflow` (and legacy `procedure`) nodes sorted by most recently updated/used.
    pub async fn list_workflows(&self, limit: usize) -> anyhow::Result<Vec<WorkflowMatch>> {
        self.ensure_ready().await?;
        let cap = limit.max(1);
        let filter = BackendFilter {
            kinds: vec!["workflow".to_string(), "procedure".to_string()],
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let (points, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), cap * 2, None, false)
            .await?;
        let mut items: Vec<(String, WorkflowMatch)> = points
            .into_iter()
            .map(|p| {
                let updated = p
                    .payload
                    .get("updated_at")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                (updated, workflow_match_from_point(&p))
            })
            .collect();
        items.sort_by(|a, b| {
            b.1.kind
                .eq("workflow")
                .cmp(&a.1.kind.eq("workflow"))
                .then_with(|| b.1.runs.cmp(&a.1.runs))
                .then_with(|| b.0.cmp(&a.0))
        });
        Ok(items.into_iter().take(cap).map(|(_, w)| w).collect())
    }

    /// Create a reusable workflow in Kaede Memory, or update an existing equivalent workflow in place.
    pub async fn save_workflow(
        &self,
        req: WorkflowSaveRequest,
    ) -> anyhow::Result<WorkflowSaveResult> {
        self.ensure_ready().await?;
        let title = req.title.trim().to_string();
        if title.is_empty() {
            bail!("Workflow title cannot be empty");
        }
        let steps = normalize_items(req.steps, MAX_WORKFLOW_STEPS, 220, true);
        if steps.is_empty() {
            bail!("Workflow must contain at least one actionable step");
        }
        let trigger = req.trigger.trim().to_string();
        let observations = normalize_items(req.observations, MAX_WORKFLOW_OBS, 240, true);
        let avoid = normalize_items(req.avoid, MAX_WORKFLOW_AVOID, 240, true);
        let scope = if req.scope.trim().is_empty() {
            "global".to_string()
        } else {
            req.scope.trim().to_string()
        };

        // Check for an existing workflow with the same normalized title first so we evolve instead of duplicating.
        let existing_match = self
            .find_existing_workflow_for_merge(&title, &trigger, &steps, &scope, req.project.as_deref())
            .await?;
        if let Some(existing_id) = existing_match {
            if let Some(mut res) = self
                .optimize_workflow(WorkflowOptimizeRequest {
                    id: existing_id,
                    title: Some(title.clone()),
                    trigger: (!trigger.is_empty()).then_some(trigger.clone()),
                    steps: Some(steps.clone()),
                    add_observations: observations.clone(),
                    add_avoid: avoid.clone(),
                    replace_observations: None,
                    replace_avoid: None,
                    entities: (!req.entities.is_empty()).then_some(req.entities.clone()),
                    tags: (!req.tags.is_empty()).then_some(req.tags.clone()),
                    reason: req
                        .reason
                        .clone()
                        .or_else(|| Some("Merged duplicate workflow save".to_string())),
                    increment_runs: true,
                })
                .await?
            {
                res.created = false;
                res.updated_existing = true;
                return Ok(res);
            }
        }

        let revision = 1u64;
        let runs = 1u64;
        let summary = render_workflow_summary(&title, steps.len(), revision);
        let body = render_workflow_body(
            &trigger,
            &steps,
            &observations,
            &avoid,
            revision,
            runs,
            req.reason.as_deref(),
        );
        let now = Utc::now().to_rfc3339();
        let digest = content_hash("workflow", &format!("{title}\n{body}"));
        let point_id = point_id_for(&[
            "workflow",
            &digest,
            &scope,
            req.project.as_deref().unwrap_or(""),
        ]);

        let extracted = extract_identifiers(&format!("{title} {trigger} {body}"));
        let entities = merge_entities(&req.entities, &extracted);
        // NOTE: the generic "workflow" tag is intentionally NOT injected here. `kind` already
        // identifies the node, and a tag shared by every workflow made `tag_overlap` match any
        // prompt containing the word "workflow" (false positives on unrelated tasks).
        let tags = normalize_items(req.tags, 16, 48, false);

        let mut payload = Map::new();
        payload.insert("kind".into(), json!("workflow"));
        payload.insert("text".into(), json!(body));
        payload.insert("summary".into(), json!(summary));
        payload.insert("scope".into(), json!(scope));
        payload.insert("status".into(), json!("active"));
        payload.insert("confidence".into(), json!(1.0));
        payload.insert("hash".into(), json!(digest));
        payload.insert("created_at".into(), json!(now));
        payload.insert("updated_at".into(), json!(now));
        payload.insert("valid_from".into(), json!(now));
        payload.insert("tags".into(), json!(tags));
        payload.insert("entities".into(), json!(entities));
        payload.insert("edges".into(), json!([]));
        payload.insert("backlinks".into(), json!([]));
        payload.insert("deprecated".into(), json!(false));
        payload.insert("workflow_title".into(), json!(title));
        payload.insert("workflow_trigger".into(), json!(trigger));
        payload.insert("workflow_steps".into(), json!(steps));
        payload.insert("workflow_observations".into(), json!(observations));
        payload.insert("workflow_avoid".into(), json!(avoid));
        payload.insert("workflow_revision".into(), json!(revision));
        payload.insert("workflow_steps_count".into(), json!(steps.len()));
        payload.insert("workflow_runs".into(), json!(runs));
        if let Some(ref reason) = req.reason
            && !reason.trim().is_empty()
        {
            payload.insert("workflow_last_change".into(), json!(reason.trim()));
        }
        if let Some(ref src) = req.source
            && !src.trim().is_empty()
        {
            payload.insert("source".into(), json!(src.trim()));
        }
        if let Some(ref proj) = req.project
            && !proj.trim().is_empty()
        {
            payload.insert("project".into(), json!(proj.trim()));
        }

        // The vector represents WHEN the workflow applies, not what its body says: title +
        // trigger + step titles. The body (steps with checks, observations, avoid) stays in the
        // payload and is only served on demand, so 1000 workflows cost ~3 short headers per recall.
        let descriptor = workflow_descriptor(&title, &trigger, &steps);
        let vector = self
            .embedder
            .embed_one(&descriptor, EmbedKind::Document)
            .await?;

        let related = self
            .find_candidates(&vector, "workflow", &entities, &scope, req.project.as_deref())
            .await?;

        self.backend
            .upsert(&self.cfg.collection, &point_id, vector, payload)
            .await?;
        self.registry.lock().await.add_for_kind(Some("workflow"), &entities);
        self.invalidate_caches().await;

        Ok(WorkflowSaveResult {
            id: point_id,
            created: true,
            updated_existing: false,
            title,
            revision,
            steps_count: steps.len(),
            previous_steps_count: None,
            related,
        })
    }

    /// Update an existing workflow (or upgrade a legacy procedure) in place, tracking step reduction and observations.
    pub async fn optimize_workflow(
        &self,
        req: WorkflowOptimizeRequest,
    ) -> anyhow::Result<Option<WorkflowSaveResult>> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[req.id.clone()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(None);
        };
        let mut payload = point.payload;
        let old_text = payload
            .get("text")
            .or_else(|| payload.get("document"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let existing_title = payload
            .get("workflow_title")
            .or_else(|| payload.get("summary"))
            .and_then(|v| v.as_str())
            .unwrap_or("Workflow")
            .trim()
            .to_string();
        let title = req
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or(existing_title);

        let existing_trigger = payload
            .get("workflow_trigger")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let trigger = req
            .trigger
            .as_deref()
            .map(str::trim)
            .map(str::to_string)
            .unwrap_or(existing_trigger);

        let existing_steps = {
            let structured = json_str_vec(&payload, "workflow_steps");
            if !structured.is_empty() {
                structured
            } else {
                parse_legacy_steps_from_text(&old_text)
            }
        };
        let prev_count = existing_steps.len();
        let steps = match req.steps {
            Some(new_steps) => {
                let clean = normalize_items(new_steps, MAX_WORKFLOW_STEPS, 220, true);
                if clean.is_empty() {
                    bail!("Optimized workflow steps cannot be empty");
                }
                clean
            }
            None => existing_steps,
        };

        let existing_obs = json_str_vec(&payload, "workflow_observations");
        let observations = match req.replace_observations {
            Some(rep) => normalize_items(rep, MAX_WORKFLOW_OBS, 240, true),
            None => merge_unique(existing_obs, req.add_observations, MAX_WORKFLOW_OBS),
        };

        let existing_avoid = json_str_vec(&payload, "workflow_avoid");
        let avoid = match req.replace_avoid {
            Some(rep) => normalize_items(rep, MAX_WORKFLOW_AVOID, 240, true),
            None => merge_unique(existing_avoid, req.add_avoid, MAX_WORKFLOW_AVOID),
        };

        let revision = payload
            .get("workflow_revision")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            + 1;
        let runs = payload
            .get("workflow_runs")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            + u64::from(req.increment_runs);

        let last_change = req
            .reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let summary = render_workflow_summary(&title, steps.len(), revision);
        let body = render_workflow_body(
            &trigger,
            &steps,
            &observations,
            &avoid,
            revision,
            runs,
            last_change.as_deref(),
        );

        let extracted = extract_identifiers(&format!("{title} {trigger} {body}"));
        let entities = if let Some(ref decl) = req.entities {
            merge_entities(decl, &extracted)
        } else {
            let existing = json_str_vec(&payload, "entities");
            merge_entities(&existing, &extracted)
        };
        if let Some(ref new_tags) = req.tags {
            let tags = normalize_items(new_tags.clone(), 16, 48, false);
            payload.insert("tags".into(), json!(tags));
        }

        let now = Utc::now().to_rfc3339();
        payload.insert("kind".into(), json!("workflow"));
        payload.insert("text".into(), json!(body));
        payload.insert("summary".into(), json!(summary));
        payload.insert("hash".into(), json!(content_hash("workflow", &format!("{title}\n{body}"))));
        payload.insert("entities".into(), json!(entities));
        payload.insert("updated_at".into(), json!(now));
        payload.insert("workflow_title".into(), json!(title));
        payload.insert("workflow_trigger".into(), json!(trigger));
        payload.insert("workflow_steps".into(), json!(steps));
        payload.insert("workflow_observations".into(), json!(observations));
        payload.insert("workflow_avoid".into(), json!(avoid));
        payload.insert("workflow_revision".into(), json!(revision));
        payload.insert("workflow_steps_count".into(), json!(steps.len()));
        payload.insert("workflow_runs".into(), json!(runs));
        if let Some(change) = last_change {
            payload.insert("workflow_last_change".into(), json!(change));
        }

        // The vector represents WHEN the workflow applies, not what its body says: title +
        // trigger + step titles. The body (steps with checks, observations, avoid) stays in the
        // payload and is only served on demand, so 1000 workflows cost ~3 short headers per recall.
        let descriptor = workflow_descriptor(&title, &trigger, &steps);
        let vector = self
            .embedder
            .embed_one(&descriptor, EmbedKind::Document)
            .await?;

        self.backend
            .upsert(&self.cfg.collection, &req.id, vector, payload)
            .await?;
        self.registry.lock().await.add_for_kind(Some("workflow"), &entities);
        self.invalidate_caches().await;

        Ok(Some(WorkflowSaveResult {
            id: req.id,
            created: false,
            updated_existing: true,
            title,
            revision,
            steps_count: steps.len(),
            previous_steps_count: Some(prev_count),
            related: Vec::new(),
        }))
    }

    /// Store per-step deterministic checks for a workflow (aligned with `workflow_steps`).
    /// Kept separate from the save/optimize request structs so existing callers stay unchanged.
    pub async fn set_workflow_verifies(
        &self,
        id: &str,
        verifies: &[Option<Verify>],
    ) -> anyhow::Result<bool> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        if points.pop().is_none() {
            return Ok(false);
        }
        let mut patch = Map::new();
        patch.insert("workflow_verifies".into(), json!(verifies));
        self.backend
            .set_payload(&self.cfg.collection, id, patch)
            .await?;
        self.invalidate_caches().await;
        Ok(true)
    }

    /// Read the per-step deterministic checks of a workflow (empty when none were declared).
    pub async fn get_workflow_verifies(&self, id: &str) -> anyhow::Result<Vec<Option<Verify>>> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(Vec::new());
        };
        let raw = point
            .payload
            .get("workflow_verifies")
            .cloned()
            .unwrap_or(Value::Null);
        Ok(serde_json::from_value(raw).unwrap_or_default())
    }

    /// Confirm that a workflow served 100% exactly as written.
    ///
    /// This is the ONLY thing a clean run does: it stamps `workflow_verified_rev = revision` and
    /// `workflow_last_verified_at`. It never edits steps, observations, avoid rules or trigger.
    /// Idempotent: confirming twice is a no-op.
    pub async fn confirm_workflow(&self, id: &str) -> anyhow::Result<Option<u64>> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(None);
        };
        let revision = point
            .payload
            .get("workflow_revision")
            .and_then(|v| v.as_u64())
            .unwrap_or(1);
        let mut patch = Map::new();
        patch.insert("workflow_verified_rev".into(), json!(revision));
        patch.insert(
            "workflow_last_verified_at".into(),
            json!(Utc::now().to_rfc3339()),
        );
        self.backend
            .set_payload(&self.cfg.collection, id, patch)
            .await?;
        self.invalidate_caches().await;
        Ok(Some(revision))
    }

    /// Mark a workflow as deprecated so it stops being offered by preflight/find.
    pub async fn deprecate_workflow(&self, id: &str, reason: &str) -> anyhow::Result<bool> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        if points.pop().is_none() {
            return Ok(false);
        }
        let mut patch = Map::new();
        patch.insert("status".into(), json!("deprecated"));
        patch.insert("deprecated".into(), json!(true));
        patch.insert("updated_at".into(), json!(Utc::now().to_rfc3339()));
        if !reason.trim().is_empty() {
            patch.insert("workflow_last_change".into(), json!(reason.trim()));
        }
        self.backend
            .set_payload(&self.cfg.collection, id, patch)
            .await?;
        self.invalidate_caches().await;
        Ok(true)
    }

    /// Legacy execution counter. Kept for API compatibility only: nothing increments it anymore
    /// (usage is confirmed explicitly with `confirm_workflow`).
    pub async fn record_workflow_run(&self, id: &str) -> anyhow::Result<bool> {
        self.ensure_ready().await?;
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[id.to_string()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(false);
        };
        let runs = point
            .payload
            .get("workflow_runs")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            + 1;
        let mut patch = Map::new();
        patch.insert("workflow_runs".into(), json!(runs));
        patch.insert("last_used_at".into(), json!(Utc::now().to_rfc3339()));
        self.backend
            .set_payload(&self.cfg.collection, id, patch)
            .await?;
        Ok(true)
    }

    async fn find_existing_workflow_for_merge(
        &self,
        title: &str,
        trigger: &str,
        steps: &[String],
        scope: &str,
        project: Option<&str>,
    ) -> anyhow::Result<Option<String>> {
        let norm_title = title.trim().to_lowercase();
        let filter = BackendFilter {
            kinds: vec!["workflow".to_string()],
            scope: Some(scope.to_string()),
            project: project.map(str::to_string),
            project_is_empty: project.is_none(),
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let (active, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), 128, None, false)
            .await?;
        for p in &active {
            let existing = p
                .payload
                .get("workflow_title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase();
            if !existing.is_empty() && existing == norm_title {
                return Ok(Some(p.id.clone()));
            }
        }

        let probe = format!("{title}\n{trigger}\n{}", steps.join("\n"));
        let vec = self.embedder.embed_one(&probe, EmbedKind::Document).await?;
        for p in self
            .backend
            .query_points(&self.cfg.collection, &vec, Some(&filter), 3, None)
            .await?
        {
            if p.score >= WORKFLOW_DEDUP_SCORE {
                let existing = p
                    .payload
                    .get("workflow_title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if title_overlap(title, existing) >= 0.60 {
                    return Ok(Some(p.id));
                }
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::test_helpers::MockVectorBackend;
    use crate::embeddings::test_helpers::TestHashEmbedder;
    use kaede_core::config::MemoryConfig;
    use std::sync::Arc;

    #[tokio::test]
    async fn workflow_save_recall_short_prompt_and_optimize_cycle() {
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let mem = KaedeMemory::with_components(cfg, backend, embedder);

        let saved = mem
            .save_workflow(WorkflowSaveRequest {
                title: "Barrido de ofertas laborales y postulación".into(),
                trigger: "Cuando el usuario pide buscar trabajo o revisar ofertas de empleo".into(),
                steps: vec![
                    "1. Verificar sesión del navegador".into(),
                    "2. Consultar portales de empleo".into(),
                    "3. Filtrar vacantes duplicadas".into(),
                    "4. Generar resumen final".into(),
                ],
                observations: vec!["Usar filtro remoto + local".into()],
                avoid: vec!["No abrir portales sin sesión activa".into()],
                entities: vec!["trabajo".into(), "ofertas".into()],
                tags: vec!["empleo".into()],
                scope: "global".into(),
                project: None,
                reason: Some("Initial verified flow".into()),
                source: Some("test".into()),
            })
            .await
            .unwrap();
        assert!(saved.created);
        assert_eq!(saved.steps_count, 4);
        assert_eq!(saved.revision, 1);

        // Short 2-word Spanish prompt must surface the workflow via preflight.
        let pf = mem.preflight("user", "búscame trabajo", None).await;
        assert!(pf.is_some(), "short actionable prompt must match workflow");
        let pf = pf.unwrap();
        assert!(!pf.matched_workflows.is_empty());
        assert_eq!(pf.matched_workflows[0].id, saved.id);
        // Headers only: the recall surfaces title/trigger/steps/rev, never the body.
        assert!(pf.block.contains("Barrido de ofertas laborales"));
        assert!(!pf.block.contains("Consultar portales de empleo"));
        assert_eq!(pf.matched_workflows[0].steps_count, 4);
        assert_eq!(pf.matched_workflows[0].revision, 1);
        assert!(!pf.matched_workflows[0].trigger.is_empty());
        // The body is fetched on demand.
        let full = mem.get_workflow(&saved.id).await.unwrap().unwrap();
        assert!(full.text.contains("Consultar portales de empleo"));

        // Optimize workflow: minimize from 4 -> 3 steps and add an observation + avoid note.
        let opt = mem
            .optimize_workflow(WorkflowOptimizeRequest {
                id: saved.id.clone(),
                title: None,
                trigger: None,
                steps: Some(vec![
                    "Consultar API de portales con filtro local+remoto".into(),
                    "Deduplicar contra postulaciones.db".into(),
                    "Entregar resumen de vacantes nuevas".into(),
                ]),
                add_observations: vec!["Fusionar verificación y consulta ahorra 1 paso".into()],
                add_avoid: vec!["Evitar scraping HTML lento cuando existe API JSON".into()],
                replace_observations: None,
                replace_avoid: None,
                entities: None,
                tags: None,
                reason: Some("Eliminado paso redundante tras API directa".into()),
                increment_runs: true,
            })
            .await
            .unwrap()
            .unwrap();
        assert_eq!(opt.revision, 2);
        assert_eq!(opt.previous_steps_count, Some(4));
        assert_eq!(opt.steps_count, 3);

        // Re-saving same title evolves instead of duplicating.
        let resaved = mem
            .save_workflow(WorkflowSaveRequest {
                title: "Barrido de ofertas laborales y postulación".into(),
                trigger: "Buscar empleo".into(),
                steps: vec![
                    "Consultar API directa".into(),
                    "Deduplicar y resumir".into(),
                ],
                observations: vec!["Paso extra eliminado".into()],
                avoid: vec![],
                entities: vec![],
                tags: vec![],
                scope: "global".into(),
                project: None,
                reason: Some("Minimized further".into()),
                source: None,
            })
            .await
            .unwrap();
        assert!(!resaved.created);
        assert!(resaved.updated_existing);
        assert_eq!(resaved.id, saved.id);
        assert_eq!(resaved.steps_count, 2);
        assert_eq!(resaved.revision, 3);
    }

    #[tokio::test]
    async fn workflow_preflight_surfaces_linked_and_contextual_credentials_without_secrets() {
        let root = std::env::temp_dir().join(format!("kaede-wf-ctx-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let vault = Arc::new(
            crate::vault::CredentialVault::open(&root.join("vault.db"), &root.join("vault.key"))
                .unwrap(),
        );
        let mem = KaedeMemory::with_components(cfg, backend, embedder).with_vault(vault);

        let wf = mem
            .save_workflow(WorkflowSaveRequest {
                title: "Búsqueda de empleo en LinkedIn y GetOnBoard".into(),
                trigger: "Buscar trabajo remoto en portales".into(),
                steps: vec![
                    "Iniciar sesión en LinkedIn Jobs y revisar alertas".into(),
                    "Filtrar vacantes remotas en GetOnBoard".into(),
                ],
                observations: vec![],
                avoid: vec![],
                entities: vec!["linkedin".into(), "empleo".into()],
                tags: vec!["trabajo".into(), "empleo".into()],
                scope: "global".into(),
                project: None,
                reason: None,
                source: None,
            })
            .await
            .unwrap();

        // Save an UNLINKED credential whose service ("linkedin") matches workflow context.
        let unlinked = mem
            .save_credential(crate::vault::CredentialSaveRequest {
                id: None,
                category: Some("trabajo".into()),
                service: "linkedin".into(),
                label: Some("Perfil profesional".into()),
                kind: Some("account".into()),
                username: Some("candidate@example.com".into()),
                secret: "LinkedInSuperSecret!42".into(),
                url: Some("https://www.linkedin.com".into()),
                notes: None,
                tags: vec!["empleo".into()],
                entities: vec![],
                linked_ids: vec![],
            })
            .await
            .unwrap();

        // Unrelated category should stay out of direct results but appear in category hint.
        let _other = mem
            .save_credential(crate::vault::CredentialSaveRequest {
                id: None,
                category: Some("cloud".into()),
                service: "cloudflare".into(),
                label: Some("DNS API".into()),
                kind: Some("api_key".into()),
                username: None,
                secret: "cf-secret-token-xyz".into(),
                url: None,
                notes: None,
                tags: vec!["infra".into()],
                entities: vec![],
                linked_ids: vec![],
            })
            .await
            .unwrap();

        let pf = mem
            .preflight("user", "búscame trabajo", None)
            .await
            .expect("must match workflow on short prompt");
        assert_eq!(pf.matched_workflows[0].id, wf.id);
        assert!(
            pf.linked_credentials.iter().any(|c| c.id == unlinked.id),
            "contextual service credential must surface automatically: {:?}",
            pf.linked_credentials
        );
        assert!(
            !pf.linked_credentials.iter().any(|c| c.service == "cloudflare"),
            "unrelated cloud credential must not bloat job search preflight"
        );
        assert!(!pf.block.contains("LinkedInSuperSecret!42"));
        let hint = pf.vault_tree_hint.unwrap_or_default();
        assert!(hint.contains("cloud (1)") && hint.contains("trabajo (1)"), "{hint}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
