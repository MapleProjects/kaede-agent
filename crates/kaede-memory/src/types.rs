use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DENSE_VECTOR: &str = "dense";
pub const DEFAULT_DENSE_SIZE: usize = 768;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryKind {
    Fact,
    Preference,
    Profile,
    Decision,
    Problem,
    Procedure,
    Workflow,
    Credential,
    Trace,
    Doc,
    Edge,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Preference => "preference",
            Self::Profile => "profile",
            Self::Decision => "decision",
            Self::Problem => "problem",
            Self::Procedure => "procedure",
            Self::Workflow => "workflow",
            Self::Credential => "credential",
            Self::Trace => "trace",
            Self::Doc => "doc",
            Self::Edge => "edge",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_lowercase().as_str() {
            "preference" => Self::Preference,
            "profile" => Self::Profile,
            "decision" => Self::Decision,
            "problem" => Self::Problem,
            "procedure" => Self::Procedure,
            "workflow" => Self::Workflow,
            "credential" => Self::Credential,
            "trace" => Self::Trace,
            "doc" => Self::Doc,
            "edge" => Self::Edge,
            _ => Self::Fact,
        }
    }

    pub fn is_complement(&self) -> bool {
        matches!(self, Self::Procedure | Self::Workflow)
    }

    pub fn is_status(&self) -> bool {
        matches!(
            self,
            Self::Fact | Self::Problem | Self::Trace | Self::Decision
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallRequest {
    pub query: Option<String>,
    pub ids: Option<Vec<String>>,
    pub kinds: Option<Vec<String>>,
    pub scope: Option<String>,
    pub project: Option<String>,
    pub limit: usize,
    pub max_chars: usize,
    pub walk_depth: usize,
    pub include_superseded: bool,
}

impl Default for RecallRequest {
    fn default() -> Self {
        Self {
            query: None,
            ids: None,
            kinds: None,
            scope: None,
            project: None,
            limit: 5,
            max_chars: 3000,
            walk_depth: 0,
            include_superseded: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    pub kind: String,
    pub score: f32,
    pub base: f32,
    pub text: String,
    pub summary: String,
    pub entities: Vec<String>,
    pub payload: serde_json::Map<String, serde_json::Value>,
    pub via: String,
}

impl RecallHit {
    pub fn trigger(&self, limit: usize) -> String {
        let base = if self.summary.trim().is_empty() {
            self.text.as_str()
        } else {
            self.summary.as_str()
        };
        let flat = base.replace('\n', " ");
        let trimmed = flat.trim();
        let chars: Vec<char> = trimmed.chars().collect();
        if chars.len() > limit {
            let mut s: String = chars[..limit.saturating_sub(1)].iter().collect();
            s = s.trim_end().to_string();
            s.push('…');
            s
        } else {
            trimmed.to_string()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteRequest {
    pub kind: String,
    pub text: String,
    pub summary: Option<String>,
    pub scope: String,
    pub project: Option<String>,
    pub tags: Vec<String>,
    pub entities: Vec<String>,
    pub links: Vec<String>,
    pub supersedes_id: Option<String>,
    pub source: Option<String>,
}

/// A memory that already covers the same ground as the one being written.
/// Returned so the caller can decide to supersede it instead of silently
/// accumulating a second, possibly contradictory, version.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteCandidate {
    pub id: String,
    pub kind: String,
    pub score: f32,
    pub summary: String,
    /// True when the candidate was auto-superseded by this write.
    pub superseded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteResult {
    pub id: String,
    pub kind: String,
    pub duplicate: bool,
    pub superseded: Option<String>,
    pub entities: Vec<String>,
    /// Near-duplicates found for this write, best first. Empty when nothing
    /// similar exists. The first entry is the one auto-superseded, if any.
    #[serde(default)]
    pub candidates: Vec<WriteCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateRequest {
    pub point_id: String,
    pub text: Option<String>,
    pub summary: Option<String>,
    pub tags: Option<Vec<String>>,
    pub entities: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteRequest {
    pub point_id: Option<String>,
    pub query: Option<String>,
    pub limit: usize,
    pub score_threshold: Option<f32>,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteHit {
    pub id: String,
    pub score: Option<f32>,
    pub kind: String,
    pub preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryStats {
    pub backend: String,
    pub collection: String,
    pub total_points: usize,
    pub entities_count: usize,
    pub cache_entries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendPoint {
    pub id: String,
    pub score: f32,
    pub payload: serde_json::Map<String, serde_json::Value>,
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Default)]
pub struct BackendFilter {
    pub kinds: Vec<String>,
    pub scope: Option<String>,
    pub project: Option<String>,
    pub project_is_empty: bool,
    pub status: Option<String>,
    pub entities: Vec<String>,
    pub must_not_superseded: bool,
    pub must_not_deprecated: bool,
    pub text_should_any: Vec<String>,
    pub extra: HashMap<String, serde_json::Value>,
}

/// Matched workflow or procedure returned by preflight or `find_workflows`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowMatch {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub score: f32,
    pub steps_count: usize,
    pub revision: u64,
    pub runs: u64,
    pub text: String,
}

/// Request to create (or merge into an existing matching) reusable workflow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowSaveRequest {
    pub title: String,
    pub trigger: String,
    pub steps: Vec<String>,
    pub observations: Vec<String>,
    pub avoid: Vec<String>,
    pub entities: Vec<String>,
    pub tags: Vec<String>,
    pub scope: String,
    pub project: Option<String>,
    pub reason: Option<String>,
    pub source: Option<String>,
}

/// Request to evolve an existing workflow: shorten steps, record pitfalls, or add shortcuts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowOptimizeRequest {
    pub id: String,
    pub title: Option<String>,
    pub trigger: Option<String>,
    pub steps: Option<Vec<String>>,
    pub add_observations: Vec<String>,
    pub add_avoid: Vec<String>,
    pub replace_observations: Option<Vec<String>>,
    pub replace_avoid: Option<Vec<String>>,
    pub entities: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
    pub reason: Option<String>,
    pub increment_runs: bool,
}

/// Outcome of saving or optimizing a workflow inside Kaede Memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowSaveResult {
    pub id: String,
    pub created: bool,
    pub updated_existing: bool,
    pub title: String,
    pub revision: u64,
    pub steps_count: usize,
    pub previous_steps_count: Option<usize>,
    pub related: Vec<WriteCandidate>,
}
