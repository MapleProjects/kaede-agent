use crate::backend::{QdrantBackend, VectorBackend};
use crate::embeddings::{EmbedKind, Embedder, build_embedder};
use crate::entities::{
    BONUS_FLOOR, DEFAULT_MAX_ENTITY_SHARE, EntityRegistry, entity_bonus, extract_identifiers,
    merge_entities, normalize_entity,
};
use crate::ids::{content_hash, point_id_for};
use crate::types::{
    BackendFilter, BackendPoint, DeleteHit, DeleteRequest, MemoryKind, MemoryStats, RecallHit,
    RecallRequest, UpdateRequest, WorkflowMatch, WriteCandidate, WriteRequest, WriteResult,
};
use crate::vault::{CredentialSummary, CredentialVault};
use crate::workflow::workflow_match_from_hit;
use anyhow::bail;
use chrono::Utc;
use kaede_core::config::MemoryConfig;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

const FULL_TEXT_MIN_SCORE: f32 = 0.30;
const MIN_HIT_SCORE: f32 = 0.20;
const SECOND_MIN_BASE: f32 = 0.30;
const DUAL_TIGHT: f32 = 0.015;
const DUAL_MARGIN: f32 = 0.047;
const DUAL_MIN_SECOND: f32 = 0.33;
const BODY_DUAL: usize = 450;
const BODY_SINGLE_RATIO: f32 = 0.6;
const EXACT_BONUS: f32 = 0.08;
const ENTITY_SLOT_MIN_BASE: f32 = 0.33;
const SWAP_GAP: f32 = 0.12;
const SWAP_TIE: f32 = 0.01;
/// Score required to *retire* an existing memory automatically. Destructive,
/// so it stays high.
const SUPERSEDE_THRESHOLD: f32 = 0.92;
/// Score required to merely *report* a related memory back to the caller.
/// Non-destructive, so it can be lower: the caller decides what to do.
const CANDIDATE_THRESHOLD: f32 = 0.85;
const COMPACT_THRESHOLD: f32 = 0.88;
/// Kinds eligible for automatic supersede on write. `procedure` is deliberately
/// excluded: procedures are complements, several can legitimately coexist.
const SUPERSEDE_KINDS: [&str; 3] = ["fact", "problem", "decision"];
/// Entity-set overlap (Jaccard) required to consider two memories the same
/// subject. Exact equality was too strict: memories about the same thing often
/// carry slightly different entity lists, so they never got compared at all.
const SUPERSEDE_ENTITY_JACCARD: f32 = 0.60;
/// Title-token overlap (Jaccard) required by the offline compactor. Tuned
/// against a hand-labelled sample: 0.70 keeps precision at 100%.
const COMPACT_TITLE_JACCARD: f32 = 0.70;
/// Titles shorter than this are too generic (e.g. "Audio Mixer") to prove
/// two memories are the same subject, so they are never auto-merged.
const COMPACT_MIN_TITLE_TOKENS: usize = 5;
/// How many near-duplicates to report back on write.
const CANDIDATE_LIMIT: usize = 3;
const PREFLIGHT_SCORE_NO_ENTITY: f32 = 0.40;
const PREFLIGHT_SCORE_ENTITY: f32 = 0.37;
const PREFLIGHT_BASE_ENTITY: f32 = 0.33;
/// Strong semantic score required to surface a workflow without lexical entity/keyword overlap.
const WORKFLOW_PREFLIGHT_MIN_SCORE_NO_ENTITY: f32 = 0.44;
/// Minimum semantic score when the query already shares an entity, tag, or title/trigger keyword.
const WORKFLOW_PREFLIGHT_MIN_SCORE_WITH_MATCH: f32 = 0.34;
const CACHE_TTL_SECS: u64 = 900;
const CACHE_MAX_ENTRIES: usize = 256;

const FILE_EXTS: &str = "py|pyi|rs|dart|yaml|yml|json|jsonc|md|sh|bash|zsh|toml|ini|cfg|conf|txt|js|mjs|cjs|ts|tsx|jsx|go|java|kt|kts|c|h|cc|cpp|hpp|cs|rb|php|swift|sql|html|css|scss|xml|csv|log|db|sqlite|ipynb|service|desktop|lock|gradle|env|proto|tf|nix|vim|lua|pl|jl|ex|exs|erl|hs|ml|clj|scala|vue|svelte";

static EXACT_PATH_OR_FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)(?:~|\.\.?|)/[\w.@+-]{{2,}}(?:/[\w.@+-]+)*|\b[\w-]+\.(?:{})\b|\b[0-9a-f]{{7,64}}\b",
        FILE_EXTS
    ))
    .unwrap()
});

// --- Guards used by the offline compactor -----------------------------------
// Each guard answers "are these two memories really the same subject, or just
// lexically similar?". Without them the compactor merged distinct releases,
// distinct ports and distinct hardware revisions.

/// Semantic versions like `2.66`, `v1.0.11`, `1.20.1`.
static GUARD_VERSION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bv?\d+\.\d+(?:\.\d+)*\b").unwrap());
/// `port 8080`
static GUARD_PORT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bport\s+(\d{2,5})\b").unwrap());
/// `07/12/2026`
static GUARD_DATE_SLASH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b").unwrap());
/// `2026-11-03`
static GUARD_DATE_ISO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{4}-\d{2}-\d{2}\b").unwrap());
/// `129.213.203.181`
static GUARD_IP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b").unwrap());
/// Git commit shas.
static GUARD_SHA: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[0-9a-f]{7,40}\b").unwrap());
/// `Relation: A --[rel]--> B`
static GUARD_RELATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)Relation:\s*(\S+)\s*--\[([^\]]*)\]-->\s*(\S+)").unwrap()
});
/// Explicit undo language.
static GUARD_REVERT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(revert|reversi[oó]n|deshaciendo|deshacer|rollback)\w*").unwrap()
});
/// Explicit apply language.
static GUARD_APPLY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(activad|habilitad|instalad|configurad|migrad|migraci[oó]n|subid|aumentad)\w*",
    )
    .unwrap()
});

/// The subject of a memory: its summary up to the first strong separator, but
/// only when that prefix is long enough to be meaningful. A short prefix like
/// `FIX APLICADO` is a label, not a subject, so the whole line is used instead.
fn memory_title(summary: &str, text: &str) -> String {
    let raw = if summary.trim().is_empty() {
        text
    } else {
        summary
    };
    let flat = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    for sep in [":", " - ", " — "] {
        if let Some(i) = flat.find(sep)
            && i > 10
            && i < 160
        {
            let head = &flat[..i];
            if head.split_whitespace().count() >= 4 {
                return head.trim().to_string();
            }
        }
    }
    flat.chars().take(160).collect::<String>().trim().to_string()
}

fn title_tokens(title: &str) -> HashSet<String> {
    title
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    inter / union
}

/// Numbers that identify the *subject* of a memory (version, port, date, IP).
/// Two memories whose subjects carry different values are different instances,
/// not duplicates: `Release v2.0.2` vs `Release v2.0.1`.
fn subject_numbers(title: &str) -> [HashSet<String>; 4] {
    let grab = |re: &Regex| -> HashSet<String> {
        re.find_iter(title).map(|m| m.as_str().to_string()).collect()
    };
    let mut dates = grab(&GUARD_DATE_SLASH);
    dates.extend(grab(&GUARD_DATE_ISO));
    [grab(&GUARD_VERSION), grab(&GUARD_PORT), dates, grab(&GUARD_IP)]
}

/// Whether `a` is the more current of the two memories.
///
/// `created_at` is the fallback, but it is not trustworthy on its own: bulk
/// imports stamp many rows with the same timestamp, and the row order then
/// decides arbitrarily. Equal timestamps fall back to body length, so the more
/// complete record is the one that survives.
fn a_is_newer(order: MergeOrder, ci: &str, cj: &str, len_i: usize, len_j: usize) -> bool {
    match order {
        MergeOrder::ANewer => true,
        MergeOrder::BNewer => false,
        MergeOrder::ByTimestamp => {
            if ci == cj {
                len_i >= len_j
            } else {
                ci > cj
            }
        }
    }
}

/// Commit-like tokens in `text`. `GUARD_SHA` alone also matches long runs of
/// digits, which are usually phone numbers or IDs, so require at least one
/// letter a-f: a real abbreviated commit almost always has one.
fn commit_shas(text: &str) -> HashSet<String> {
    GUARD_SHA
        .find_iter(text)
        .map(|m| m.as_str())
        .filter(|s| s.bytes().any(|b| b.is_ascii_alphabetic()))
        .map(str::to_string)
        .collect()
}

fn relation_of(text: &str) -> Option<(String, String, String)> {
    GUARD_RELATION.captures(text).map(|c| {
        (
            c[1].to_lowercase(),
            c[2].to_lowercase(),
            c[3].to_lowercase(),
        )
    })
}

/// Which of two memories describes the more current state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeOrder {
    /// `a` describes the newer state.
    ANewer,
    /// `b` describes the newer state.
    BNewer,
    /// No semantic signal; fall back to `created_at`.
    ByTimestamp,
}

fn identifier_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for m in EXACT_PATH_OR_FILE.find_iter(query) {
        let s = m.as_str().trim();
        if s.is_empty() {
            continue;
        }
        // Only treat hex strings as digests when they contain at least one ASCII digit.
        let all_hex = s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit());
        if all_hex && !s.bytes().any(|b| b.is_ascii_digit()) && !s.contains('.') && !s.contains('/') {
            continue;
        }
        if !terms.iter().any(|t| t == s) {
            terms.push(s.to_string());
            if terms.len() == 5 {
                break;
            }
        }
    }
    terms
}

#[derive(Debug, Clone)]
pub struct PreflightOutput {
    pub block: String,
    pub top_score: f32,
    pub top_base: f32,
    pub entities: Vec<String>,
    pub matched_workflows: Vec<WorkflowMatch>,
    pub linked_credentials: Vec<CredentialSummary>,
    pub vault_tree_hint: Option<String>,
    /// Rules that apply to this turn: the ones belonging to the workflows in
    /// play. There are no global rules, so this is empty unless a workflow is
    /// active.
    pub rules: Vec<crate::rules::Rule>,
}

fn is_trivial_greeting_or_ack(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() || tokens.len() > 3 {
        return false;
    }
    const TRIVIAL: &[&str] = &[
        "ok", "okay", "si", "sí", "no", "yes", "hola", "hello", "hi", "hey", "gracias", "thanks",
        "dale", "listo", "perfecto", "entendido", "buenos", "buenas", "vale", "bien", "cool",
        "nice", "sure", "yep", "nope", "claro", "genial",
    ];
    let first_trivial = TRIVIAL.contains(&tokens[0]);
    first_trivial && !text.bytes().any(|b| b == b'/' || b.is_ascii_digit())
}

struct CachedPreflight {
    inserted: Instant,
    output: Option<PreflightOutput>,
}

pub(crate) struct PreflightCache {
    order: VecDeque<String>,
    entries: HashMap<String, CachedPreflight>,
}

impl PreflightCache {
    fn new() -> Self {
        Self {
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, key: &str) -> Option<Option<PreflightOutput>> {
        let entry = self.entries.get(key)?;
        if entry.inserted.elapsed() > Duration::from_secs(CACHE_TTL_SECS) {
            self.entries.remove(key);
            return None;
        }
        Some(entry.output.clone())
    }

    fn put(&mut self, key: String, output: Option<PreflightOutput>) {
        if !self.entries.contains_key(&key) {
            if self.order.len() >= CACHE_MAX_ENTRIES
                && let Some(oldest) = self.order.pop_front()
            {
                self.entries.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(
            key,
            CachedPreflight {
                inserted: Instant::now(),
                output,
            },
        );
    }

    pub(crate) fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

/// Embedded Memory OS service built directly into Kaede Agent.
pub struct KaedeMemory {
    pub(crate) cfg: MemoryConfig,
    pub(crate) backend: Arc<dyn VectorBackend>,
    pub(crate) embedder: Arc<dyn Embedder>,
    pub(crate) registry: Arc<Mutex<EntityRegistry>>,
    ready: Arc<Mutex<bool>>,
    pub(crate) cache: Arc<Mutex<PreflightCache>>,
    http: reqwest::Client,
    pub(crate) vault: Option<Arc<CredentialVault>>,
}

impl KaedeMemory {
    pub fn open(
        cfg: MemoryConfig,
        qdrant_api_key: String,
        embed_api_key: String,
    ) -> anyhow::Result<Self> {
        let backend_norm = cfg.backend.trim().to_ascii_lowercase();
        if !backend_norm.is_empty() && backend_norm != "qdrant" {
            bail!(
                "unsupported memory.backend '{}' : Kaede Memory uses unified Qdrant ('qdrant')",
                cfg.backend
            );
        }
        let backend: Arc<dyn VectorBackend> =
            Arc::new(QdrantBackend::new(cfg.qdrant_url.clone(), qdrant_api_key));
        let embedder: Arc<dyn Embedder> = Arc::from(build_embedder(&cfg, embed_api_key)?);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(600))
            .build()?;

        Ok(Self {
            cfg,
            backend,
            embedder,
            registry: Arc::new(Mutex::new(EntityRegistry::new())),
            ready: Arc::new(Mutex::new(false)),
            cache: Arc::new(Mutex::new(PreflightCache::new())),
            http,
            vault: None,
        })
    }

    pub fn open_with_vault(
        cfg: MemoryConfig,
        vault_db_path: &Path,
        vault_key_path: &Path,
        qdrant_api_key: String,
        embed_api_key: String,
    ) -> anyhow::Result<Self> {
        let mut mem = Self::open(cfg, qdrant_api_key, embed_api_key)?;
        let vault = CredentialVault::open(vault_db_path, vault_key_path)?;
        mem.vault = Some(Arc::new(vault));
        Ok(mem)
    }

    pub fn open_with_embedder(
        cfg: MemoryConfig,
        qdrant_api_key: String,
        embedder: Arc<dyn Embedder>,
    ) -> anyhow::Result<Self> {
        let backend_norm = cfg.backend.trim().to_ascii_lowercase();
        if !backend_norm.is_empty() && backend_norm != "qdrant" {
            bail!(
                "unsupported memory.backend '{}' : Kaede Memory uses unified Qdrant ('qdrant')",
                cfg.backend
            );
        }
        let backend: Arc<dyn VectorBackend> =
            Arc::new(QdrantBackend::new(cfg.qdrant_url.clone(), qdrant_api_key));
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(600))
            .build()?;

        Ok(Self {
            cfg,
            backend,
            embedder,
            registry: Arc::new(Mutex::new(EntityRegistry::new())),
            ready: Arc::new(Mutex::new(false)),
            cache: Arc::new(Mutex::new(PreflightCache::new())),
            http,
            vault: None,
        })
    }

    pub fn with_vault(mut self, vault: Arc<CredentialVault>) -> Self {
        self.vault = Some(vault);
        self
    }

    /// Construct with explicit trait backends (used by unit and integration tests).
    pub fn with_components(
        cfg: MemoryConfig,
        backend: Arc<dyn VectorBackend>,
        embedder: Arc<dyn Embedder>,
    ) -> Self {
        Self {
            cfg,
            backend,
            embedder,
            registry: Arc::new(Mutex::new(EntityRegistry::new())),
            ready: Arc::new(Mutex::new(false)),
            cache: Arc::new(Mutex::new(PreflightCache::new())),
            http: reqwest::Client::new(),
            vault: None,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.backend_name()
    }

    pub async fn ensure_ready(&self) -> anyhow::Result<()> {
        let mut ready = self.ready.lock().await;
        if *ready {
            return Ok(());
        }
        self.backend
            .ensure_collection(&self.cfg.collection, self.cfg.embed_dim)
            .await?;
        self.reload_registry().await?;
        // Best-effort: per-kind entity buckets so kind-scoped recalls only match entities that
        // exist in those kinds. Failure here must not block startup.
        let _ = self.reload_registry_by_kind().await;
        *ready = true;
        Ok(())
    }

    pub async fn reload_registry(&self) -> anyhow::Result<usize> {
        let total = self.backend.count_points(&self.cfg.collection).await.unwrap_or(0);
        let ceiling = if total > 0 {
            Some((total as f32 * DEFAULT_MAX_ENTITY_SHARE) as usize)
        } else {
            None
        };
        let facets = self
            .backend
            .facet_entities(&self.cfg.collection, 20_000)
            .await
            .unwrap_or_default();
        let filtered: Vec<String> = facets
            .into_iter()
            .filter(|(_, cnt)| ceiling.is_none_or(|c| *cnt <= c))
            .map(|(val, _)| val)
            .collect();

        let mut reg = self.registry.lock().await;
        reg.clear();
        reg.add(&filtered);
        Ok(reg.len())
    }

    /// Populate the per-kind entity buckets so kind-scoped recalls only match entities that exist
    /// in those kinds. Runs once at startup (paginated scroll, payload only).
    pub async fn reload_registry_by_kind(&self) -> anyhow::Result<usize> {
        let mut offset: Option<Value> = None;
        let mut buckets: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        loop {
            let (points, next) = self
                .backend
                .scroll(&self.cfg.collection, None, 256, offset.clone(), false)
                .await?;
            if points.is_empty() {
                break;
            }
            for p in points {
                let kind = p
                    .payload
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if kind.is_empty() {
                    continue;
                }
                let ents: Vec<String> = p
                    .payload
                    .get("entities")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                if !ents.is_empty() {
                    buckets.entry(kind).or_default().extend(ents);
                }
            }
            match next {
                Some(n) => offset = Some(n),
                None => break,
            }
        }
        let mut reg = self.registry.lock().await;
        for (kind, ents) in buckets {
            reg.add_for_kind(Some(&kind), &ents);
        }
        Ok(reg.len())
    }

    pub async fn stats(&self) -> anyhow::Result<MemoryStats> {
        self.ensure_ready().await?;
        let total_points = self.backend.count_points(&self.cfg.collection).await?;
        let entities_count = self.registry.lock().await.len();
        let cache_entries = self.cache.lock().await.entries.len();
        Ok(MemoryStats {
            backend: self.backend.backend_name().to_string(),
            collection: self.cfg.collection.clone(),
            total_points,
            entities_count,
            cache_entries,
        })
    }

    /// Pre-turn deterministic preflight with O(1) density guard, workflow matching, and TTL cache.
    ///
    /// `project` scopes the standing rules: a rule belonging to another project
    /// is never injected. `None` means the session is not inside a project, so
    /// only global rules apply.
    pub async fn preflight(
        &self,
        last_role: &str,
        user_message: &str,
        project: Option<&str>,
    ) -> Option<PreflightOutput> {
        self.preflight_with_workflows(last_role, user_message, project, &[])
            .await
    }

    /// Preflight with the workflows currently in play.
    ///
    /// `active_workflows` are the workflow ids applied this turn (or still
    /// bound to the checklist). Only the rules belonging to those workflows are
    /// injected — there are no global rules, so with no active workflow the
    /// rules block is empty and costs nothing.
    pub async fn preflight_with_workflows(
        &self,
        last_role: &str,
        user_message: &str,
        project: Option<&str>,
        active_workflows: &[String],
    ) -> Option<PreflightOutput> {
        if !self.cfg.enabled || !self.cfg.preflight_enabled {
            return None;
        }
        if last_role != "user" {
            return None;
        }
        let text_raw = user_message.trim();
        // Normalize embedded/standalone RFC 8259 JSON before entity matching,
        // embedding, and cache keying so pretty and compact JSON prompts share
        // the exact same PreflightCache entry, retrieved hits, and ResponseCache key.
        let text_norm = kaede_core::json_minify::minify_json_in_text(text_raw);
        let text = text_norm.as_ref();
        // Standing rules are injected even for a trivial prompt: they are rules
        // the user said must ALWAYS hold, so they cannot depend on the prompt
        // resembling them. Everything else still short-circuits.
        // Rules: only the ones belonging to the workflows in play. There are no
        // global rules, so with no active workflow this is empty and costs
        // nothing.
        let rules = self
            .active_rules(project, active_workflows, text, crate::rules::RULES_LIMIT)
            .await
            .unwrap_or_default();
        if text.chars().count() < 6 || is_trivial_greeting_or_ack(text) {
            return if rules.is_empty() {
                None
            } else {
                Some(PreflightOutput {
                    block: String::new(),
                    top_score: 0.0,
                    top_base: 0.0,
                    entities: Vec::new(),
                    matched_workflows: Vec::new(),
                    linked_credentials: Vec::new(),
                    vault_tree_hint: None,
                    rules,
                })
            };
        }
        let tokens_count = text.split_whitespace().count();
        let structural = extract_identifiers(text);
        let has_path_or_digit = text.bytes().any(|b| b == b'/' || b.is_ascii_digit());
        let short_actionable =
            text.chars().count() < 25 && tokens_count < 5 && structural.is_empty() && !has_path_or_digit;

        let standing_key: String = rules
            .iter()
            .map(|r| r.id.clone())
            .collect::<Vec<_>>()
            .join(",");
        let cache_key = format!(
            "{}:{}:{}:{}:{}",
            self.cfg.preflight_limit,
            self.cfg.preflight_max_chars,
            if short_actionable { "wf" } else { "full" },
            standing_key,
            text
        );
        if let Some(cached) = self.cache.lock().await.get(&cache_key) {
            return cached;
        }

        let matched_entities = self
            .registry
            .lock()
            .await
            .match_query_for_kinds(text, Some(&["workflow".to_string(), "procedure".to_string()]));
        let wf_req = RecallRequest {
            query: Some(text.to_string()),
            kinds: Some(vec!["workflow".to_string(), "procedure".to_string()]),
            limit: 2,
            max_chars: self.cfg.preflight_max_chars,
            ..Default::default()
        };
        let wf_hits_raw = self
            .recall_with_hits(&wf_req)
            .await
            .map(|(h, _)| h)
            .unwrap_or_default();
        let wf_hits: Vec<RecallHit> = wf_hits_raw
            .into_iter()
            .filter(|h| workflow_preflight_passes(text, &matched_entities, h))
            .collect();

        let mut merged_hits: Vec<RecallHit> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        for h in &wf_hits {
            if seen_ids.insert(h.id.clone()) {
                merged_hits.push(h.clone());
            }
        }

        let mut general_passed = false;
        if !short_actionable {
            let req = RecallRequest {
                query: Some(text.to_string()),
                limit: self.cfg.preflight_limit,
                max_chars: self.cfg.preflight_max_chars,
                ..Default::default()
            };
            if let Ok((hits, _)) = self.recall_with_hits(&req).await {
                if let Some(top) = hits.first() {
                    general_passed = if !matched_entities.is_empty() {
                        top.score >= PREFLIGHT_SCORE_ENTITY && top.base >= PREFLIGHT_BASE_ENTITY
                    } else {
                        top.score >= PREFLIGHT_SCORE_NO_ENTITY
                    };
                }
                if general_passed {
                    for h in hits {
                        if seen_ids.insert(h.id.clone()) {
                            merged_hits.push(h);
                        }
                    }
                }
            }
        }

        let passes = !wf_hits.is_empty() || general_passed;
        let output = if passes && !merged_hits.is_empty() {
            merged_hits.truncate(self.cfg.preflight_limit.max(2));
            merged_hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            // Preflight is injected automatically on every turn, so keep ALL memory
            // kinds header-only (matching the workflow lazy-fetch model). Full bodies
            // are fetched on demand via `memory_recall(ids="...")` or `workflow(action="get", id="...")`.
            let block = Self::render_headers(&merged_hits, self.cfg.preflight_max_chars);
            let matched_workflows: Vec<WorkflowMatch> = merged_hits
                .iter()
                .filter(|h| h.kind == "workflow" || h.kind == "procedure")
                .map(workflow_match_from_hit)
                .collect();
            let hit_ids: Vec<String> = merged_hits.iter().map(|h| h.id.clone()).collect();
            let mut ctx_parts = vec![text.to_string()];
            let mut ctx_tags: Vec<String> = Vec::new();
            for h in &merged_hits {
                ctx_parts.push(h.summary.clone());
                if let Some(arr) = h.payload.get("tags").and_then(|v| v.as_array()) {
                    for t in arr {
                        if let Some(s) = t.as_str() {
                            ctx_tags.push(s.to_string());
                        }
                    }
                }
                ctx_tags.extend(h.entities.iter().cloned());
            }
            let ctx_blob = ctx_parts.join("\n");
            let linked_credentials =
                self.contextual_credentials_for_hits(&hit_ids, &ctx_blob, &ctx_tags, 5);
            let vault_tree_hint = self.vault_category_summary();
            let top = merged_hits.first();
            let top_score = top.map_or(0.0, |h| h.score);
            let top_base = top.map_or(0.0, |h| h.base);
            if block.is_empty() {
                None
            } else {
                Some(PreflightOutput {
                    block,
                    top_score,
                    top_base,
                    entities: matched_entities,
                    matched_workflows,
                    linked_credentials,
                    vault_tree_hint,
                    rules,
                })
            }
        } else if !rules.is_empty() {
            // No similarity match, but there are rules for the workflows in
            // play: they still have to reach the model.
            Some(PreflightOutput {
                block: String::new(),
                top_score: 0.0,
                top_base: 0.0,
                entities: matched_entities,
                matched_workflows: Vec::new(),
                linked_credentials: Vec::new(),
                vault_tree_hint: self.vault_category_summary(),
                rules,
            })
        } else {
            None
        };
        self.cache.lock().await.put(cache_key, output.clone());
        output
    }

    pub async fn recall(&self, req: &RecallRequest) -> anyhow::Result<String> {
        let (hits, block) = self.recall_with_hits(req).await?;
        if hits.is_empty() {
            return Ok(if req.ids.is_some() {
                "No memory with those ids.".to_string()
            } else {
                "No relevant memories.".to_string()
            });
        }
        Ok(block)
    }

    pub async fn recall_with_hits(
        &self,
        req: &RecallRequest,
    ) -> anyhow::Result<(Vec<RecallHit>, String)> {
        self.ensure_ready().await?;
        let max_chars = req.max_chars.max(500);
        if let Some(ref ids) = req.ids
            && !ids.is_empty()
        {
            let points = self.backend.retrieve(&self.cfg.collection, ids).await?;
            let mut hits: Vec<RecallHit> = points
                .into_iter()
                .filter(|p| !Self::is_dead(&p.payload))
                .map(|p| Self::to_hit(p, "id"))
                .collect();
            for h in &mut hits {
                h.score = 1.0;
                h.base = 1.0;
            }
            let block = Self::render_with_mode(&hits, max_chars, true);
            return Ok((hits, block));
        }

        let Some(ref query_raw) = req.query else {
            return Ok((Vec::new(), String::new()));
        };
        let query_trimmed = query_raw.trim();
        if query_trimmed.is_empty() {
            return Ok((Vec::new(), String::new()));
        }
        let query_norm = kaede_core::json_minify::minify_json_in_text(query_trimmed);
        let query = query_norm.as_ref();

        let query_entities = self
            .registry
            .lock()
            .await
            .match_query_for_kinds(query, req.kinds.as_deref());
        let dense_vec = self.embedder.embed_one(query, EmbedKind::Query).await?;
        let limit = req.limit.max(1);

        let global_filter = BackendFilter {
            kinds: req.kinds.clone().unwrap_or_default(),
            scope: req.scope.clone(),
            project: req.project.clone(),
            status: Some("active".to_string()),
            must_not_superseded: !req.include_superseded,
            must_not_deprecated: true,
            ..Default::default()
        };

        let mut hits = Vec::new();
        let mut seen = HashSet::new();
        for p in self
            .backend
            .query_points(
                &self.cfg.collection,
                &dense_vec,
                Some(&global_filter),
                (limit * 5).max(30),
                None,
            )
            .await?
        {
            let hit = Self::to_hit(p, "search");
            seen.insert(hit.id.clone());
            hits.push(hit);
        }

        if !query_entities.is_empty() {
            let mut ent_filter = global_filter.clone();
            ent_filter.entities = query_entities.clone();
            for p in self
                .backend
                .query_points(
                    &self.cfg.collection,
                    &dense_vec,
                    Some(&ent_filter),
                    (limit * 3).max(15),
                    None,
                )
                .await?
            {
                let hit = Self::to_hit(p, "entity");
                if seen.insert(hit.id.clone()) {
                    hits.push(hit);
                }
            }
        }

        let exact_terms = identifier_terms(query);
        if !exact_terms.is_empty() {
            let mut exact_filter = global_filter.clone();
            exact_filter.text_should_any = exact_terms;
            for p in self
                .backend
                .query_points(
                    &self.cfg.collection,
                    &dense_vec,
                    Some(&exact_filter),
                    3,
                    None,
                )
                .await?
            {
                let mut hit = Self::to_hit(p, "exact");
                hit.score = (hit.base + EXACT_BONUS).min(1.0);
                if seen.insert(hit.id.clone()) {
                    hits.push(hit);
                }
            }
        }

        for hit in &mut hits {
            if !query_entities.is_empty() && hit.base >= BONUS_FLOOR {
                hit.score += entity_bonus(&query_entities, &hit.entities);
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.retain(|h| h.score >= MIN_HIT_SCORE);
        hits = Self::order_slots(hits, &query_entities, limit);

        let walk_depth = req.walk_depth.min(2);
        if walk_depth > 0 && !hits.is_empty() {
            let start_ids: Vec<String> = hits.iter().take(2).map(|h| h.id.clone()).collect();
            let existing: HashSet<String> = hits.iter().map(|h| h.id.clone()).collect();
            for p in self
                .expand_graph(&start_ids, walk_depth, req.kinds.as_deref())
                .await?
            {
                if !existing.contains(&p.id) {
                    hits.push(Self::to_hit(p, "graph"));
                }
            }
        }

        let _ = self.touch_hits(&hits).await;
        let block = Self::render(&hits, max_chars);
        Ok((hits, block))
    }

    pub async fn write_node(&self, req: WriteRequest) -> anyhow::Result<WriteResult> {
        self.ensure_ready().await?;
        let text = req.text.trim();
        if text.is_empty() {
            bail!("Memory text cannot be empty");
        }
        let kind = MemoryKind::parse(&req.kind).as_str().to_string();
        let scope = if req.scope.trim().is_empty() {
            "global".to_string()
        } else {
            req.scope.trim().to_string()
        };
        let digest = content_hash(&kind, text);

        if let Some(existing_id) = self
            .find_active_by_hash(&kind, &digest, &scope, req.project.as_deref())
            .await?
        {
            return Ok(WriteResult {
                id: existing_id,
                kind,
                duplicate: true,
                superseded: None,
                entities: Vec::new(),
                candidates: Vec::new(),
            });
        }

        let point_id = point_id_for(&[
            "memory",
            &kind,
            &digest,
            &scope,
            req.project.as_deref().unwrap_or(""),
        ]);
        let now = Utc::now().to_rfc3339();
        let summary = req
            .summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| text.chars().take(280).collect());

        let extracted = extract_identifiers(&format!("{text} {summary}"));
        let entities = merge_entities(&req.entities, &extracted);

        let mut payload = Map::new();
        payload.insert("kind".into(), json!(kind));
        payload.insert("text".into(), json!(text));
        payload.insert("summary".into(), json!(summary));
        payload.insert("scope".into(), json!(scope));
        payload.insert("status".into(), json!("active"));
        payload.insert("confidence".into(), json!(1.0));
        payload.insert("hash".into(), json!(digest));
        payload.insert("created_at".into(), json!(now));
        payload.insert("updated_at".into(), json!(now));
        payload.insert("valid_from".into(), json!(now));
        payload.insert("tags".into(), json!(req.tags));
        payload.insert("entities".into(), json!(entities));
        payload.insert("edges".into(), json!([]));
        payload.insert("backlinks".into(), json!([]));
        payload.insert("deprecated".into(), json!(false));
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

        let body_head: String = text.chars().take(1200).collect();
        let embed_input = format!("{summary}\n{body_head}");
        let vector = self
            .embedder
            .embed_one(&embed_input, EmbedKind::Document)
            .await?;

        // Look for memories that already cover this ground. They are always
        // reported back so the caller can see what it is about to shadow; they
        // are only auto-superseded for kinds where a newer statement genuinely
        // replaces the older one.
        let mut candidates = self
            .find_candidates(&vector, &kind, &entities, &scope, req.project.as_deref())
            .await?;

        let mut supersedes_id = req.supersedes_id.clone();
        if supersedes_id.is_none() && SUPERSEDE_KINDS.contains(&kind.as_str()) {
            // Only retire on a strong match; weaker ones are reported instead.
            supersedes_id = candidates
                .first()
                .filter(|c| c.score >= SUPERSEDE_THRESHOLD)
                .map(|c| c.id.clone());
        }

        self.backend
            .upsert(&self.cfg.collection, &point_id, vector, payload)
            .await?;

        if let Some(ref old_id) = supersedes_id {
            let _ = self.supersede(old_id, &point_id).await;
            for c in candidates.iter_mut() {
                if &c.id == old_id {
                    c.superseded = true;
                }
            }
        }
        for spec in &req.links {
            if let Some((rel, to_id)) = spec.split_once(':') {
                let r = rel.trim();
                let t = to_id.trim();
                if !r.is_empty() && !t.is_empty() {
                    let _ = self.link(&point_id, r, t).await;
                }
            }
        }

        self.registry.lock().await.add_for_kind(Some(&kind), &entities);
        self.invalidate_caches().await;

        Ok(WriteResult {
            id: point_id,
            kind,
            duplicate: false,
            superseded: supersedes_id,
            entities,
            candidates,
        })
    }

    pub async fn update_node(&self, req: UpdateRequest) -> anyhow::Result<Option<String>> {
        self.ensure_ready().await?;
        if req.text.is_none()
            && req.summary.is_none()
            && req.tags.is_none()
            && req.entities.is_none()
        {
            bail!("Provide at least one of text, summary, tags or entities");
        }
        let mut points = self
            .backend
            .retrieve(&self.cfg.collection, &[req.point_id.clone()])
            .await?;
        let Some(point) = points.pop() else {
            return Ok(None);
        };
        let mut payload = point.payload;
        let kind = payload
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("fact")
            .to_string();
        let reembed = req.text.is_some() || req.summary.is_some();

        if let Some(ref new_text) = req.text {
            let body = new_text.trim();
            if body.is_empty() {
                bail!("Cannot set an empty memory");
            }
            payload.insert("text".into(), json!(body));
            let sum = req
                .summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| body.chars().take(280).collect());
            payload.insert("summary".into(), json!(sum));
            let extracted = extract_identifiers(body);
            let merged = if let Some(ref decl) = req.entities {
                merge_entities(decl, &extracted)
            } else {
                let existing: Vec<String> = payload
                    .get("entities")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                merge_entities(&existing, &extracted)
            };
            payload.insert("entities".into(), json!(merged));
            payload.insert("hash".into(), json!(content_hash(&kind, body)));
        } else if let Some(ref sum) = req.summary {
            payload.insert("summary".into(), json!(sum.trim()));
        }

        if let Some(ref tags) = req.tags {
            payload.insert("tags".into(), json!(tags));
        }
        if let Some(ref entities) = req.entities
            && req.text.is_none()
        {
            payload.insert("entities".into(), json!(merge_entities(entities, &[])));
        }
        payload.insert("updated_at".into(), json!(Utc::now().to_rfc3339()));

        if reembed {
            let body = payload.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let trigger = payload
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let head: String = body.chars().take(1200).collect();
            let vector = self
                .embedder
                .embed_one(&format!("{trigger}\n{head}"), EmbedKind::Document)
                .await?;
            self.backend
                .upsert(&self.cfg.collection, &req.point_id, vector, payload.clone())
                .await?;
        } else {
            self.backend
                .overwrite_payload(&self.cfg.collection, &req.point_id, payload.clone())
                .await?;
        }

        if let Some(ents) = payload.get("entities").and_then(|v| v.as_array()) {
            let list: Vec<String> = ents
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
            self.registry
                .lock()
                .await
                .add_for_kind(Some(kind.as_str()), &list);
        }
        self.invalidate_caches().await;
        Ok(Some(kind))
    }

    pub async fn delete_nodes(&self, req: DeleteRequest) -> anyhow::Result<Vec<DeleteHit>> {
        self.ensure_ready().await?;
        if req.point_id.is_some() == req.query.is_some() {
            bail!("Provide exactly one of point_id or query");
        }
        let mut hits = Vec::new();
        if let Some(ref pid) = req.point_id {
            for p in self
                .backend
                .retrieve(&self.cfg.collection, &[pid.clone()])
                .await?
            {
                let preview = p
                    .payload
                    .get("summary")
                    .or_else(|| p.payload.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .chars()
                    .take(160)
                    .collect();
                let kind = p
                    .payload
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                hits.push(DeleteHit {
                    id: p.id,
                    score: None,
                    kind,
                    preview,
                });
            }
        } else if let Some(ref q) = req.query {
            let vector = self.embedder.embed_one(q, EmbedKind::Query).await?;
            for p in self
                .backend
                .query_points(
                    &self.cfg.collection,
                    &vector,
                    None,
                    req.limit.max(1),
                    req.score_threshold,
                )
                .await?
            {
                let preview = p
                    .payload
                    .get("summary")
                    .or_else(|| p.payload.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .chars()
                    .take(160)
                    .collect();
                let kind = p
                    .payload
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                hits.push(DeleteHit {
                    id: p.id,
                    score: Some(p.score),
                    kind,
                    preview,
                });
            }
        }

        if !req.dry_run && !hits.is_empty() {
            let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
            self.backend.delete_points(&self.cfg.collection, &ids).await?;
            self.invalidate_caches().await;
        }
        Ok(hits)
    }

    /// Text used for guard checks: summary first, then the body.
    fn payload_text(p: &BackendPoint) -> String {
        let summary = p
            .payload
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let text = p
            .payload
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        format!("{summary}\n{text}")
    }

    /// Decide whether two memories are the same subject and the older one
    /// should be superseded by the newer. Returns the reason and the direction
    /// when they should be merged, `None` when they are distinct (or
    /// complementary) and must be left alone.
    ///
    /// Lexical similarity alone is not evidence: two valid memories about the
    /// same project score just as high as a genuine duplicate. Every guard here
    /// exists because it caught a real false positive.
    fn compact_verdict(
        a: &BackendPoint,
        b: &BackendPoint,
        sim: f32,
        ea: &HashSet<String>,
        eb: &HashSet<String>,
    ) -> Option<(&'static str, MergeOrder)> {
        let ta = Self::payload_text(a);
        let tb = Self::payload_text(b);

        // A relation and its inverse describe the same edge from both ends.
        if let (Some(ra), Some(rb)) = (relation_of(&ta), relation_of(&tb)) {
            if ra.0 == rb.2 && ra.2 == rb.0 {
                return None;
            }
            // Same predicate and target, subject differs only by a typo.
            if ra.1 == rb.1 && ra.2 == rb.2 && ra.0 != rb.0 {
                return Some(("relation_typo", MergeOrder::ByTimestamp));
            }
        }

        let title_a = memory_title(
            a.payload.get("summary").and_then(|v| v.as_str()).unwrap_or_default(),
            a.payload.get("text").and_then(|v| v.as_str()).unwrap_or_default(),
        );
        let title_b = memory_title(
            b.payload.get("summary").and_then(|v| v.as_str()).unwrap_or_default(),
            b.payload.get("text").and_then(|v| v.as_str()).unwrap_or_default(),
        );

        let ja = title_tokens(&title_a);
        let jb = title_tokens(&title_b);
        let j = jaccard(&ja, &jb);
        let eov = jaccard(ea, eb);

        // One memory undoes what the other applied: the newer one wins. This is
        // checked before the subject-number guard because a revert always
        // carries a different date than the change it undoes, and that
        // difference is the signal, not a reason to keep both.
        // Direction comes from the content, never from `created_at`: bulk
        // imports stamp rows in arbitrary order, so the timestamp can point at
        // the stale memory. The one that undoes the other is the newer one.
        let a_undoes = GUARD_REVERT.is_match(&ta) && GUARD_APPLY.is_match(&tb);
        let b_undoes = GUARD_REVERT.is_match(&tb) && GUARD_APPLY.is_match(&ta);
        if a_undoes || b_undoes {
            if j >= 0.40 || eov >= 0.60 {
                let order = if a_undoes {
                    MergeOrder::ANewer
                } else {
                    MergeOrder::BNewer
                };
                return Some(("contradiction", order));
            }
        }

        // Different version / port / date / IP in the subject means different
        // instances: `Release v2.0.2` and `Release v2.0.1` are both valid.
        let na = subject_numbers(&title_a);
        let nb = subject_numbers(&title_b);
        for (x, y) in na.iter().zip(nb.iter()) {
            if !x.is_empty() && !y.is_empty() && x != y {
                return None;
            }
        }

        // Diverging version sets in the body mean different releases of the
        // same project, not a restatement of one.
        if j >= 0.55 {
            let va: HashSet<String> = GUARD_VERSION
                .find_iter(&ta)
                .map(|m| m.as_str().to_string())
                .collect();
            let vb: HashSet<String> = GUARD_VERSION
                .find_iter(&tb)
                .map(|m| m.as_str().to_string())
                .collect();
            if !va.is_empty() && !vb.is_empty() && !va.is_subset(&vb) && !vb.is_subset(&va) {
                return None;
            }
        }

        // Different commits are different changes to the same project.
        let sa = commit_shas(&ta);
        let sb = commit_shas(&tb);
        if !sa.is_empty() && !sb.is_empty() && sa.is_disjoint(&sb) {
            return None;
        }

        // A short title (e.g. "Audio Mixer") cannot prove two memories share
        // a subject, so those always go to manual review.
        if ja.len() < COMPACT_MIN_TITLE_TOKENS || jb.len() < COMPACT_MIN_TITLE_TOKENS {
            return None;
        }
        if sim >= 0.95 && j >= 0.75 {
            return Some(("near_identical", MergeOrder::ByTimestamp));
        }
        if sim >= COMPACT_THRESHOLD && j >= COMPACT_TITLE_JACCARD {
            return Some(("same_subject", MergeOrder::ByTimestamp));
        }
        None
    }

    /// Offline maintenance: supersede duplicate active memories that share a
    /// subject and scope. Returns `(older_id, newer_id, similarity, reason)`.
    ///
    /// Conservative by design: it only merges pairs that clear every guard in
    /// `compact_verdict`. Anything ambiguous is left for manual review.
    pub async fn compact_offline(
        &self,
        dry_run: bool,
    ) -> anyhow::Result<Vec<(String, String, f32, String)>> {
        self.ensure_ready().await?;
        let filter = BackendFilter {
            kinds: vec!["fact".into(), "problem".into(), "decision".into()],
            status: Some("active".into()),
            must_not_superseded: true,
            must_not_deprecated: true,
            ..Default::default()
        };
        let mut all = Vec::new();
        let mut offset = None;
        loop {
            let (batch, next) = self
                .backend
                .scroll(&self.cfg.collection, Some(&filter), 256, offset, true)
                .await?;
            all.extend(batch);
            if next.is_none() {
                break;
            }
            offset = next;
        }

        // Precompute entity sets once; the pair loop is O(n^2).
        let entity_sets: Vec<HashSet<String>> = all
            .iter()
            .map(|p| Self::entity_set(&p.payload))
            .collect();

        let mut merged = Vec::new();
        let mut already_superseded = HashSet::new();
        for i in 0..all.len() {
            if already_superseded.contains(&all[i].id) {
                continue;
            }
            let Some(ref vi) = all[i].vector else { continue };
            let si = all[i]
                .payload
                .get("scope")
                .and_then(|v| v.as_str())
                .unwrap_or("global");

            for j in (i + 1)..all.len() {
                if already_superseded.contains(&all[j].id) {
                    continue;
                }
                let Some(ref vj) = all[j].vector else { continue };
                let sj = all[j]
                    .payload
                    .get("scope")
                    .and_then(|v| v.as_str())
                    .unwrap_or("global");
                if si != sj {
                    continue;
                }
                let sim = Self::cosine(vi, vj);
                // Gate at the reporting threshold, not the merge threshold: the
                // contradiction guard carries its own evidence (explicit undo
                // language plus entity overlap) and legitimately fires a little
                // below the plain-duplicate cutoff. The duplicate branches
                // inside `compact_verdict` still require COMPACT_THRESHOLD.
                if sim < CANDIDATE_THRESHOLD {
                    continue;
                }
                let Some((reason, order)) =
                    Self::compact_verdict(&all[i], &all[j], sim, &entity_sets[i], &entity_sets[j])
                else {
                    continue;
                };
                let ci = all[i]
                    .payload
                    .get("created_at")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let cj = all[j]
                    .payload
                    .get("created_at")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let body_len = |p: &BackendPoint| {
                    p.payload
                        .get("text")
                        .and_then(|v| v.as_str())
                        .map(str::len)
                        .unwrap_or(0)
                };
                let (older, newer) = if a_is_newer(
                    order,
                    ci,
                    cj,
                    body_len(&all[i]),
                    body_len(&all[j]),
                ) {
                    (&all[j].id, &all[i].id)
                } else {
                    (&all[i].id, &all[j].id)
                };
                already_superseded.insert(older.clone());
                merged.push((older.clone(), newer.clone(), sim, reason.to_string()));
                if !dry_run {
                    let _ = self.supersede(older, newer).await;
                }
            }
        }
        if !dry_run && !merged.is_empty() {
            self.invalidate_caches().await;
        }
        Ok(merged)
    }

    pub async fn invalidate_local_cache(&self) {
        self.cache.lock().await.clear();
        let _ = self.reload_registry().await;
    }

    pub async fn invalidate_caches(&self) {
        self.cache.lock().await.clear();
        if !self.cfg.invalidate_url.trim().is_empty()
            && (self.cfg.embed_provider.eq_ignore_ascii_case("http")
                || self.cfg.embed_provider.eq_ignore_ascii_case("fastembed")
                || self.cfg.embed_provider.trim().is_empty())
        {
            let _ = self.http.post(&self.cfg.invalidate_url).send().await;
        }
    }

    async fn find_active_by_hash(
        &self,
        kind: &str,
        digest: &str,
        scope: &str,
        project: Option<&str>,
    ) -> anyhow::Result<Option<String>> {
        let mut extra = HashMap::new();
        extra.insert("hash".to_string(), json!(digest));
        let filter = BackendFilter {
            kinds: vec![kind.to_string()],
            scope: Some(scope.to_string()),
            project: project.map(str::to_string),
            project_is_empty: project.is_none(),
            status: Some("active".to_string()),
            must_not_superseded: true,
            must_not_deprecated: true,
            extra,
            ..Default::default()
        };
        let (points, _) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), 1, None, false)
            .await?;
        Ok(points.into_iter().next().map(|p| p.id))
    }

    /// Near-duplicates of a memory about to be written, best first.
    ///
    /// Searches within the same kind and scope. A candidate qualifies when its
    /// cosine score clears `SUPERSEDE_THRESHOLD` and its entity set overlaps
    /// the new memory's by at least `SUPERSEDE_ENTITY_JACCARD`. Exact entity
    /// equality used to be required, which meant memories about the same thing
    /// with slightly different entity lists were never compared at all.
    pub(crate) async fn find_candidates(
        &self,
        vector: &[f32],
        kind: &str,
        entities: &[String],
        scope: &str,
        project: Option<&str>,
    ) -> anyhow::Result<Vec<WriteCandidate>> {
        let filter = BackendFilter {
            kinds: vec![kind.to_string()],
            scope: Some(scope.to_string()),
            project: project.map(str::to_string),
            project_is_empty: project.is_none(),
            status: Some("active".to_string()),
            entities: entities.to_vec(),
            must_not_deprecated: true,
            ..Default::default()
        };
        let wanted: HashSet<String> = entities.iter().map(|e| normalize_entity(e)).collect();
        let mut out = Vec::new();
        for p in self
            .backend
            .query_points(&self.cfg.collection, vector, Some(&filter), CANDIDATE_LIMIT, None)
            .await?
        {
            if p.score < CANDIDATE_THRESHOLD {
                continue;
            }
            let prev = Self::entity_set(&p.payload);
            // With no entities on either side there is nothing to corroborate
            // the match, so a bare cosine score is not enough to act on.
            if wanted.is_empty() || prev.is_empty() {
                continue;
            }
            if jaccard(&wanted, &prev) < SUPERSEDE_ENTITY_JACCARD {
                continue;
            }
            let summary = p
                .payload
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            out.push(WriteCandidate {
                id: p.id,
                kind: p
                    .payload
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or(kind)
                    .to_string(),
                score: p.score,
                summary,
                superseded: false,
            });
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.truncate(CANDIDATE_LIMIT);
        Ok(out)
    }

    async fn supersede(&self, old_id: &str, new_id: &str) -> anyhow::Result<()> {
        let mut patch = Map::new();
        patch.insert("status".into(), json!("superseded"));
        patch.insert("valid_to".into(), json!(Utc::now().to_rfc3339()));
        patch.insert("superseded_by".into(), json!(new_id));
        self.backend
            .set_payload(&self.cfg.collection, old_id, patch)
            .await?;
        self.link(old_id, "superseded_by", new_id).await
    }

    pub(crate) async fn link(&self, from_id: &str, rel: &str, to_id: &str) -> anyhow::Result<()> {
        let pts = self
            .backend
            .retrieve(
                &self.cfg.collection,
                &[from_id.to_string(), to_id.to_string()],
            )
            .await?;
        for p in pts {
            if p.id == from_id {
                let mut edges = p
                    .payload
                    .get("edges")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let entry = json!({ "rel": rel, "to": to_id });
                if !edges.contains(&entry) {
                    edges.push(entry);
                    let mut patch = Map::new();
                    patch.insert("edges".into(), Value::Array(edges));
                    self.backend
                        .set_payload(&self.cfg.collection, from_id, patch)
                        .await?;
                }
            } else if p.id == to_id {
                let mut backlinks = p
                    .payload
                    .get("backlinks")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let entry = json!({ "rel": rel, "from": from_id });
                if !backlinks.contains(&entry) {
                    backlinks.push(entry);
                    let mut patch = Map::new();
                    patch.insert("backlinks".into(), Value::Array(backlinks));
                    self.backend
                        .set_payload(&self.cfg.collection, to_id, patch)
                        .await?;
                }
            }
        }
        Ok(())
    }

    async fn expand_graph(
        &self,
        start_ids: &[String],
        depth: usize,
        kinds: Option<&[String]>,
    ) -> anyhow::Result<Vec<BackendPoint>> {
        let mut visited: HashSet<String> = start_ids.iter().cloned().collect();
        let mut frontier: Vec<String> = start_ids.to_vec();
        let mut collected = Vec::new();

        for level in 0..=depth {
            if frontier.is_empty() {
                break;
            }
            let nodes = self.backend.retrieve(&self.cfg.collection, &frontier).await?;
            let alive: Vec<BackendPoint> = nodes
                .into_iter()
                .filter(|n| !Self::is_dead(&n.payload))
                // Graph expansion must respect the recall's kind scope: a memory recall must not
                // pull workflows (or vice versa) through edges.
                .filter(|n| match kinds {
                    Some(ks) if !ks.is_empty() => n
                        .payload
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .is_some_and(|k| ks.iter().any(|want| want == k)),
                    _ => true,
                })
                .collect();
            if level > 0 {
                collected.extend(alive.iter().cloned());
            }
            let mut next_ids = Vec::new();
            for node in alive {
                for key in ["edges", "backlinks"] {
                    if let Some(arr) = node.payload.get(key).and_then(|v| v.as_array()) {
                        for edge in arr {
                            let target = edge
                                .get("to")
                                .or_else(|| edge.get("from"))
                                .and_then(|v| v.as_str());
                            if let Some(t) = target
                                && visited.insert(t.to_string())
                            {
                                next_ids.push(t.to_string());
                            }
                        }
                    }
                }
            }
            frontier = next_ids;
        }
        Ok(collected)
    }

    async fn touch_hits(&self, hits: &[RecallHit]) -> anyhow::Result<()> {
        let now = Utc::now().to_rfc3339();
        for hit in hits.iter().take(5) {
            // Workflows/procedures are not usage-tracked: `hits` used to be bumped for every
            // surfaced candidate, which made it as meaningless as the old `workflow_runs` counter.
            if hit.kind == "workflow" || hit.kind == "procedure" {
                continue;
            }
            let prev_hits = hit
                .payload
                .get("hits")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let mut patch = Map::new();
            patch.insert("hits".into(), json!(prev_hits + 1));
            patch.insert("last_recalled_at".into(), json!(now));
            let _ = self
                .backend
                .set_payload(&self.cfg.collection, &hit.id, patch)
                .await;
        }
        Ok(())
    }

    fn order_slots(
        hits: Vec<RecallHit>,
        query_entities: &[String],
        limit: usize,
    ) -> Vec<RecallHit> {
        if hits.is_empty() {
            return hits;
        }
        let qset: HashSet<&str> = query_entities.iter().map(String::as_str).collect();
        let shares_entity = |h: &RecallHit| h.entities.iter().any(|e| qset.contains(e.as_str()));

        let (primary, mut second) = if !qset.is_empty() {
            let entity_hits: Vec<&RecallHit> = hits.iter().filter(|h| shares_entity(h)).collect();
            let strong: Vec<&RecallHit> = entity_hits
                .iter()
                .copied()
                .filter(|h| h.base >= ENTITY_SLOT_MIN_BASE)
                .collect();
            let primary = strong.first().copied().unwrap_or(&hits[0]);
            let pool: Vec<&RecallHit> = if strong.is_empty() {
                hits.iter().collect()
            } else {
                entity_hits
            };
            // Fix documented in memory-os.md: prefer same-entity different kind first; only allow
            // a global procedure into slot 2 if it shares an entity or clears SWAP_GAP/0.55.
            let mut second = pool
                .iter()
                .copied()
                .find(|h| h.id != primary.id && h.kind != primary.kind);
            if second.is_none() {
                second = pool.iter().copied().find(|h| h.id != primary.id);
            }
            if second.is_none() {
                second = hits.iter().find(|h| {
                    h.id != primary.id
                        && h.kind != primary.kind
                        && (shares_entity(h) || h.kind != "procedure" || h.base >= 0.55)
                });
            }
            (primary.clone(), second.cloned())
        } else {
            let primary = &hits[0];
            let second = hits
                .iter()
                .find(|h| h.id != primary.id && h.kind != primary.kind)
                .or_else(|| hits.iter().find(|h| h.id != primary.id));
            (primary.clone(), second.cloned())
        };

        if let Some(ref sec) = second
            && sec.base < SECOND_MIN_BASE
        {
            second = None;
        }

        let mut ordered = vec![primary];
        if let Some(sec) = second {
            ordered.push(sec);
        }
        for hit in hits {
            if !ordered.iter().any(|o| o.id == hit.id) {
                ordered.push(hit);
            }
        }
        if ordered.len() >= 2 {
            let shares = qset.is_empty() || shares_entity(&ordered[1]);
            let gap = ordered[1].score - ordered[0].score;
            if (shares && gap >= SWAP_TIE) || (!shares && gap >= SWAP_GAP) {
                ordered.swap(0, 1);
            }
        }
        ordered.truncate(limit);
        ordered
    }

    fn dual_open(first: &RecallHit, second: &RecallHit) -> bool {
        if second.score < DUAL_MIN_SECOND {
            return false;
        }
        let gap = (first.score - second.score).max(0.0);
        if gap <= DUAL_TIGHT {
            return true;
        }
        let k1 = MemoryKind::parse(&first.kind);
        let k2 = MemoryKind::parse(&second.kind);
        let complementary =
            (k1.is_complement() && k2.is_status()) || (k2.is_complement() && k1.is_status());
        if complementary && gap <= DUAL_MARGIN {
            return true;
        }
        let shared = first
            .entities
            .iter()
            .any(|e| second.entities.iter().any(|o| o == e));
        complementary && shared && second.score >= 0.60 && gap <= 0.09
    }

    fn render_headers(hits: &[RecallHit], max_chars: usize) -> String {
        if hits.is_empty() {
            return String::new();
        }
        const FOOTER: &str =
            "Fetch full body lazily with memory_recall(ids=\"...\") or workflow(action=\"get\", id=\"...\").";
        let budget = if max_chars > FOOTER.len() + 160 {
            max_chars - FOOTER.len() - 1
        } else {
            max_chars
        };
        let mut lines = Vec::new();
        let mut used = 0usize;
        for (index, hit) in hits.iter().enumerate() {
            let line = format!(
                "{}. [{} {:.3}] {} id={}",
                index + 1,
                hit.kind,
                hit.score,
                hit.trigger(160),
                hit.id
            );
            if used + line.len() + 1 > budget {
                break;
            }
            used += line.len() + 1;
            lines.push(line);
        }
        if lines.is_empty() {
            return String::new();
        }
        if used + FOOTER.len() + 1 <= max_chars {
            lines.push(FOOTER.to_string());
        }
        lines.join("\n")
    }

    fn render(hits: &[RecallHit], max_chars: usize) -> String {
        Self::render_with_mode(hits, max_chars, false)
    }

    fn render_with_mode(hits: &[RecallHit], max_chars: usize, open_all_bodies: bool) -> String {
        if hits.is_empty() {
            return String::new();
        }
        let dual = hits.len() >= 2 && Self::dual_open(&hits[0], &hits[1]);
        let per_body = if open_all_bodies {
            (max_chars / hits.len().max(1)).max(150)
        } else if dual {
            ((max_chars.saturating_sub(400)) / 2).max(150).min(BODY_DUAL)
        } else {
            ((max_chars as f32 * BODY_SINGLE_RATIO) as usize).max(400)
        };

        let mut lines = Vec::new();
        let mut used = 0usize;
        for (index, hit) in hits.iter().enumerate() {
            let line = format!(
                "{}. [{} {:.3}] {} id={}",
                index + 1,
                hit.kind,
                hit.score,
                hit.trigger(160),
                hit.id
            );
            // Workflows and procedures stay header-only on search; full bodies are
            // fetched explicitly via `memory_recall(ids="...")` or `workflow(action="get", id="...")`.
            let is_lazy_kind = matches!(hit.kind.as_str(), "workflow" | "procedure");
            let opens_body = open_all_bodies
                || (!is_lazy_kind
                    && ((index == 0 && hit.score >= FULL_TEXT_MIN_SCORE)
                        || (index == 1 && dual)));
            let mut full = String::new();
            if opens_body {
                let room = per_body.min(max_chars.saturating_sub(used + line.len() + 2));
                let body = hit.text.trim();
                if !body.is_empty() && room > 80 {
                    let chars: Vec<char> = body.chars().collect();
                    if chars.len() > room {
                        full = chars[..room].iter().collect::<String>().trim_end().to_string();
                        full.push('…');
                    } else {
                        full = body.to_string();
                    }
                }
            }
            let mut block = if full.is_empty() {
                line.clone()
            } else {
                format!("{line}\n{full}")
            };
            if used + block.len() + 1 > max_chars {
                block = line;
                if used + block.len() + 1 > max_chars {
                    break;
                }
            }
            used += block.len() + 1;
            lines.push(block);
        }
        lines.join("\n")
    }

    pub(crate) fn to_hit(p: BackendPoint, via: &str) -> RecallHit {
        let kind = p
            .payload
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("fact")
            .to_string();
        let text = p
            .payload
            .get("text")
            .or_else(|| p.payload.get("document"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let summary = p
            .payload
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let entities = p
            .payload
            .get("entities")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(normalize_entity))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        RecallHit {
            id: p.id,
            kind,
            score: p.score,
            base: p.score,
            text,
            summary,
            entities,
            payload: p.payload,
            via: via.to_string(),
        }
    }

    pub(crate) fn is_dead(payload: &Map<String, Value>) -> bool {
        payload.get("status").and_then(|v| v.as_str()) == Some("superseded")
            || payload.get("deprecated").and_then(|v| v.as_bool()) == Some(true)
    }

    fn entity_set(payload: &Map<String, Value>) -> HashSet<String> {
        payload
            .get("entities")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(normalize_entity))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let d = na.sqrt() * nb.sqrt();
        if d == 0.0 { 0.0 } else { dot / d }
    }
}

fn workflow_preflight_passes(query: &str, matched_entities: &[String], hit: &RecallHit) -> bool {
    let up = hit.summary.to_ascii_uppercase();
    if up.contains("[OBSOLETO]") || up.contains("DEPRECATED") {
        return false;
    }
    if hit.payload.get("deprecated").and_then(|v| v.as_bool()) == Some(true)
        || hit.payload.get("status").and_then(|v| v.as_str()) == Some("deprecated")
    {
        return false;
    }

    let query_lower = query.to_lowercase();
    let query_tokens: HashSet<String> = query_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(str::to_string)
        .collect();

    let entity_overlap = matched_entities
        .iter()
        .any(|e| hit.entities.iter().any(|he| he == e));

    // Tags that every node of a kind carries are useless as a relevance signal.
    const GENERIC_TAGS: &[&str] = &["workflow", "procedure", "auto_learn", "memory"];
    let mut tag_overlap = false;
    if let Some(tags) = hit.payload.get("tags").and_then(|v| v.as_array()) {
        for tag in tags {
            if let Some(t) = tag.as_str() {
                let norm = t.trim().to_lowercase();
                if norm.chars().count() < 3 || GENERIC_TAGS.contains(&norm.as_str()) {
                    continue;
                }
                // Token match, not substring: "workflow" must not match "workflows", and a
                // multi-word tag only counts when every one of its tokens is present.
                let tag_tokens: Vec<String> = norm
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| w.chars().count() >= 3)
                    .map(str::to_string)
                    .collect();
                if !tag_tokens.is_empty()
                    && tag_tokens.iter().all(|w| query_tokens.contains(w))
                {
                    tag_overlap = true;
                    break;
                }
            }
        }
    }

    // Meaningful non-stopword keyword overlap (>= 4 chars) against summary/entities, by token.
    const STOP: &[&str] = &[
        "para", "como", "esta", "este", "esto", "falta", "cuando", "sobre", "tiene", "hacer",
        "puede", "donde", "recuerda", "ejemplo", "funciona", "integrado", "workflow", "flujo",
        "pasos", "error", "problema", "that", "with", "this", "from", "have", "does", "work",
    ];
    let hay_tokens: HashSet<String> = format!("{} {}", hit.summary.to_lowercase(), hit.entities.join(" "))
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 4)
        .map(str::to_string)
        .collect();
    let keyword_overlap = query_tokens
        .iter()
        .filter(|w| w.chars().count() >= 4 && !STOP.contains(&w.as_str()))
        .any(|w| hay_tokens.contains(w));

    let threshold = if entity_overlap || tag_overlap || keyword_overlap {
        WORKFLOW_PREFLIGHT_MIN_SCORE_WITH_MATCH
    } else {
        WORKFLOW_PREFLIGHT_MIN_SCORE_NO_ENTITY
    };
    hit.score >= threshold
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::test_helpers::MockVectorBackend;
    use crate::embeddings::test_helpers::TestHashEmbedder;

    #[tokio::test]
    async fn memory_write_recall_update_delete_and_preflight_cycle() {
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let mem = KaedeMemory::with_components(cfg, backend, embedder);

        let w1 = mem
            .write_node(WriteRequest {
                kind: "problem".into(),
                text: "Raspberry Pi rpi NAT firewall rules drop after reboot unless netfilter-persistent is enabled.".into(),
                summary: Some("rpi NAT rules lost on reboot".into()),
                scope: "global".into(),
                project: None,
                tags: vec!["network".into()],
                entities: vec!["rpi".into()],
                links: vec![],
                supersedes_id: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();
        assert!(!w1.duplicate);

        // Identical write dedupes by hash.
        let w2 = mem
            .write_node(WriteRequest {
                kind: "problem".into(),
                text: "Raspberry Pi rpi NAT firewall rules drop after reboot unless netfilter-persistent is enabled.".into(),
                summary: None,
                scope: "global".into(),
                project: None,
                tags: vec![],
                entities: vec![],
                links: vec![],
                supersedes_id: None,
                source: None,
            })
            .await
            .unwrap();
        assert!(w2.duplicate);
        assert_eq!(w1.id, w2.id);

        let out = mem
            .recall(&RecallRequest {
                query: Some("why did rpi NAT rules vanish after reboot".into()),
                limit: 5,
                max_chars: 2000,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(out.contains("netfilter-persistent"));

        // Non-user role must short-circuit O(1) in preflight.
        assert!(
            mem.preflight("tool", "why did rpi NAT rules vanish after reboot", None)
                .await
                .is_none()
        );
        // Short confirmation must be skipped.
        assert!(mem.preflight("user", "ok do it", None).await.is_none());

        // Update in place and verify recall sees edited text.
        mem.update_node(UpdateRequest {
            point_id: w1.id.clone(),
            text: Some("Raspberry Pi rpi NAT rules require systemd nftables.service enabled.".into()),
            summary: None,
            tags: None,
            entities: None,
        })
        .await
        .unwrap();

        let ids_out = mem
            .recall(&RecallRequest {
                ids: Some(vec![w1.id.clone()]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(ids_out.contains("nftables.service"));

        let deleted = mem
            .delete_nodes(DeleteRequest {
                point_id: Some(w1.id.clone()),
                query: None,
                limit: 1,
                score_threshold: None,
                dry_run: false,
            })
            .await
            .unwrap();
        assert_eq!(deleted.len(), 1);
    }

    fn point(id: &str, kind: &str, summary: &str, text: &str, ents: &[&str]) -> BackendPoint {
        let mut payload = Map::new();
        payload.insert("kind".into(), json!(kind));
        payload.insert("summary".into(), json!(summary));
        payload.insert("text".into(), json!(text));
        payload.insert("entities".into(), json!(ents));
        BackendPoint {
            id: id.to_string(),
            score: 0.0,
            vector: None,
            payload,
        }
    }

    fn ents(list: &[&str]) -> HashSet<String> {
        list.iter().map(|e| normalize_entity(e)).collect()
    }

    #[test]
    fn title_skips_short_labels_and_keeps_real_subjects() {
        // A short prefix is a label, not a subject: keep the whole line.
        assert_eq!(
            memory_title("FIX APLICADO: rueda de volumen muerta a 4%", ""),
            "FIX APLICADO: rueda de volumen muerta a 4%"
        );
        // A long prefix is the subject.
        assert_eq!(
            memory_title("Fix Caelestia no inicia (2026-08-22): quickshell-git se rompe", ""),
            "Fix Caelestia no inicia (2026-08-22)"
        );
    }

    #[test]
    fn compactor_merges_true_duplicates() {
        let a = point(
            "a",
            "fact",
            "Fix Caelestia no inicia (2026-08-22)",
            "quickshell-git se rompe tras cada update de qt6-base",
            &["quickshell-rebuild"],
        );
        let b = point(
            "b",
            "fact",
            "Fix Caelestia no inicia (2026-08-22)",
            "quickshell-git se rompe tras cada update de qt6-base",
            &["quickshell-rebuild"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.99, &ents(&["quickshell-rebuild"]), &ents(&["quickshell-rebuild"])),
            Some(("near_identical", MergeOrder::ByTimestamp))
        );
    }

    #[test]
    fn compactor_refuses_distinct_versions() {
        // Cataclysm 2.66 vs 3.16: different releases, both valid.
        let a = point(
            "a",
            "problem",
            "Resolucion de crash de renderizado en Cataclysm (2026-08-27)",
            "Cataclysm 2.66 con LionfishAPI 3.0 rompe Deepling_Model",
            &["minecraft-lionfishapi-fix"],
        );
        let b = point(
            "b",
            "problem",
            "Resolucion de crash de renderizado Deepling_Model en Cataclysm 3.16 (2026-08-27)",
            "Cataclysm 3.16 usa LionfishAPI 2.8",
            &["minecraft-lionfish2.8-cataclysm3.16-fix"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.91, &ents(&["minecraft-lionfishapi-fix"]), &ents(&["minecraft-lionfish2.8-cataclysm3.16-fix"])),
            None
        );
    }

    #[test]
    fn compactor_refuses_distinct_ports() {
        let a = point(
            "a",
            "fact",
            "Enabled incoming traffic for port 8080 in UFW firewall",
            "allowing access from anywhere on the local network",
            &["ufw"],
        );
        let b = point(
            "b",
            "fact",
            "Enabled incoming traffic for port 44585 in UFW firewall",
            "allowing access from anywhere on the local network",
            &["ufw"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.96, &ents(&["ufw"]), &ents(&["ufw"])),
            None
        );
    }

    #[test]
    fn compactor_refuses_inverse_relations() {
        let a = point("a", "fact", "Relation: FileShare --[connects]--> ClientHost", "", &[]);
        let b = point("b", "fact", "Relation: ClientHost --[connects_to]--> FileShare", "", &[]);
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.99, &HashSet::new(), &HashSet::new()),
            None
        );
    }

    #[test]
    fn compactor_merges_relation_typo() {
        let a = point("a", "fact", "Relation: Alice --[reports_to]--> Carol", "", &[]);
        let b = point("b", "fact", "Relation: Alicia --[reports_to]--> Carol", "", &[]);
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.91, &HashSet::new(), &HashSet::new()),
            Some(("relation_typo", MergeOrder::ByTimestamp))
        );
    }

    #[test]
    fn compactor_flags_revert_as_contradiction() {
        let a = point(
            "a",
            "decision",
            "Migracion a runtime-b (2026-01-08)",
            "Instalado desde el repo del sistema, reemplazando runtime-a como runner global",
            &["runtime"],
        );
        let b = point(
            "b",
            "decision",
            "Reversion a runtime-a como runner principal del sistema (2026-01-11)",
            "deshaciendo la migracion a runtime-b del mismo dia",
            &["runtime"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.94, &ents(&["runtime"]), &ents(&["runtime"])),
            Some(("contradiction", MergeOrder::BNewer))
        );
    }

    #[test]
    fn compactor_refuses_generic_titles() {
        // A short, generic title is not enough to prove a shared subject.
        let a = point(
            "a",
            "fact",
            "Audio Mixer",
            "Se elimino el control de mezcla y se corrigio el trazado vertical de los faders",
            &["audio-mixer"],
        );
        let b = point(
            "b",
            "fact",
            "Audio Mixer",
            "Se elimino el indicador de presets y se implemento auto-redimensionamiento",
            &["audio-mixer"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.90, &ents(&["audio-mixer"]), &ents(&["audio-mixer"])),
            None
        );
    }

    #[tokio::test]
    async fn write_reports_candidates_and_supersedes_problems() {
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let mem = KaedeMemory::with_components(cfg, backend, embedder);

        let mk = |text: &str, summary: &str| WriteRequest {
            kind: "problem".into(),
            text: text.into(),
            summary: Some(summary.into()),
            scope: "global".into(),
            project: None,
            tags: vec![],
            entities: vec!["audio-out".into(), "AK820".into(), "vol_step".into()],
            links: vec![],
            supersedes_id: None,
            source: None,
        };

        let first = mem
            .write_node(mk(
                "vol_step redondeaba a entero y la rueda quedaba muerta en 4% al bajar",
                "Rueda de volumen muerta por redondeo entero en vol_step",
            ))
            .await
            .unwrap();
        assert!(first.candidates.is_empty(), "nothing to compare against yet");

        // A second problem about the same subject must be reported, and because
        // `problem` is a supersede kind, the older one is retired automatically.
        let second = mem
            .write_node(mk(
                "vol_step redondeaba a entero y la rueda quedaba muerta en 4% al subir",
                "Rueda de volumen muerta por redondeo entero en vol_step",
            ))
            .await
            .unwrap();
        assert!(!second.duplicate);
        assert_eq!(second.superseded.as_deref(), Some(first.id.as_str()));
        assert_eq!(second.candidates.len(), 1);
        assert_eq!(second.candidates[0].id, first.id);
        assert!(second.candidates[0].superseded);

        // Procedures are complements: several can coexist, so nothing is retired.
        let p1 = mem
            .write_node(WriteRequest {
                kind: "procedure".into(),
                text: "Procedimiento de debloat Android con ADB paso a paso y verificacion".into(),
                summary: Some("Debloat Android con ADB".into()),
                scope: "global".into(),
                project: None,
                tags: vec![],
                entities: vec!["adb".into(), "android".into()],
                links: vec![],
                supersedes_id: None,
                source: None,
            })
            .await
            .unwrap();
        let p2 = mem
            .write_node(WriteRequest {
                kind: "procedure".into(),
                text: "Procedimiento de debloat Android con ADB y verificacion posterior".into(),
                summary: Some("Debloat Android con ADB".into()),
                scope: "global".into(),
                project: None,
                tags: vec![],
                entities: vec!["adb".into(), "android".into()],
                links: vec![],
                supersedes_id: None,
                source: None,
            })
            .await
            .unwrap();
        assert!(
            p2.superseded.is_none(),
            "procedures must never be auto-superseded"
        );
        assert_eq!(p2.candidates.len(), 1, "but they are still reported");
        assert_eq!(p2.candidates[0].id, p1.id);
    }

    #[test]
    fn merge_direction_prefers_newer_then_longer() {
        // Later timestamp wins.
        assert!(a_is_newer(
            MergeOrder::ByTimestamp,
            "2026-11-17T04:07:16",
            "2026-11-17T04:05:11",
            55,
            54
        ));
        assert!(!a_is_newer(
            MergeOrder::ByTimestamp,
            "2026-08-22T00:00:00",
            "2026-11-17T04:05:09",
            681,
            821
        ));
        // Equal timestamps (bulk import): the more complete record wins.
        assert!(a_is_newer(
            MergeOrder::ByTimestamp,
            "2026-10-08T00:00:00",
            "2026-10-08T00:00:00",
            474,
            425
        ));
        assert!(!a_is_newer(
            MergeOrder::ByTimestamp,
            "2026-10-08T00:00:00",
            "2026-10-08T00:00:00",
            425,
            474
        ));
        // Semantic direction overrides both.
        assert!(a_is_newer(
            MergeOrder::ANewer,
            "2026-01-01T00:00:00",
            "2026-12-31T00:00:00",
            1,
            9999
        ));
        assert!(!a_is_newer(
            MergeOrder::BNewer,
            "2026-12-31T00:00:00",
            "2026-01-01T00:00:00",
            9999,
            1
        ));
    }

    #[test]
    fn commit_guard_ignores_phone_numbers() {
        // Phone numbers are long digit runs; they must not look like commits.
        assert!(commit_shas("Telefono: 0900000001 y 0900000002").is_empty());
        // Real abbreviated commits still match.
        let s = commit_shas("Commit fa48b4f subido a main");
        assert_eq!(s.len(), 1);
        assert!(s.contains("fa48b4f"));
    }

    #[test]
    fn compactor_refuses_distinct_commits() {
        let a = point(
            "a",
            "fact",
            "Dell G15 Fan Control actualizado en GitHub",
            "Commit fa48b4f subido a main, desacople de CPU a balanceado",
            &["dell-g15-fan-control"],
        );
        let b = point(
            "b",
            "fact",
            "Dell G15 Fan Control actualizado y publicado en GitHub",
            "Commit 9c1e2ab con correccion de persistencia de perfil termico",
            &["dell-g15-fan-control"],
        );
        assert_eq!(
            KaedeMemory::compact_verdict(&a, &b, 0.89, &ents(&["dell-g15-fan-control"]), &ents(&["dell-g15-fan-control"])),
            None
        );
    }

    #[test]
    fn workflow_preflight_filters_low_score_false_positives_without_overlap() {
        let mut wf = RecallHit {
            id: "wf-twintail".into(),
            kind: "workflow".into(),
            score: 0.359,
            base: 0.359,
            text: "Pasos de Twintail Launcher".into(),
            summary: "Workflow: Twintail Launcher no actualiza Genshin".into(),
            entities: vec!["twintail".into(), "genshin".into()],
            payload: json!({ "tags": ["gaming", "launcher"] })
                .as_object()
                .cloned()
                .unwrap(),
            via: "vec".into(),
        };
        assert!(!workflow_preflight_passes(
            "falta implementar más, el monitor de recursos ahí integrado no funciona",
            &[],
            &wf
        ));
        assert!(workflow_preflight_passes(
            "Twintail no actualiza el juego",
            &["twintail".into()],
            &wf
        ));
        wf.score = 0.48;
        assert!(workflow_preflight_passes("consulta genérica", &[], &wf));
    }

    #[test]
    fn workflow_preflight_ignores_generic_workflow_tag_and_substring_matches() {
        // Regression: every workflow used to carry the tag "workflow", and tag_overlap used
        // `query.contains(tag)`, so any prompt mentioning "workflow" matched every workflow.
        let wf = RecallHit {
            id: "wf-mockups".into(),
            kind: "workflow".into(),
            score: 0.42,
            base: 0.42,
            text: "Pasos para mockups HTML".into(),
            summary: "Workflow: Throwaway HTML mockups (6 steps, rev 3)".into(),
            entities: vec!["html".into()],
            payload: json!({ "tags": ["workflow", "design"] })
                .as_object()
                .cloned()
                .unwrap(),
            via: "vec".into(),
        };
        // 0.42 is below the no-overlap threshold (0.44) and the generic tag must not lower it.
        assert!(!workflow_preflight_passes(
            "no me convence la arquitectura de los workflows, como funciona tu agent?",
            &[],
            &wf
        ));
        // A real tag token still counts.
        assert!(workflow_preflight_passes("quiero un mockup de design", &[], &wf));
        // Deprecated nodes never surface.
        let mut dead = wf.clone();
        dead.score = 0.9;
        dead.payload.insert("deprecated".into(), json!(true));
        assert!(!workflow_preflight_passes("mockup design", &[], &dead));
    }

    #[tokio::test]
    async fn preflight_normalizes_json_reuses_cache_and_stays_header_only() {
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let mem = KaedeMemory::with_components(cfg, backend, embedder);

        let body_sentinel = "DETAILED_BODY_ONLY_SENTINEL_XYZ";
        let written = mem
            .write_node(WriteRequest {
                kind: "procedure".into(),
                text: format!("Step details {body_sentinel} for processing JSON payload items."),
                summary: Some("JSON payload procedure".into()),
                scope: "global".into(),
                project: None,
                tags: vec!["json".into()],
                entities: vec!["json".into()],
                links: vec![],
                supersedes_id: None,
                source: Some("test".into()),
            })
            .await
            .unwrap();

        let pretty = "process json payload:\n```json\n{\n  \"alpha\": 1,\n  \"beta\": [ 2 , 3 ]\n}\n```";
        let compact = "process json payload:\n```json\n{\"alpha\":1,\"beta\":[2,3]}\n```";
        let pf_pretty = mem.preflight("user", pretty, None).await;
        let pf_compact = mem.preflight("user", compact, None).await;

        assert_eq!(pf_pretty.as_ref().map(|p| &p.block), pf_compact.as_ref().map(|p| &p.block));
        assert_eq!(mem.cache.lock().await.entries.len(), 1);

        // render_headers never expands bodies, even for high-score procedures/facts.
        let sample_hits = vec![RecallHit {
            id: written.id.clone(),
            kind: "procedure".into(),
            score: 0.95,
            base: 0.95,
            text: format!("Long body {body_sentinel}"),
            summary: "JSON payload procedure".into(),
            entities: vec!["json".into()],
            payload: Map::new(),
            via: "search".into(),
        }];
        let header_block = KaedeMemory::render_headers(&sample_hits, 1800);
        assert!(header_block.contains("JSON payload procedure"));
        assert!(!header_block.contains(body_sentinel));
        assert!(header_block.contains("memory_recall(ids="));

        // Search render keeps procedure header-only, while explicit id lookup opens full body.
        let search_block = KaedeMemory::render(&sample_hits, 1800);
        assert!(!search_block.contains(body_sentinel));
        let full_by_id = mem
            .recall(&RecallRequest {
                ids: Some(vec![written.id]),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(full_by_id.contains(body_sentinel));
    }
}
