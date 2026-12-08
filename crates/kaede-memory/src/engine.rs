use crate::backend::{EmbeddedBackend, QdrantBackend, VectorBackend};
use crate::embeddings::{EmbedKind, Embedder, build_embedder};
use crate::entities::{
    BONUS_FLOOR, DEFAULT_MAX_ENTITY_SHARE, EntityRegistry, entity_bonus, extract_identifiers,
    merge_entities, normalize_entity,
};
use crate::ids::{content_hash, point_id_for};
use crate::types::{
    BackendFilter, BackendPoint, DeleteHit, DeleteRequest, MemoryKind, MemoryStats, RecallHit,
    RecallRequest, UpdateRequest, WriteRequest, WriteResult,
};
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
const PROCEDURE_FULL_SCORE: f32 = 0.42;
const EXACT_BONUS: f32 = 0.08;
const ENTITY_SLOT_MIN_BASE: f32 = 0.33;
const SWAP_GAP: f32 = 0.12;
const SWAP_TIE: f32 = 0.01;
const SUPERSEDE_THRESHOLD: f32 = 0.92;
const COMPACT_THRESHOLD: f32 = 0.88;
const PREFLIGHT_SCORE_NO_ENTITY: f32 = 0.40;
const PREFLIGHT_SCORE_ENTITY: f32 = 0.37;
const PREFLIGHT_BASE_ENTITY: f32 = 0.33;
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
}

struct CachedPreflight {
    inserted: Instant,
    output: Option<PreflightOutput>,
}

struct PreflightCache {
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

    fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }
}

/// Embedded Memory OS service built directly into Kaede Agent.
pub struct KaedeMemory {
    cfg: MemoryConfig,
    backend: Arc<dyn VectorBackend>,
    embedder: Arc<dyn Embedder>,
    registry: Arc<Mutex<EntityRegistry>>,
    ready: Arc<Mutex<bool>>,
    cache: Arc<Mutex<PreflightCache>>,
    http: reqwest::Client,
}

impl KaedeMemory {
    pub fn open(
        cfg: MemoryConfig,
        memory_db_path: &Path,
        qdrant_api_key: String,
        embed_api_key: String,
    ) -> anyhow::Result<Self> {
        let backend: Arc<dyn VectorBackend> = if cfg.backend.eq_ignore_ascii_case("embedded") {
            Arc::new(EmbeddedBackend::open(memory_db_path)?)
        } else {
            Arc::new(QdrantBackend::new(cfg.qdrant_url.clone(), qdrant_api_key))
        };
        let embedder: Arc<dyn Embedder> = Arc::from(build_embedder(&cfg, embed_api_key));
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
        })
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

    /// Pre-turn deterministic preflight with O(1) density guard and in-memory TTL cache.
    pub async fn preflight(
        &self,
        last_role: &str,
        user_message: &str,
    ) -> Option<PreflightOutput> {
        if !self.cfg.enabled || !self.cfg.preflight_enabled {
            return None;
        }
        if last_role != "user" {
            return None;
        }
        let text = user_message.trim();
        if text.chars().count() < 25 {
            return None;
        }
        let tokens_count = text.split_whitespace().count();
        let structural = extract_identifiers(text);
        let has_path_or_digit = text.bytes().any(|b| b == b'/' || b.is_ascii_digit());
        if tokens_count < 5 && structural.is_empty() && !has_path_or_digit {
            return None;
        }

        let cache_key = format!(
            "{}:{}:{}",
            self.cfg.preflight_limit, self.cfg.preflight_max_chars, text
        );
        if let Some(cached) = self.cache.lock().await.get(&cache_key) {
            return cached;
        }

        let req = RecallRequest {
            query: Some(text.to_string()),
            limit: self.cfg.preflight_limit,
            max_chars: self.cfg.preflight_max_chars,
            ..Default::default()
        };
        let Ok((hits, block)) = self.recall_with_hits(&req).await else {
            return None;
        };

        let matched_entities = self.registry.lock().await.match_query(text);
        let top = hits.first();
        let top_score = top.map_or(0.0, |h| h.score);
        let top_base = top.map_or(0.0, |h| h.base);
        let passes = if !matched_entities.is_empty() {
            top_score >= PREFLIGHT_SCORE_ENTITY && top_base >= PREFLIGHT_BASE_ENTITY
        } else {
            top_score >= PREFLIGHT_SCORE_NO_ENTITY
        };

        let output = if passes && !block.is_empty() {
            Some(PreflightOutput {
                block,
                top_score,
                top_base,
                entities: matched_entities,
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
        let max_chars = req.max_chars.clamp(500, 8000);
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
            let block = Self::render(&hits, max_chars);
            return Ok((hits, block));
        }

        let Some(ref query_raw) = req.query else {
            return Ok((Vec::new(), String::new()));
        };
        let query = query_raw.trim();
        if query.is_empty() {
            return Ok((Vec::new(), String::new()));
        }

        let query_entities = self.registry.lock().await.match_query(query);
        let dense_vec = self.embedder.embed_one(query, EmbedKind::Query).await?;
        let limit = req.limit.clamp(1, 20);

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
            for p in self.expand_graph(&start_ids, walk_depth).await? {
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

        let mut supersedes_id = req.supersedes_id.clone();
        if kind == "fact" && supersedes_id.is_none() && !entities.is_empty() {
            supersedes_id = self
                .find_similar_fact(&vector, &entities, &scope, req.project.as_deref())
                .await?;
        }

        self.backend
            .upsert(&self.cfg.collection, &point_id, vector, payload)
            .await?;

        if let Some(ref old_id) = supersedes_id {
            let _ = self.supersede(old_id, &point_id).await;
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

        self.registry.lock().await.add(&entities);
        self.invalidate_caches().await;

        Ok(WriteResult {
            id: point_id,
            kind,
            duplicate: false,
            superseded: supersedes_id,
            entities,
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
            self.registry.lock().await.add(&list);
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
                    req.limit.clamp(1, 50),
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

    /// Offline maintenance: supersede duplicate active facts/problems (>= 0.88) sharing entity and scope.
    pub async fn compact_offline(&self, dry_run: bool) -> anyhow::Result<Vec<(String, String, f32)>> {
        self.ensure_ready().await?;
        let filter = BackendFilter {
            kinds: vec!["fact".into(), "problem".into()],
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
            let ei = Self::entity_set(&all[i].payload);
            if ei.is_empty() {
                continue;
            }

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
                if ei != Self::entity_set(&all[j].payload) {
                    continue;
                }
                let sim = Self::cosine(vi, vj);
                if sim >= COMPACT_THRESHOLD {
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
                    let (older, newer) = if ci <= cj {
                        (&all[i].id, &all[j].id)
                    } else {
                        (&all[j].id, &all[i].id)
                    };
                    already_superseded.insert(older.clone());
                    merged.push((older.clone(), newer.clone(), sim));
                    if !dry_run {
                        let _ = self.supersede(older, newer).await;
                    }
                }
            }
        }
        if !dry_run && !merged.is_empty() {
            self.invalidate_caches().await;
        }
        Ok(merged)
    }

    async fn invalidate_caches(&self) {
        self.cache.lock().await.clear();
        if !self.cfg.invalidate_url.trim().is_empty()
            && self.cfg.embed_provider.eq_ignore_ascii_case("http")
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

    async fn find_similar_fact(
        &self,
        vector: &[f32],
        entities: &[String],
        scope: &str,
        project: Option<&str>,
    ) -> anyhow::Result<Option<String>> {
        let filter = BackendFilter {
            kinds: vec!["fact".to_string()],
            scope: Some(scope.to_string()),
            project: project.map(str::to_string),
            project_is_empty: project.is_none(),
            status: Some("active".to_string()),
            entities: entities.to_vec(),
            must_not_deprecated: true,
            ..Default::default()
        };
        let wanted: HashSet<&str> = entities.iter().map(String::as_str).collect();
        for p in self
            .backend
            .query_points(&self.cfg.collection, vector, Some(&filter), 3, None)
            .await?
        {
            if p.score < SUPERSEDE_THRESHOLD {
                continue;
            }
            let prev = Self::entity_set(&p.payload);
            let prev_refs: HashSet<&str> = prev.iter().map(String::as_str).collect();
            if prev_refs == wanted {
                return Ok(Some(p.id));
            }
        }
        Ok(None)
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

    async fn link(&self, from_id: &str, rel: &str, to_id: &str) -> anyhow::Result<()> {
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

    fn render(hits: &[RecallHit], max_chars: usize) -> String {
        if hits.is_empty() {
            return String::new();
        }
        let dual = hits.len() >= 2 && Self::dual_open(&hits[0], &hits[1]);
        let per_body = if dual {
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
            let opens_body = (index == 0 && hit.score >= FULL_TEXT_MIN_SCORE)
                || (index == 1
                    && (dual || (hit.kind == "procedure" && hit.score >= PROCEDURE_FULL_SCORE)));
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

    fn to_hit(p: BackendPoint, via: &str) -> RecallHit {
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

    fn is_dead(payload: &Map<String, Value>) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::LexicalEmbedder;
    use uuid::Uuid;

    #[tokio::test]
    async fn embedded_memory_write_recall_update_delete_and_preflight_cycle() {
        let tmp = std::env::temp_dir().join(format!("kaede-mem-{}.db", Uuid::new_v4()));
        let cfg = MemoryConfig {
            backend: "embedded".into(),
            embed_provider: "lexical".into(),
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(EmbeddedBackend::open(&tmp).unwrap());
        let embedder = Arc::new(LexicalEmbedder::new(256));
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
            mem.preflight("tool", "why did rpi NAT rules vanish after reboot")
                .await
                .is_none()
        );
        // Short confirmation must be skipped.
        assert!(mem.preflight("user", "ok do it").await.is_none());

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

        let _ = std::fs::remove_file(&tmp);
    }
}
