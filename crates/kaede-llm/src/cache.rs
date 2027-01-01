//! Exact-match response cache for LLM completions.
//!
//! Inspired by GPTCache (Bang, NLP-OSS 2023, <https://aclanthology.org/2023.nlposs-1.24/>),
//! but deliberately restricted to the **exact-match** tier: the cache key is a
//! SHA-256 over the fully rendered request payload, so a hit can only ever
//! return the answer that was produced for a byte-identical request. There is
//! no embedding / similarity search, therefore no risk of serving the answer
//! to a different question.
//!
//! What goes into the key: model, messages (role, content, reasoning, tool
//! calls, tool_call_id, name), tool definitions, temperature, max_tokens and
//! reasoning effort. Anything that changes the request changes the key.
//!
//! What is stored: the assembled `CompletionResult` (content, reasoning, tool
//! calls, finish reason) plus the original usage metrics. On a hit the usage is
//! zeroed so a replayed answer is never billed twice in the session totals.

use crate::types::CompletionResult;
use kaede_core::config::CacheConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bump when the key derivation or the stored shape changes, so stale entries
/// from an older build are never replayed.
const CACHE_FORMAT_VERSION: u32 = 1;

/// One cached answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheEntry {
    /// Unix seconds when the entry was stored.
    created_at: u64,
    /// Monotonic counter used for LRU ordering (higher = more recently used).
    last_used: u64,
    /// Number of times this entry was served.
    hits: u64,
    /// The stored completion (usage is zeroed on replay).
    result: CompletionResult,
}

/// On-disk shape of the cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheFile {
    version: u32,
    entries: HashMap<String, CacheEntry>,
}

/// Exact-match response cache with TTL + LRU eviction and optional persistence.
pub struct ResponseCache {
    cfg: CacheConfig,
    path: Option<PathBuf>,
    inner: Mutex<Inner>,
    persist_lock: Arc<Mutex<()>>,
    saved_seq: Arc<Mutex<u64>>,
}

struct Inner {
    entries: HashMap<String, CacheEntry>,
    clock: u64,
    hits: u64,
    misses: u64,
    stores: u64,
    evictions: u64,
    dirty: bool,
    dirty_seq: u64,
}

impl ResponseCache {
    /// Build a cache from configuration. `path` is where the cache is persisted
    /// when `cfg.persist` is true (`None` = memory only).
    pub fn new(cfg: CacheConfig, path: Option<PathBuf>) -> Self {
        let mut inner = Inner {
            entries: HashMap::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            stores: 0,
            evictions: 0,
            dirty: false,
            dirty_seq: 0,
        };
        if cfg.persist
            && let Some(ref p) = path
            && let Some(loaded) = load_file(p)
        {
            inner.clock = loaded.values().map(|e| e.last_used).max().unwrap_or(0);
            inner.entries = loaded;
        }
        let persist_path = if cfg.persist { path } else { None };
        let cache = Self {
            cfg,
            path: persist_path,
            inner: Mutex::new(inner),
            persist_lock: Arc::new(Mutex::new(())),
            saved_seq: Arc::new(Mutex::new(0)),
        };
        cache.purge_expired();
        cache
    }

    /// True when the cache is switched on. The exact-match cache is a core,
    /// always-on feature of the agent: this is always `true`.
    pub fn enabled(&self) -> bool {
        true
    }

    /// Whether a request with this temperature is eligible for caching.
    /// High-temperature sampling is meant to vary, so it is never cached.
    pub fn temperature_eligible(&self, temperature: f32) -> bool {
        temperature <= self.cfg.max_temperature
    }

    /// Look up an exact key. Returns `None` on miss or when the entry expired.
    pub fn get(&self, key: &str) -> Option<CompletionResult> {
        let now = now_secs();
        let mut inner = self.inner.lock().ok()?;
        let expired = match inner.entries.get(key) {
            Some(entry) => self.is_expired(entry, now),
            None => {
                inner.misses = inner.misses.saturating_add(1);
                return None;
            }
        };
        if expired {
            inner.entries.remove(key);
            inner.dirty = true;
            inner.misses = inner.misses.saturating_add(1);
            return None;
        }
        inner.clock = inner.clock.saturating_add(1);
        let clock = inner.clock;
        let entry = inner.entries.get_mut(key)?;
        entry.last_used = clock;
        entry.hits = entry.hits.saturating_add(1);
        let mut result = entry.result.clone();
        inner.hits = inner.hits.saturating_add(1);
        inner.dirty = true;
        drop(inner);
        // A replayed answer costs no provider tokens: never bill it twice.
        result.usage = Default::default();
        Some(result)
    }

    /// Store an answer under an exact key. Oversized answers are skipped.
    pub fn put(&self, key: String, result: &CompletionResult) {
        if self.cfg.max_entries == 0 {
            return;
        }
        if result.finish_reason == "degenerate_reasoning"
            || (result.content.trim().is_empty()
                && result.reasoning.trim().is_empty()
                && result.tool_calls.is_empty())
        {
            return;
        }
        if self.cfg.max_entry_bytes > 0 {
            let approx = result.content.len()
                + result.reasoning.len()
                + result
                    .tool_calls
                    .iter()
                    .map(|c| c.name.len() + c.arguments.len() + c.id.len())
                    .sum::<usize>();
            if approx > self.cfg.max_entry_bytes {
                return;
            }
        }
        let now = now_secs();
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.clock = inner.clock.saturating_add(1);
        let clock = inner.clock;
        inner.entries.insert(
            key,
            CacheEntry {
                created_at: now,
                last_used: clock,
                hits: 0,
                result: result.clone(),
            },
        );
        inner.stores = inner.stores.saturating_add(1);
        inner.dirty = true;
        inner.dirty_seq = inner.dirty_seq.saturating_add(1);
        let seq = inner.dirty_seq;
        self.evict_locked(&mut inner, now);
        let snapshot = self.snapshot_locked(&inner);
        drop(inner);
        self.persist_async(snapshot, seq);
    }

    /// Drop every entry (used by `/cache clear` style operations and tests).
    pub fn clear(&self) {
        let seq = if let Ok(mut inner) = self.inner.lock() {
            inner.entries.clear();
            inner.dirty = true;
            inner.dirty_seq = inner.dirty_seq.saturating_add(1);
            inner.dirty_seq
        } else {
            0
        };
        self.persist_sync(
            Some(CacheFile {
                version: CACHE_FORMAT_VERSION,
                entries: HashMap::new(),
            }),
            seq,
        );
    }

    /// Remove expired entries and enforce the entry ceiling.
    pub fn purge_expired(&self) {
        let now = now_secs();
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let before = inner.entries.len();
        inner.entries.retain(|_, e| !self.is_expired(e, now));
        let removed = before.saturating_sub(inner.entries.len());
        let mut seq = inner.dirty_seq;
        if removed > 0 {
            inner.dirty = true;
            inner.dirty_seq = inner.dirty_seq.saturating_add(1);
            seq = inner.dirty_seq;
        }
        self.evict_locked(&mut inner, now);
        let snapshot = self.snapshot_locked(&inner);
        drop(inner);
        if removed > 0 {
            self.persist_sync(snapshot, seq);
        }
    }

    /// Flush the cache to disk if it has unsaved changes.
    pub fn flush(&self) {
        let (snapshot, seq) = match self.inner.lock() {
            Ok(inner) if inner.dirty => (self.snapshot_locked(&inner), inner.dirty_seq),
            _ => return,
        };
        self.persist_sync(snapshot, seq);
    }

    /// `(entries, hits, misses, stores, evictions)` counters for telemetry.
    pub fn stats(&self) -> CacheStats {
        match self.inner.lock() {
            Ok(inner) => CacheStats {
                entries: inner.entries.len(),
                hits: inner.hits,
                misses: inner.misses,
                stores: inner.stores,
                evictions: inner.evictions,
            },
            Err(_) => CacheStats::default(),
        }
    }

    fn is_expired(&self, entry: &CacheEntry, now: u64) -> bool {
        self.cfg.ttl_secs > 0 && now.saturating_sub(entry.created_at) > self.cfg.ttl_secs
    }

    fn evict_locked(&self, inner: &mut Inner, now: u64) {
        inner.entries.retain(|_, e| !self.is_expired(e, now));
        while inner.entries.len() > self.cfg.max_entries {
            let victim = inner
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            match victim {
                Some(k) => {
                    inner.entries.remove(&k);
                    inner.evictions = inner.evictions.saturating_add(1);
                }
                None => break,
            }
        }
    }

    fn snapshot_locked(&self, inner: &Inner) -> Option<CacheFile> {
        if self.path.is_none() {
            return None;
        }
        Some(CacheFile {
            version: CACHE_FORMAT_VERSION,
            entries: inner.entries.clone(),
        })
    }

    fn persist_sync(&self, snapshot: Option<CacheFile>, seq: u64) {
        let (Some(path), Some(file)) = (self.path.clone(), snapshot) else {
            return;
        };
        let wrote = Self::write_snapshot(&path, &file, seq, &self.persist_lock, &self.saved_seq);
        if wrote && let Ok(mut inner) = self.inner.lock() && inner.dirty_seq <= seq {
            inner.dirty = false;
        }
    }

    fn persist_async(&self, snapshot: Option<CacheFile>, seq: u64) {
        let (Some(path), Some(file)) = (self.path.clone(), snapshot) else {
            return;
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let persist_lock = Arc::clone(&self.persist_lock);
            let saved_seq = Arc::clone(&self.saved_seq);
            handle.spawn_blocking(move || {
                Self::write_snapshot(&path, &file, seq, &persist_lock, &saved_seq);
            });
            return;
        }
        self.persist_sync(Some(file), seq);
    }

    fn write_snapshot(
        path: &Path,
        file: &CacheFile,
        seq: u64,
        persist_lock: &Mutex<()>,
        saved_seq: &Mutex<u64>,
    ) -> bool {
        let _guard = persist_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let last = saved_seq.lock().unwrap_or_else(|e| e.into_inner());
            if seq < *last {
                return false;
            }
        }
        if let Err(err) = save_file(path, file) {
            tracing::warn!(error = %err, path = %path.display(), "failed to persist response cache");
            return false;
        }
        let mut last = saved_seq.lock().unwrap_or_else(|e| e.into_inner());
        if seq > *last {
            *last = seq;
        }
        true
    }
}

/// Cache counters exposed for logging and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    pub evictions: u64,
}

/// Deterministic cache key: SHA-256 over the canonical JSON of the rendered
/// request payload. Any byte change in the payload yields a different key.
pub fn cache_key(payload: &serde_json::Value) -> String {
    let canonical = canonical_json(payload);
    let mut hasher = Sha256::new();
    hasher.update(CACHE_FORMAT_VERSION.to_le_bytes());
    hasher.update(canonical.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Serialize JSON with object keys sorted, so key order in the payload never
/// changes the cache key.
fn canonical_json(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (idx, key) in keys.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::Value::String((*key).clone()).to_string());
                out.push(':');
                out.push_str(&canonical_json(&map[*key]));
            }
            out.push('}');
            out
        }
        serde_json::Value::Array(items) => {
            let mut out = String::from("[");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json(item));
            }
            out.push(']');
            out
        }
        other => other.to_string(),
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load_file(path: &Path) -> Option<HashMap<String, CacheEntry>> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut file: CacheFile = serde_json::from_str(&raw).ok()?;
    if file.version != CACHE_FORMAT_VERSION {
        return None;
    }
    file.entries.retain(|_, entry| {
        let r = &entry.result;
        r.finish_reason != "degenerate_reasoning"
            && (!r.content.trim().is_empty()
                || !r.reasoning.trim().is_empty()
                || !r.tool_calls.is_empty())
    });
    Some(file.entries)
}

fn save_file(path: &Path, file: &CacheFile) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let raw = serde_json::to_string(file)?;
    std::fs::write(&tmp, raw)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaede_core::protocol::{ToolCallRecord, UsageMetrics};
    use serde_json::json;

    fn cfg() -> CacheConfig {
        CacheConfig {
            ttl_secs: 3600,
            max_entries: 4,
            max_entry_bytes: 0,
            persist: false,
            max_temperature: 0.5,
        }
    }

    fn answer(text: &str) -> CompletionResult {
        CompletionResult {
            content: text.to_string(),
            reasoning: "why".to_string(),
            tool_calls: vec![ToolCallRecord {
                id: "call_1".into(),
                name: "read_file".into(),
                arguments: "{\"path\":\"a.rs\"}".into(),
            }],
            usage: UsageMetrics {
                input_tokens: 100,
                output_tokens: 20,
                ..Default::default()
            },
            finish_reason: "stop".into(),
        }
    }

    #[test]
    fn key_is_stable_and_sensitive_to_any_payload_change() {
        let a = json!({"model":"m","messages":[{"role":"user","content":"hola"}],"temperature":0.2});
        let b = json!({"temperature":0.2,"messages":[{"content":"hola","role":"user"}],"model":"m"});
        assert_eq!(cache_key(&a), cache_key(&b), "key order must not matter");

        let c = json!({"model":"m","messages":[{"role":"user","content":"hola!"}],"temperature":0.2});
        assert_ne!(cache_key(&a), cache_key(&c));

        let d = json!({"model":"m","messages":[{"role":"user","content":"hola"}],"temperature":0.3});
        assert_ne!(cache_key(&a), cache_key(&d));
    }

    #[test]
    fn hit_returns_the_saved_answer_with_zeroed_usage() {
        let cache = ResponseCache::new(cfg(), None);
        let key = "k1".to_string();
        assert!(cache.get(&key).is_none());
        cache.put(key.clone(), &answer("respuesta"));
        let hit = cache.get(&key).expect("expected a cache hit");
        assert_eq!(hit.content, "respuesta");
        assert_eq!(hit.reasoning, "why");
        assert_eq!(hit.tool_calls.len(), 1);
        assert_eq!(hit.finish_reason, "stop");
        assert_eq!(hit.usage.input_tokens, 0, "replayed answers are not billed");
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.stores, 1);
    }

    #[test]
    fn lru_evicts_the_least_recently_used_entry() {
        let cache = ResponseCache::new(cfg(), None);
        for i in 0..4 {
            cache.put(format!("k{i}"), &answer(&format!("a{i}")));
        }
        // Touch k0 so k1 becomes the oldest.
        assert!(cache.get("k0").is_some());
        cache.put("k4".to_string(), &answer("a4"));
        assert!(cache.get("k1").is_none(), "k1 should have been evicted");
        assert!(cache.get("k0").is_some());
        assert!(cache.get("k4").is_some());
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn expired_entries_are_not_served() {
        let mut c = cfg();
        c.ttl_secs = 1;
        let cache = ResponseCache::new(c, None);
        cache.put("k".to_string(), &answer("x"));
        {
            let mut inner = cache.inner.lock().unwrap();
            inner.entries.get_mut("k").unwrap().created_at = now_secs().saturating_sub(10);
        }
        assert!(cache.get("k").is_none());
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn oversized_answers_are_not_cached() {
        let mut c = cfg();
        c.max_entry_bytes = 8;
        let cache = ResponseCache::new(c, None);
        cache.put("k".to_string(), &answer("una respuesta larga"));
        assert!(cache.get("k").is_none());
        assert_eq!(cache.stats().stores, 0);
    }

    #[test]
    fn empty_and_degenerate_answers_are_not_cached() {
        let cache = ResponseCache::new(cfg(), None);
        cache.put("empty".to_string(), &CompletionResult::default());
        let deg = CompletionResult {
            reasoning: "repeat".to_string(),
            finish_reason: "degenerate_reasoning".to_string(),
            ..Default::default()
        };
        cache.put("deg".to_string(), &deg);
        assert!(cache.get("empty").is_none());
        assert!(cache.get("deg").is_none());
        assert_eq!(cache.stats().stores, 0);
    }

    #[test]
    fn cache_is_always_on_and_cannot_be_disabled() {
        let cache = ResponseCache::new(cfg(), None);
        assert!(cache.enabled(), "exact-match cache is a core feature, never optional");
        cache.put("k".to_string(), &answer("x"));
        assert!(cache.get("k").is_some());
    }

    #[test]
    fn high_temperature_requests_are_not_eligible() {
        let cache = ResponseCache::new(cfg(), None);
        assert!(cache.temperature_eligible(0.2));
        assert!(cache.temperature_eligible(0.5));
        assert!(!cache.temperature_eligible(0.9));
    }

    #[test]
    fn cache_survives_a_restart_when_persisted() {
        let dir = std::env::temp_dir().join(format!("kaede-cache-{}", uuid::Uuid::new_v4()));
        let path = dir.join("response-cache.json");
        let mut c = cfg();
        c.persist = true;
        {
            let cache = ResponseCache::new(c.clone(), Some(path.clone()));
            cache.put("k".to_string(), &answer("persistida"));
            cache.flush();
        }
        let reopened = ResponseCache::new(c, Some(path.clone()));
        let hit = reopened.get("k").expect("entry should survive restart");
        assert_eq!(hit.content, "persistida");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
