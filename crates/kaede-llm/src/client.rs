use crate::cache::{ResponseCache, cache_key};
use kaede_core::json_minify::{minify_json, minify_json_in_text};
use crate::reasoning::{
    ModelReasoningCaps, REASONING_EFFORT_LADDER, ReasoningParamStyle, caps_from_model_entry,
    highest_non_none, is_reasoning_param_error, ladder_from_ceiling, normalized_reasoning_effort,
    parse_allowed_efforts_from_error, parse_warning_served_effort,
};
use crate::types::{ChatMessage, CompletionRequest, CompletionResult, ToolDefinition};
use anyhow::{Context, bail};
use futures::StreamExt;
use kaede_core::config::{CacheConfig, ProviderConfig};
use kaede_core::protocol::{ToolCallRecord, UsageMetrics};
use reqwest::Client;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, mpsc};

/// Cancellation handle allowing active turn redirection or `/abort` to interrupt in-flight LLM HTTP calls immediately.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Resolves immediately once triggered (registers listener before polling flag to prevent lost wakeups).
    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

/// Outcome of a cancellable LLM streaming request.
#[derive(Debug, Clone)]
pub enum StreamOutcome {
    Completed(CompletionResult),
    Cancelled(CompletionResult),
}

/// Streaming deltas and transient retry notices emitted while an LLM completion is in flight.
#[derive(Debug, Clone)]
pub enum StreamObserver {
    Reasoning(String),
    Text(String),
    Retry { attempt: u32, max_attempts: u32, wait_secs: u64, reason: String },
}

#[derive(Clone)]
pub struct LlmClient {
    client: Client,
    endpoints: Vec<EndpointSpec>,
    timeout: Duration,
    /// Exact-match response cache. Always on: it is a core feature of the agent,
    /// not an opt-in extra.
    cache: Arc<ResponseCache>,
    /// Per-model reasoning capabilities detected dynamically from the API.
    reasoning_caps: Arc<RwLock<HashMap<String, ModelReasoningCaps>>>,
}

#[derive(Clone)]
struct EndpointSpec {
    name: String,
    base_url: String,
    api_key: String,
    default_model: String,
}

impl LlmClient {
    pub fn new(
        cfg: &ProviderConfig,
        primary_key: String,
        fallback_keys: Vec<String>,
    ) -> anyhow::Result<Self> {
        Self::new_with_cache(cfg, primary_key, fallback_keys, CacheConfig::default(), None)
    }

    /// Build a client with an explicit cache policy and persistence path.
    /// The cache itself is never optional; only its retention policy is tunable.
    pub fn new_with_cache(
        cfg: &ProviderConfig,
        primary_key: String,
        fallback_keys: Vec<String>,
        cache_cfg: CacheConfig,
        cache_path: Option<std::path::PathBuf>,
    ) -> anyhow::Result<Self> {
        let timeout = Duration::from_secs(cfg.timeout_secs.max(15));
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .pool_idle_timeout(Duration::from_secs(45))
            .timeout(timeout)
            .build()
            .context("failed to initialize HTTP client for LLM")?;

        let mut endpoints = vec![EndpointSpec {
            name: cfg.name.clone(),
            base_url: cfg.base_url.trim_end_matches('/').to_string(),
            api_key: primary_key,
            default_model: cfg.model.clone(),
        }];

        for (idx, fb) in cfg.fallbacks.iter().enumerate() {
            if fb.base_url.trim().is_empty() || fb.model.trim().is_empty() {
                continue;
            }
            let key = fallback_keys.get(idx).cloned().unwrap_or_default();
            endpoints.push(EndpointSpec {
                name: fb.name.clone(),
                base_url: fb.base_url.trim_end_matches('/').to_string(),
                api_key: key,
                default_model: fb.model.clone(),
            });
        }

        Ok(Self {
            client,
            endpoints,
            timeout,
            cache: Arc::new(ResponseCache::new(cache_cfg, cache_path)),
            reasoning_caps: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Shared exact-match response cache (always active).
    pub fn cache(&self) -> &Arc<ResponseCache> {
        &self.cache
    }

    pub fn primary_model(&self) -> &str {
        &self.endpoints[0].default_model
    }

    /// Retrieve cached reasoning capabilities for `model`, if any.
    pub fn get_reasoning_caps(&self, model: &str) -> Option<ModelReasoningCaps> {
        self.reasoning_caps.read().ok()?.get(model).cloned()
    }

    /// Store reasoning capabilities for `model` in the client cache.
    pub fn set_reasoning_caps(&self, caps: ModelReasoningCaps) {
        if let Ok(mut guard) = self.reasoning_caps.write() {
            guard.insert(caps.model.clone(), caps);
        }
    }

    /// Remove cached reasoning capabilities for `model` so the next check re-probes the API.
    pub fn invalidate_reasoning_caps(&self, model: &str) {
        if let Ok(mut guard) = self.reasoning_caps.write() {
            guard.remove(model);
        }
    }

    /// Bulk-load previously persisted reasoning capabilities.
    pub fn load_reasoning_caps_map(&self, map: HashMap<String, ModelReasoningCaps>) {
        if let Ok(mut guard) = self.reasoning_caps.write() {
            guard.extend(map);
        }
    }

    /// Snapshot all cached reasoning capabilities for persistence.
    pub fn export_reasoning_caps_map(&self) -> HashMap<String, ModelReasoningCaps> {
        self.reasoning_caps
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Preferred wire format for `model` based on detected capabilities.
    pub fn reasoning_param_style(&self, model: &str) -> ReasoningParamStyle {
        self.get_reasoning_caps(model)
            .map(|c| c.param_style)
            .unwrap_or(ReasoningParamStyle::Nested)
    }

    /// True if the provider rejected `reasoning_content` on assistant input messages for `model`.
    pub fn strips_reasoning_history(&self, model: &str) -> bool {
        self.get_reasoning_caps(model)
            .is_some_and(|c| c.strip_reasoning_history)
    }

    /// Remember that `model`'s API rejects `reasoning_content` on input assistant messages.
    pub fn mark_strip_reasoning_history(&self, model: &str) {
        let now = now_unix_secs();
        if let Ok(mut guard) = self.reasoning_caps.write() {
            let entry = guard
                .entry(model.to_string())
                .or_insert_with(|| ModelReasoningCaps::fallback(model, true, now, None));
            entry.strip_reasoning_history = true;
            entry.checked_at = now;
        }
    }

    /// Dynamically detect the reasoning modes supported by `model` on the primary API.
    ///
    /// Queries `GET {base_url}/models` for capability and `supported_parameters`
    /// metadata first, then probes from the highest tier (`max`) downward on
    /// `/chat/completions` when the API does not enumerate effort values directly.
    /// Probe calls always bypass the response cache.
    pub async fn detect_reasoning_caps(
        &self,
        model: &str,
        config_supports_reasoning: bool,
    ) -> ModelReasoningCaps {
        let now = now_unix_secs();
        if !config_supports_reasoning {
            let caps = ModelReasoningCaps::fallback(model, false, now, Some("disabled in config".into()));
            self.set_reasoning_caps(caps.clone());
            return caps;
        }
        let ep = &self.endpoints[0];
        let mut meta_supports: Option<bool> = None;
        let mut param_style = ReasoningParamStyle::Nested;
        let mut explicit_enum: Option<Vec<String>> = None;

        // 1. Inspect live `/models` metadata (short timeout, never fatal).
        if let Ok(Some(entry)) = self.fetch_model_metadata(ep, model).await {
            let (sup, style, enum_vals) = caps_from_model_entry(&entry);
            meta_supports = sup;
            param_style = style;
            explicit_enum = enum_vals;
        }

        if meta_supports == Some(false) {
            let caps = ModelReasoningCaps {
                model: model.to_string(),
                supports_reasoning: false,
                param_style: ReasoningParamStyle::None,
                supported_efforts: Vec::new(),
                highest_effort: None,
                source: "api-metadata".to_string(),
                checked_at: now,
                note: Some("API /models reports reasoning=false".to_string()),
                strip_reasoning_history: false,
            };
            self.set_reasoning_caps(caps.clone());
            return caps;
        }

        if let Some(efforts) = explicit_enum
            && let Some(highest) = highest_non_none(&efforts)
        {
            let caps = ModelReasoningCaps {
                model: model.to_string(),
                supports_reasoning: true,
                param_style,
                supported_efforts: efforts,
                highest_effort: Some(highest),
                source: "api-enum".to_string(),
                checked_at: now,
                note: None,
                strip_reasoning_history: false,
            };
            self.set_reasoning_caps(caps.clone());
            return caps;
        }

        // 2. Live descending probe (`max` -> `xhigh` -> `high` -> `medium` -> `low` -> `minimal`).
        let mut note: Option<String> = None;
        let mut probe_style = if param_style == ReasoningParamStyle::None {
            ReasoningParamStyle::Nested
        } else {
            param_style
        };
        let mut tried_alt_style = false;
        let mut idx = 0usize;
        let candidates: Vec<&str> = REASONING_EFFORT_LADDER
            .iter()
            .copied()
            .filter(|&e| e != "none")
            .collect();

        while idx < candidates.len() {
            let effort = candidates[idx];
            match self.probe_reasoning_effort(ep, model, effort, probe_style).await {
                ProbeOutcome::Accepted { warning } => {
                    let effective = warning
                        .as_deref()
                        .and_then(parse_warning_served_effort)
                        .unwrap_or_else(|| effort.to_string());
                    let supported = ladder_from_ceiling(&effective);
                    let caps = ModelReasoningCaps {
                        model: model.to_string(),
                        supports_reasoning: true,
                        param_style: probe_style,
                        supported_efforts: supported,
                        highest_effort: Some(effective),
                        source: if meta_supports.is_some() {
                            "api+probe".to_string()
                        } else {
                            "probe".to_string()
                        },
                        checked_at: now,
                        note: warning,
                        strip_reasoning_history: false,
                    };
                    self.set_reasoning_caps(caps.clone());
                    return caps;
                }
                ProbeOutcome::Rejected { body } => {
                    let lower = body.to_ascii_lowercase();
                    // If the API rejected the wrapper field itself, try the alias once.
                    if !tried_alt_style
                        && (lower.contains("unknown field")
                            || lower.contains("unrecognized")
                            || lower.contains("extra_forbidden")
                            || (probe_style == ReasoningParamStyle::Nested
                                && lower.contains("reasoning")
                                && !lower.contains("effort")))
                    {
                        tried_alt_style = true;
                        probe_style = match probe_style {
                            ReasoningParamStyle::Nested => ReasoningParamStyle::TopLevel,
                            ReasoningParamStyle::TopLevel => ReasoningParamStyle::Nested,
                            ReasoningParamStyle::None => ReasoningParamStyle::TopLevel,
                        };
                        continue;
                    }
                    let allowed = parse_allowed_efforts_from_error(&body);
                    if let Some(highest) = highest_non_none(&allowed) {
                        let caps = ModelReasoningCaps {
                            model: model.to_string(),
                            supports_reasoning: true,
                            param_style: probe_style,
                            supported_efforts: allowed,
                            highest_effort: Some(highest),
                            source: "api+probe-enum".to_string(),
                            checked_at: now,
                            note: Some(format!("rejected '{effort}': {}", clip_inline(&body, 120))),
                            strip_reasoning_history: false,
                        };
                        self.set_reasoning_caps(caps.clone());
                        return caps;
                    }
                    note = Some(format!("rejected '{effort}': {}", clip_inline(&body, 120)));
                    idx += 1;
                }
                ProbeOutcome::TransientError(err) => {
                    let caps = ModelReasoningCaps::fallback(
                        model,
                        true,
                        now,
                        Some(format!("probe unavailable ({}); using safe default high", clip_inline(&err, 100))),
                    );
                    self.set_reasoning_caps(caps.clone());
                    return caps;
                }
            }
        }

        // Every effort rejected with HTTP 400/422: treat as no portable effort param.
        let caps = ModelReasoningCaps {
            model: model.to_string(),
            supports_reasoning: meta_supports.unwrap_or(false),
            param_style: ReasoningParamStyle::None,
            supported_efforts: Vec::new(),
            highest_effort: None,
            source: "api+probe".to_string(),
            checked_at: now,
            note,
            strip_reasoning_history: false,
        };
        self.set_reasoning_caps(caps.clone());
        caps
    }

    async fn fetch_model_metadata(&self, ep: &EndpointSpec, model: &str) -> anyhow::Result<Option<Value>> {
        let url = format!("{}/models", ep.base_url);
        let mut builder = self
            .client
            .get(&url)
            .header("User-Agent", "kaede-agent/0.1")
            .timeout(Duration::from_secs(10));
        if !ep.api_key.is_empty() {
            builder = builder.bearer_auth(&ep.api_key);
        }
        let resp = builder.send().await?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let json: Value = resp.json().await?;
        let items = json
            .get("data")
            .or_else(|| json.get("models"))
            .and_then(Value::as_array);
        let Some(items) = items else {
            return Ok(None);
        };
        Ok(items
            .iter()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(model))
            .cloned())
    }

    async fn probe_reasoning_effort(
        &self,
        ep: &EndpointSpec,
        model: &str,
        effort: &str,
        style: ReasoningParamStyle,
    ) -> ProbeOutcome {
        let url = format!("{}/chat/completions", ep.base_url);
        let mut body = json!({
            "model": model,
            "messages": [{"role": "user", "content": "ok"}],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": false
        });
        match style {
            ReasoningParamStyle::Nested => body["reasoning"] = json!({ "effort": effort }),
            ReasoningParamStyle::TopLevel => body["reasoning_effort"] = json!(effort),
            ReasoningParamStyle::None => {}
        }
        let mut builder = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("User-Agent", "kaede-agent/0.1")
            .timeout(Duration::from_secs(15))
            .json(&body);
        if !ep.api_key.is_empty() {
            builder = builder.bearer_auth(&ep.api_key);
        }
        let resp = match builder.send().await {
            Ok(r) => r,
            Err(err) => return ProbeOutcome::TransientError(err.to_string()),
        };
        let status = resp.status();
        let warning = resp
            .headers()
            .get("x-ci-warning")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        if status.is_success() {
            // Drain body cleanly so the HTTP connection can return to the pool.
            let _ = resp.bytes().await;
            return ProbeOutcome::Accepted { warning };
        }
        let text = resp.text().await.unwrap_or_default();
        if status.as_u16() == 400 || status.as_u16() == 422 || is_reasoning_param_error(&format!("{status}: {text}")) {
            ProbeOutcome::Rejected { body: text }
        } else {
            ProbeOutcome::TransientError(format!("HTTP {status}: {text}"))
        }
    }

    fn record_warning_downgrade(&self, model: &str, requested: Option<&str>, warning: &str) {
        let Some(served) = parse_warning_served_effort(warning) else {
            return;
        };
        tracing::warn!(
            model = %model,
            requested = ?requested,
            served = %served,
            warning = %warning,
            "gateway downgraded reasoning effort"
        );
        let now = now_unix_secs();
        if let Ok(mut guard) = self.reasoning_caps.write() {
            let entry = guard.entry(model.to_string()).or_insert_with(|| ModelReasoningCaps {
                model: model.to_string(),
                supports_reasoning: true,
                param_style: ReasoningParamStyle::Nested,
                supported_efforts: ladder_from_ceiling(&served),
                highest_effort: Some(served.clone()),
                source: "warning-header".to_string(),
                checked_at: now,
                note: Some(warning.to_string()),
                strip_reasoning_history: false,
            });
            // Only lower highest_effort if the requested effort was supposed to be higher.
            if let Some(req_eff) = requested.and_then(normalized_reasoning_effort)
                && req_eff != served
                && req_eff == entry.highest_effort.as_deref().unwrap_or("")
            {
                entry.highest_effort = Some(served.clone());
                entry.supported_efforts = ladder_from_ceiling(&served);
            }
            entry.note = Some(warning.to_string());
            entry.checked_at = now;
        }
    }

    /// Stream chat completions, retrying transient upstream 429/5xx errors with exponential backoff.
    pub async fn stream_chat(
        &self,
        req: &CompletionRequest,
        observer: Option<mpsc::UnboundedSender<StreamObserver>>,
    ) -> anyhow::Result<CompletionResult> {
        match self.stream_chat_with_cancel(req, observer, None).await? {
            StreamOutcome::Completed(res) | StreamOutcome::Cancelled(res) => Ok(res),
        }
    }

    /// Stream chat completions with cooperative immediate cancellation (returning partial text/reasoning accumulated).
    ///
    /// Before touching the network the request is looked up in the exact-match
    /// response cache: a byte-identical request is answered from the cache and
    /// the stored deltas are replayed to `observer` so streaming consumers see
    /// the same event sequence as a live completion.
    pub async fn stream_chat_with_cancel(
        &self,
        req: &CompletionRequest,
        observer: Option<mpsc::UnboundedSender<StreamObserver>>,
        cancel: Option<&CancelSignal>,
    ) -> anyhow::Result<StreamOutcome> {
        let cache_key = self.cache_key_for(req);
        if let Some(key) = cache_key.as_deref()
            && let Some(hit) = self.cache.get(key)
        {
            tracing::debug!(key = %key, "exact-match response cache hit");
            replay_cached(&hit, observer.as_ref());
            return Ok(StreamOutcome::Completed(hit));
        }

        let mut last_err = None;
        let has_fallbacks = self.endpoints.len() > 1;
        let attempts_per_ep = if has_fallbacks { 2u32 } else { u32::MAX };
        let mut global_attempt = 0u32;

        // Un reintento infinito cuelga el turno para siempre cuando el fallo es
        // determinista y no de red: el mismo contexto vuelve a producir el mismo
        // corte y el turno se queda "vivo" sin emitir nada. El presupuesto es por
        // llamada, no por proveedor, y se reinicia en cada turno nuevo.
        let started = std::time::Instant::now();
        let mut identical_failures = 0u32;
        let mut last_signature = String::new();
        let mut signature = String::new();

        // Reintento acotado ante caídas de red, DNS o errores transitorios del proveedor:
        // se detiene cuando hay respuesta, se cancela (`CancelSignal` / `/abort`),
        // cuando se agota el presupuesto, o cuando todos los proveedores devuelven
        // un error permanente (400/401/403/413...).
        loop {
            let mut any_transient = false;
            for (ep_idx, ep) in self.endpoints.iter().enumerate() {
                let model = if ep_idx == 0 && !req.model.trim().is_empty() {
                    req.model.as_str()
                } else {
                    ep.default_model.as_str()
                };

                let mut ep_attempt = 0u32;
                while ep_attempt < attempts_per_ep {
                    if cancel.is_some_and(CancelSignal::is_cancelled) {
                        return Ok(StreamOutcome::Cancelled(CompletionResult::default()));
                    }
                    match self
                        .stream_once(ep, model, req, observer.as_ref(), cancel)
                        .await
                    {
                        Ok(outcome) => {
                            if let StreamOutcome::Completed(ref res) = outcome
                                && let Some(key) = cache_key.as_deref()
                            {
                                self.cache.put(key.to_string(), res);
                            }
                            return Ok(outcome);
                        }
                        Err(err) => {
                            if cancel.is_some_and(CancelSignal::is_cancelled) {
                                return Ok(StreamOutcome::Cancelled(CompletionResult::default()));
                            }
                            let transient = is_transient_llm_error(&err);
                            global_attempt = global_attempt.saturating_add(1);
                            tracing::warn!(
                                provider = %ep.name,
                                attempt = global_attempt,
                                transient,
                                error = %err,
                                "LLM request attempt failed"
                            );
                            let retry_after = parse_retry_after_secs(&err);
                            let reason: String = err.to_string().chars().take(90).collect();
                            signature = reason.clone();
                            last_err = Some(err);
                            if !transient {
                                break;
                            }
                            any_transient = true;
                            ep_attempt = ep_attempt.saturating_add(1);

                            let backoff_secs = retry_after
                                .unwrap_or(match global_attempt.saturating_sub(1) {
                                    0 => 2,
                                    1 => 5,
                                    2 => 10,
                                    3 => 18,
                                    4 => 25,
                                    _ => 30,
                                })
                                .clamp(2, 120);
                            if let Some(ref tx) = observer {
                                let _ = tx.send(StreamObserver::Retry {
                                    attempt: global_attempt.saturating_add(1),
                                    max_attempts: 0,
                                    wait_secs: backoff_secs,
                                    reason,
                                });
                            }
                            if let Some(sig) = cancel {
                                tokio::select! {
                                    biased;
                                    _ = sig.cancelled() => {
                                        return Ok(StreamOutcome::Cancelled(CompletionResult::default()));
                                    }
                                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                                }
                            } else {
                                tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
                            }
                        }
                    }
                }
            }
            if !any_transient {
                break;
            }
            // Un fallo que se repite idéntico no es transitorio: reintentarlo solo
            // alarga el cuelgue. Tres veces el mismo corte con el mismo contexto
            // significa que el proveedor no va a responder a este turno.
            if last_signature == signature {
                identical_failures = identical_failures.saturating_add(1);
            } else {
                last_signature = signature.clone();
                identical_failures = 1;
            }
            if identical_failures >= MAX_IDENTICAL_FAILURES {
                tracing::warn!(
                    failures = identical_failures,
                    "LLM provider keeps failing identically; giving up on this turn"
                );
                break;
            }
            if started.elapsed() >= LLM_RETRY_BUDGET {
                tracing::warn!(
                    elapsed_secs = started.elapsed().as_secs(),
                    "LLM retry budget exhausted; giving up on this turn"
                );
                break;
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("all LLM providers failed")))
    }

    /// Convenience non-streaming/silent call (used by compaction and background memory extraction).
    pub async fn complete_text(
        &self,
        model: &str,
        messages: Vec<ChatMessage>,
        temperature: f32,
        max_tokens: u32,
    ) -> anyhow::Result<CompletionResult> {
        let req = CompletionRequest {
            model: model.to_string(),
            messages,
            tools: Vec::new(),
            temperature,
            max_tokens,
            reasoning_effort: None,
        };
        self.stream_chat(&req, None).await
    }

    /// Exact-match cache key for a request, or `None` when the request is not
    /// eligible (high-temperature sampling is meant to vary, so it is never
    /// cached).
    fn cache_key_for(&self, req: &CompletionRequest) -> Option<String> {
        if !self.cache.temperature_eligible(req.temperature) {
            return None;
        }
        let model = if req.model.trim().is_empty() {
            self.endpoints[0].default_model.as_str()
        } else {
            req.model.as_str()
        };
        let style = self.reasoning_param_style(model);
        let payload = build_payload_with_reasoning_style(
            model,
            &req.messages,
            &req.tools,
            req.temperature,
            req.max_tokens,
            req.reasoning_effort.as_deref(),
            style,
        );
        Some(cache_key(&payload))
    }

    async fn stream_once(
        &self,
        ep: &EndpointSpec,
        model: &str,
        req: &CompletionRequest,
        observer: Option<&mpsc::UnboundedSender<StreamObserver>>,
        cancel: Option<&CancelSignal>,
    ) -> anyhow::Result<StreamOutcome> {
        let url = format!("{}/chat/completions", ep.base_url);
        let style = self.reasoning_param_style(model);
        let payload = build_payload_with_reasoning_style(
            model,
            &req.messages,
            &req.tools,
            req.temperature,
            req.max_tokens,
            req.reasoning_effort.as_deref(),
            style,
        );

        let mut builder = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("User-Agent", "kaede-agent/0.1")
            .timeout(self.timeout)
            .json(&payload);
        if !ep.api_key.is_empty() {
            builder = builder.bearer_auth(&ep.api_key);
        }

        let resp = if let Some(sig) = cancel {
            tokio::select! {
                biased;
                _ = sig.cancelled() => return Ok(StreamOutcome::Cancelled(CompletionResult::default())),
                res = builder.send() => res.context("LLM HTTP send failed")?,
            }
        } else {
            builder.send().await.context("LLM HTTP send failed")?
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let retry_after = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok());
            let text = resp.text().await.unwrap_or_default();
            if let Some(secs) = retry_after {
                bail!("provider {} returned {status} (retry_after={secs}s): {text}", ep.name);
            }
            bail!("provider {} returned {status}: {text}", ep.name);
        }

        if let Some(warn_hdr) = resp
            .headers()
            .get("x-ci-warning")
            .and_then(|v| v.to_str().ok())
        {
            self.record_warning_downgrade(model, req.reasoning_effort.as_deref(), warn_hdr);
        }

        let mut stream = resp.bytes_stream();
        // Accumulate raw bytes before UTF-8 decoding so multibyte characters
        // split across TCP packets are never corrupted into U+FFFD.
        let mut buffer: Vec<u8> = Vec::new();
        let mut result = CompletionResult::default();
        let mut tool_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();

        let process_sse_line = |raw_line: &[u8],
                                result: &mut CompletionResult,
                                tool_acc: &mut BTreeMap<usize, (String, String, String)>|
         -> anyhow::Result<bool> {
            let line = String::from_utf8_lossy(raw_line);
            let line = line.trim();
            if line.is_empty() || line.starts_with(':') {
                return Ok(false);
            }
            let Some(data) = line.strip_prefix("data:") else {
                return Ok(false);
            };
            let data = data.trim();
            if data == "[DONE]" {
                return Ok(true);
            }
            if let Ok(val) = serde_json::from_str::<Value>(data) {
                if let Some(err_msg) = extract_sse_error(&val) {
                    bail!("provider {} returned SSE error: {err_msg}", ep.name);
                }
                apply_sse_frame(&val, result, tool_acc, observer);
                if result.finish_reason == "degenerate_reasoning" {
                    return Ok(true);
                }
            }
            Ok(false)
        };

        'sse: loop {
            let next_chunk = if let Some(sig) = cancel {
                tokio::select! {
                    biased;
                    _ = sig.cancelled() => {
                        return Ok(StreamOutcome::Cancelled(result));
                    }
                    chunk = stream.next() => chunk,
                }
            } else {
                stream.next().await
            };
            let Some(chunk_res) = next_chunk else {
                if !buffer.is_empty() {
                    let _ = process_sse_line(&buffer, &mut result, &mut tool_acc)?;
                    buffer.clear();
                }
                break;
            };
            let bytes = chunk_res.context("stream chunk error")?;
            buffer.extend_from_slice(&bytes);

            while let Some(newline_pos) = buffer.iter().position(|&b| b == b'\n') {
                let done = process_sse_line(&buffer[..newline_pos], &mut result, &mut tool_acc)?;
                buffer.drain(..=newline_pos);
                if done {
                    break 'sse;
                }
            }
        }

        let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
        result.tool_calls = tool_acc
            .into_iter()
            .filter(|(_, (_, name, _))| !name.is_empty())
            .map(|(idx, (id, name, arguments))| {
                let base_id = if id.is_empty() {
                    format!("call_{idx}")
                } else {
                    id
                };
                let final_id = if used_ids.insert(base_id.clone()) {
                    base_id
                } else {
                    let dedup = format!("{base_id}_{idx}");
                    used_ids.insert(dedup.clone());
                    dedup
                };
                ToolCallRecord {
                    id: final_id,
                    name,
                    arguments: if arguments.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        arguments
                    },
                }
            })
            .collect();

        Ok(StreamOutcome::Completed(result))
    }
}

/// Replay a cached answer to a streaming observer so consumers see the same
/// delta sequence they would get from a live completion.
fn replay_cached(result: &CompletionResult, observer: Option<&mpsc::UnboundedSender<StreamObserver>>) {
    let Some(tx) = observer else {
        return;
    };
    if !result.reasoning.is_empty() {
        let _ = tx.send(StreamObserver::Reasoning(result.reasoning.clone()));
    }
    if !result.content.is_empty() {
        let _ = tx.send(StreamObserver::Text(result.content.clone()));
    }
}

/// How long one completion may keep retrying before the turn is abandoned.
const LLM_RETRY_BUDGET: std::time::Duration = std::time::Duration::from_secs(180);

/// How many times the same error may repeat before it is treated as permanent.
const MAX_IDENTICAL_FAILURES: u32 = 3;

fn parse_retry_after_secs(err: &anyhow::Error) -> Option<u64> {
    let s = err.to_string();
    let idx = s.find("retry_after=")?;
    let rest = &s[idx + "retry_after=".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

fn is_transient_llm_error(err: &anyhow::Error) -> bool {
    let s = err.to_string().to_lowercase();
    s.contains("503")
        || s.contains("502")
        || s.contains("504")
        || s.contains("500")
        || s.contains("520")
        || s.contains("521")
        || s.contains("522")
        || s.contains("523")
        || s.contains("524")
        || s.contains("429")
        || s.contains("425")
        || s.contains("408")
        || s.contains("service_unavailable")
        || s.contains("rate_limit")
        || s.contains("too many requests")
        || s.contains("bad gateway")
        || s.contains("gateway timeout")
        || s.contains("overloaded")
        || s.contains("timed out")
        || s.contains("timeout")
        || s.contains("connection reset")
        || s.contains("reset by peer")
        || s.contains("connection closed")
        || s.contains("connection refused")
        || s.contains("broken pipe")
        || s.contains("unexpected eof")
        || s.contains("stream ended")
        || s.contains("incomplete message")
        || s.contains("dns error")
        || s.contains("failed to lookup address")
        || s.contains("network is unreachable")
        || s.contains("no route to host")
        || s.contains("error sending request")
        || s.contains("os error 101")
        || s.contains("os error 104")
        || s.contains("os error 110")
        || s.contains("os error 111")
        || s.contains("os error 32")
        || s.contains("tls")
        || s.contains("llm http send failed")
        || s.contains("stream chunk error")
}

enum ProbeOutcome {
    Accepted { warning: Option<String> },
    Rejected { body: String },
    TransientError(String),
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn clip_inline(s: &str, max_chars: usize) -> String {
    let single = s.split_whitespace().collect::<Vec<_>>().join(" ");
    single.chars().take(max_chars).collect()
}

pub fn build_payload(
    model: &str,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    temperature: f32,
    max_tokens: u32,
) -> Value {
    build_payload_with_reasoning(model, messages, tools, temperature, max_tokens, None)
}

pub fn build_payload_with_reasoning(
    model: &str,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    temperature: f32,
    max_tokens: u32,
    reasoning_effort: Option<&str>,
) -> Value {
    build_payload_with_reasoning_style(
        model,
        messages,
        tools,
        temperature,
        max_tokens,
        reasoning_effort,
        ReasoningParamStyle::Nested,
    )
}

pub fn build_payload_with_reasoning_style(
    model: &str,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    temperature: f32,
    max_tokens: u32,
    reasoning_effort: Option<&str>,
    style: ReasoningParamStyle,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    if let Some(msgs) = body.get_mut("messages") {
        minify_payload_messages(msgs);
    }
    if let Some(effort) = reasoning_effort.and_then(normalized_reasoning_effort) {
        match style {
            ReasoningParamStyle::Nested => body["reasoning"] = json!({ "effort": effort }),
            ReasoningParamStyle::TopLevel => body["reasoning_effort"] = json!(effort),
            ReasoningParamStyle::None => {}
        }
    }
    if !tools.is_empty() {
        body["tools"] = json!(tools);
        body["tool_choice"] = json!("auto");
        // Explicitly allow the model to emit several tool calls in one assistant turn.
        // Without this flag some OpenAI-compatible providers serialize to a single call.
        body["parallel_tool_calls"] = json!(true);
    }
    body
}

/// Applies deterministic RFC 8259 Section 2 JSON minification to message text
/// and tool call arguments right before serialization / cache-key hashing.
/// Mutates the already-serialized `Value` in place so image data URLs and
/// untouched messages are never cloned.
fn minify_payload_messages(messages: &mut Value) {
    let Some(items) = messages.as_array_mut() else {
        return;
    };
    for msg in items {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let allow_embedded = matches!(role, "tool" | "user");
        let minify_str = |s: &mut String| {
            if allow_embedded {
                if let std::borrow::Cow::Owned(min) = minify_json_in_text(s) {
                    *s = min;
                }
            } else if let Some(min) = minify_json(s) {
                *s = min;
            }
        };

        if let Some(content) = obj.get_mut("content") {
            match content {
                Value::String(s) => minify_str(s),
                Value::Array(parts) => {
                    for part in parts {
                        if let Some(part_obj) = part.as_object_mut()
                            && part_obj.get("type").and_then(Value::as_str) == Some("text")
                            && let Some(Value::String(s)) = part_obj.get_mut("text")
                        {
                            minify_str(s);
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(Value::Array(tool_calls)) = obj.get_mut("tool_calls") {
            for tc in tool_calls {
                if let Some(Value::String(args)) = tc
                    .get_mut("function")
                    .and_then(|f| f.get_mut("arguments"))
                    && let Some(min) = minify_json(args)
                {
                    *args = min;
                }
            }
        }
    }
}

/// Umbral de caracteres de razonamiento a partir del cual se comprueba si el
/// modelo entro en bucle. Por debajo no hay riesgo real de degeneracion.
const DEGENERATE_MIN_CHARS: usize = 4_000;
/// Cuantas lineas finales se inspeccionan buscando repeticion.
const DEGENERATE_WINDOW: usize = 60;
/// Si la ventana tiene menos lineas unicas que este porcentaje, es un bucle.
const DEGENERATE_UNIQUE_PCT: usize = 25;

/// Detecta razonamiento degenerado: el modelo repite las mismas frases una y
/// otra vez ("Let me write. Let me go. Writing.") sin llegar a emitir nada.
///
/// Se mide sobre las ultimas `DEGENERATE_WINDOW` lineas no vacias: si el numero
/// de lineas distintas cae por debajo de `DEGENERATE_UNIQUE_PCT` por ciento del
/// total, se considera bucle. Un razonamiento normal y variado supera el 60%.
pub fn reasoning_is_degenerate(reasoning: &str) -> bool {
    if reasoning.len() < DEGENERATE_MIN_CHARS {
        return false;
    }
    let lines: Vec<&str> = reasoning
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < DEGENERATE_WINDOW {
        return false;
    }
    let window = &lines[lines.len() - DEGENERATE_WINDOW..];
    let unique: std::collections::HashSet<&str> = window.iter().copied().collect();
    unique.len() * 100 / window.len() < DEGENERATE_UNIQUE_PCT
}

fn extract_sse_error(val: &Value) -> Option<String> {
    let err = val.get("error").or_else(|| {
        val.get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("error"))
    })?;
    if err.is_null() {
        return None;
    }
    if let Some(s) = err.as_str() {
        return Some(s.to_string());
    }
    let status = err.get("status").or_else(|| err.get("code")).and_then(|v| {
        v.as_u64()
            .map(|n| n.to_string())
            .or_else(|| v.as_str().map(str::to_string))
    });
    let code = err.get("code").and_then(Value::as_str);
    let err_type = err.get("type").and_then(Value::as_str);
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| err.to_string());
    let mut parts = Vec::new();
    if let Some(s) = status {
        parts.push(format!("status={s}"));
    }
    if let Some(c) = code {
        parts.push(format!("code={c}"));
    }
    if let Some(t) = err_type {
        parts.push(format!("type={t}"));
    }
    if parts.is_empty() {
        Some(msg)
    } else {
        Some(format!("{} ({}): {msg}", parts[0], parts[1..].join(", ")))
    }
}

fn apply_sse_frame(
    val: &Value,
    result: &mut CompletionResult,
    tool_acc: &mut BTreeMap<usize, (String, String, String)>,
    observer: Option<&mpsc::UnboundedSender<StreamObserver>>,
) {
    if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
        let prompt_toks = usage.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let completion_toks = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let cache_read_raw = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
            .or_else(|| usage.get("cache_read_input_tokens").and_then(|v| v.as_u64()))
            .or_else(|| usage.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let cache_miss_opt = usage
            .get("prompt_cache_miss_tokens")
            .and_then(|v| v.as_u64());
        let effective_prompt = if prompt_toks > 0 {
            prompt_toks
        } else {
            cache_read_raw + cache_miss_opt.unwrap_or(0)
        };
        let cache_read = cache_read_raw.min(effective_prompt);
        let cache_write = usage
            .get("cache_creation_input_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let reasoning_toks = usage
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        result.usage = UsageMetrics {
            input_tokens: effective_prompt.saturating_sub(cache_read),
            output_tokens: completion_toks,
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            reasoning_tokens: reasoning_toks,
            last_prompt_tokens: effective_prompt,
            last_cache_read_tokens: cache_read,
            last_context_tokens: effective_prompt + completion_toks,
        };
    }

    let Some(choice) = val.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
        return;
    };
    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
        result.finish_reason = fr.to_string();
    }
    let Some(delta) = choice.get("delta") else {
        return;
    };

    if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str())
        && !rc.is_empty()
    {
        result.reasoning.push_str(rc);
        if let Some(tx) = observer {
            let _ = tx.send(StreamObserver::Reasoning(rc.to_string()));
        }
    }

    if let Some(txt) = delta.get("content").and_then(|v| v.as_str())
        && !txt.is_empty()
    {
        result.content.push_str(txt);
        if let Some(tx) = observer {
            let _ = tx.send(StreamObserver::Text(txt.to_string()));
        }
    }

    // Guardia anti-bucle: un modelo puede quedarse repitiendo "Let me write."
    // hasta agotar el presupuesto de salida sin emitir contenido ni tools. Eso
    // produce un turno vacio que el canal reporta como "el procesamiento
    // termino". Se detecta la repeticion y se corta el turno como truncado.
    if result.finish_reason.is_empty() && reasoning_is_degenerate(&result.reasoning) {
        result.finish_reason = "degenerate_reasoning".to_string();
        result.reasoning.push_str(
            "\n\n[kaede] Razonamiento degenerado detectado (repeticion en bucle); turno cortado.",
        );
    }

    if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let entry = tool_acc.entry(idx).or_default();
            if let Some(id) = tc.get("id").and_then(|v| v.as_str())
                && !id.is_empty()
                && entry.0.is_empty()
            {
                entry.0.push_str(id);
            }
            if let Some(func) = tc.get("function") {
                if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                    entry.1.push_str(name);
                }
                if let Some(args) = func.get("arguments").and_then(|v| v.as_str()) {
                    entry.2.push_str(args);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolFunctionSpec;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn degenerate_reasoning_loop_is_detected() {
        // Reproduce el caso real: 139 repeticiones de "Let me write." mezcladas
        // con "Writing." hasta agotar el presupuesto de salida.
        let mut looped = String::new();
        for _ in 0..140 {
            looped.push_str("Let me write.\nLet me go.\nWriting.\n");
        }
        assert!(reasoning_is_degenerate(&looped));
    }

    #[test]
    fn varied_reasoning_is_not_flagged() {
        let mut varied = String::new();
        for i in 0..80 {
            varied.push_str(&format!(
                "Paso {i}: reviso el archivo {i}.rs y compruebo la firma de la funcion numero {i}.\n"
            ));
        }
        assert!(!reasoning_is_degenerate(&varied));
    }

    #[test]
    fn short_reasoning_is_never_flagged() {
        assert!(!reasoning_is_degenerate("Let me write.\nLet me write.\n"));
    }

    #[test]
    fn build_payload_declares_parallel_tool_calls() {
        let tools = vec![ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "read_file".into(),
                description: "read".into(),
                parameters: json!({"type":"object"}),
            },
        }];
        let body = build_payload("m", &[], &tools, 0.2, 1000);
        assert_eq!(body["parallel_tool_calls"], json!(true));
        assert_eq!(body["tool_choice"], json!("auto"));
        // Sin tools no se declara nada de tool calling.
        let bare = build_payload("m", &[], &[], 0.2, 1000);
        assert!(bare.get("parallel_tool_calls").is_none());
        assert!(bare.get("reasoning").is_none());

        let hi = build_payload_with_reasoning("m", &[], &[], 0.2, 1000, Some("HIGH"));
        assert_eq!(hi["reasoning"], json!({"effort": "high"}));
        let max = build_payload_with_reasoning("m", &[], &[], 0.2, 1000, Some("max"));
        assert_eq!(max["reasoning"], json!({"effort": "max"}));
        let top = build_payload_with_reasoning_style(
            "m",
            &[],
            &[],
            0.2,
            1000,
            Some("xhigh"),
            ReasoningParamStyle::TopLevel,
        );
        assert_eq!(top["reasoning_effort"], json!("xhigh"));
        assert!(top.get("reasoning").is_none());
        let invalid = build_payload_with_reasoning("m", &[], &[], 0.2, 1000, Some("turbo"));
        assert!(invalid.get("reasoning").is_none());
    }

    #[test]
    fn build_payload_minifies_json_by_role_and_stabilizes_cache_key() {
        use crate::types::{ApiToolCall, ApiToolFunction, ContentPart, ImageUrlRef, MessageContent};

        let pretty_tool = "{\n  \"items\": [\n    1,\n    2\n  ]\n}";
        let compact_tool = r#"{"items":[1,2]}"#;
        let pretty_args = "{\n  \"path\": \"a.json\",\n  \"limit\": 5\n}";
        let compact_args = r#"{"path":"a.json","limit":5}"#;
        let user_fenced = "Check:\n```json\n{\n  \"x\": 1\n}\n```";
        let assistant_fenced = "Example:\n```json\n{\n  \"keep\": true\n}\n```";
        let sys_fenced = "Format:\n```json\n{\n  \"pretty\": true\n}\n```";

        let pretty_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(MessageContent::Text(sys_fenced.into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Parts(vec![
                    ContentPart::Text { text: user_fenced.into() },
                    ContentPart::ImageUrl {
                        image_url: ImageUrlRef {
                            url: "data:image/png;base64,AAAA".into(),
                        },
                    },
                ])),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(MessageContent::Text(assistant_fenced.into())),
                reasoning_content: Some("{\n  \"thought\": 1\n}".into()),
                tool_calls: Some(vec![ApiToolCall {
                    id: "call_1".into(),
                    kind: "function".into(),
                    function: ApiToolFunction {
                        name: "json_query".into(),
                        arguments: pretty_args.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(MessageContent::Text(pretty_tool.into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: Some("json_query".into()),
            },
        ];

        let mut compact_msgs = pretty_msgs.clone();
        compact_msgs[1].content = Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Check:\n```json\n{\"x\":1}\n```".into(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrlRef {
                    url: "data:image/png;base64,AAAA".into(),
                },
            },
        ]));
        compact_msgs[2].tool_calls.as_mut().unwrap()[0].function.arguments = compact_args.into();
        compact_msgs[3].content = Some(MessageContent::Text(compact_tool.into()));

        let p_pretty = build_payload("m", &pretty_msgs, &[], 0.2, 1000);
        let p_compact = build_payload("m", &compact_msgs, &[], 0.2, 1000);

        assert_eq!(p_pretty["messages"][0]["content"], json!(sys_fenced));
        assert_eq!(
            p_pretty["messages"][1]["content"][0]["text"],
            json!("Check:\n```json\n{\"x\":1}\n```")
        );
        assert_eq!(
            p_pretty["messages"][1]["content"][1]["image_url"]["url"],
            json!("data:image/png;base64,AAAA")
        );
        assert_eq!(p_pretty["messages"][2]["content"], json!(assistant_fenced));
        assert_eq!(
            p_pretty["messages"][2]["reasoning_content"],
            json!("{\n  \"thought\": 1\n}")
        );
        assert_eq!(
            p_pretty["messages"][2]["tool_calls"][0]["function"]["arguments"],
            json!(compact_args)
        );
        assert_eq!(p_pretty["messages"][3]["content"], json!(compact_tool));
        assert_eq!(cache_key(&p_pretty), cache_key(&p_compact));
    }

    #[tokio::test]
    async fn stream_once_handles_split_utf8_and_missing_tool_call_ids() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await;
            let frame1 = "data: {\"choices\":[{\"delta\":{\"content\":\"café ñ\"},\"finish_reason\":null}]}\n\n";
            let frame2 = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"a\",\"arguments\":\"{}\"}},{\"index\":1,\"function\":{\"name\":\"b\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}";
            let raw = format!("{frame1}{frame2}");
            let bytes = raw.as_bytes();
            let split = raw.find('é').unwrap() + 1;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                .await;
            let _ = sock.write_all(&bytes[..split]).await;
            let _ = sock.flush().await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = sock.write_all(&bytes[split..]).await;
            let _ = sock.flush().await;
        });

        let mut cfg = ProviderConfig::default();
        cfg.base_url = format!("http://{addr}");
        let client = LlmClient::new(&cfg, "k".into(), vec![]).unwrap();
        let req = CompletionRequest {
            model: "m".into(),
            messages: vec![],
            tools: vec![],
            temperature: 0.0,
            max_tokens: 100,
            reasoning_effort: None,
        };
        let StreamOutcome::Completed(res) = client.stream_chat_with_cancel(&req, None, None).await.unwrap() else {
            panic!("expected completed stream");
        };
        assert_eq!(res.content, "café ñ");
        assert_eq!(res.tool_calls.len(), 2);
        assert_ne!(res.tool_calls[0].id, res.tool_calls[1].id);
        assert_eq!(res.tool_calls[0].id, "call_0");
        assert_eq!(res.tool_calls[1].id, "call_1");
    }

    #[tokio::test]
    async fn detect_reasoning_caps_steps_down_on_400_and_honors_warning_header() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut raw_bytes = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw_bytes.extend_from_slice(&chunk[..n]);
                        if let Some(hdr_end) = raw_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw_bytes[..hdr_end]);
                            let content_len: usize = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if raw_bytes.len() >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    let raw = String::from_utf8_lossy(&raw_bytes).to_string();
                    if raw.starts_with("GET /models") {
                        let body = json!({
                            "data": [
                                {
                                    "id": "m-step",
                                    "capabilities": { "reasoning": true },
                                    "supported_parameters": { "/v1/chat/completions": ["reasoning"] }
                                },
                                {
                                    "id": "m-warn",
                                    "capabilities": { "reasoning": true },
                                    "supported_parameters": { "/v1/chat/completions": ["reasoning_effort"] }
                                }
                            ]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if raw.contains("\"m-step\"") && raw.contains("\"max\"") {
                        let body = json!({"error":{"message":"unsupported effort max"}}).to_string();
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if raw.contains("\"m-warn\"") {
                        let body = json!({"choices":[{"message":{"content":"ok"}}]}).to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nx-ci-warning: reasoning_effort max is served as high\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else {
                        let body = json!({"choices":[{"message":{"content":"ok"}}]}).to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                    let _ = sock.flush().await;
                });
            }
        });

        let cfg = ProviderConfig {
            name: "mock".into(),
            base_url: format!("http://{addr}"),
            api_key: "test".into(),
            api_key_env: "".into(),
            model: "m-step".into(),
            ..ProviderConfig::default()
        };
        let client = LlmClient::new(&cfg, "test".into(), Vec::new()).unwrap();

        let step_caps = client.detect_reasoning_caps("m-step", true).await;
        assert!(step_caps.supports_reasoning);
        assert_eq!(step_caps.param_style, ReasoningParamStyle::Nested);
        assert_eq!(step_caps.highest_effort.as_deref(), Some("xhigh"));

        let warn_caps = client.detect_reasoning_caps("m-warn", true).await;
        assert_eq!(warn_caps.param_style, ReasoningParamStyle::TopLevel);
        assert_eq!(warn_caps.highest_effort.as_deref(), Some("high"));
        assert!(warn_caps.note.unwrap_or_default().contains("served as high"));
    }

    #[test]
    fn sse_assembler_collects_reasoning_text_tool_calls_and_cache_usage() {
        let mut res = CompletionResult::default();
        let mut acc = BTreeMap::new();
        let frames = [
            json!({"choices":[{"delta":{"reasoning_content":"Think "}}]}),
            json!({"choices":[{"delta":{"content":"Hi"}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\"path\":"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"arguments":"\"a.rs\"}"}}]},"finish_reason":"tool_calls"}]}),
            json!({"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":950},"completion_tokens_details":{"reasoning_tokens":20}}}),
        ];
        for f in frames {
            apply_sse_frame(&f, &mut res, &mut acc, None);
        }
        assert_eq!(res.reasoning, "Think ");
        assert_eq!(res.content, "Hi");
        assert_eq!(res.usage.cache_read_tokens, 950);
        assert_eq!(res.usage.input_tokens, 50);
        assert_eq!(res.usage.total_prompt_tokens(), 1000);
        assert_eq!(res.usage.last_context_tokens, 1050);
        assert_eq!(res.usage.reasoning_tokens, 20);
        assert_eq!(acc.get(&0).unwrap().0, "call_1");
        assert_eq!(acc.get(&0).unwrap().1, "read_file");
        assert_eq!(acc.get(&0).unwrap().2, "{\"path\":\"a.rs\"}");

        let mut ds = CompletionResult::default();
        let mut ds_acc = BTreeMap::new();
        let ds_frame = json!({
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 100,
                "prompt_cache_hit_tokens": 1800,
                "prompt_cache_miss_tokens": 200
            }
        });
        apply_sse_frame(&ds_frame, &mut ds, &mut ds_acc, None);
        assert_eq!(ds.usage.cache_read_tokens, 1800);
        assert_eq!(ds.usage.input_tokens, 200);
        assert!((ds.usage.cache_hit_ratio() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn transient_error_classification_and_retry_after_work() {
        let e503 = anyhow::anyhow!(
            "provider cheaperinference returned 503 Service Unavailable: {{\"code\":\"service_unavailable\"}}"
        );
        assert!(is_transient_llm_error(&e503));
        assert_eq!(parse_retry_after_secs(&e503), None);

        let e429 = anyhow::anyhow!("provider x returned 429 Too Many Requests (retry_after=12s): slow");
        assert!(is_transient_llm_error(&e429));
        assert_eq!(parse_retry_after_secs(&e429), Some(12));

        let e400 = anyhow::anyhow!("provider x returned 400 Bad Request: invalid_request_error");
        assert!(!is_transient_llm_error(&e400));

        let e401 = anyhow::anyhow!("provider x returned 401 Unauthorized: invalid_api_key");
        assert!(!is_transient_llm_error(&e401));

        let e413 = anyhow::anyhow!("provider x returned 413 Payload Too Large");
        assert!(!is_transient_llm_error(&e413));

        let edns = anyhow::anyhow!("LLM HTTP send failed: error sending request (dns error: failed to lookup address information)");
        assert!(is_transient_llm_error(&edns));

        let eoffline = anyhow::anyhow!("Network is unreachable (os error 101)");
        assert!(is_transient_llm_error(&eoffline));
    }

    #[tokio::test]
    async fn exact_match_cache_serves_a_repeated_request_without_hitting_the_network() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicU32::new(0));
        let hits_srv = Arc::clone(&hits);
        let _server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut req_buf = [0u8; 4096];
                let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf).await;
                let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Cached answer\"}}]}\n\ndata: [DONE]\n\n";
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = sock.write_all(headers.as_bytes()).await;
                let _ = sock.write_all(body.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });

        let cfg = ProviderConfig {
            name: "mock".to_string(),
            base_url: format!("http://{addr}"),
            api_key: "test".to_string(),
            api_key_env: "".to_string(),
            model: "mock-model".to_string(),
            vision_model: "".to_string(),
            supports_vision: false,
            temperature: 0.0,
            max_tokens: 128,
            timeout_secs: 30,
            fallbacks: Vec::new(),
            ..ProviderConfig::default()
        };
        let client = LlmClient::new(&cfg, "test".to_string(), Vec::new()).unwrap();
        let req = CompletionRequest {
            model: "mock-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(crate::MessageContent::Text("hola".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            tools: Vec::new(),
            temperature: 0.0,
            max_tokens: 128,
            reasoning_effort: None,
        };

        let first = client.stream_chat(&req, None).await.unwrap();
        assert_eq!(first.content, "Cached answer");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Second identical request must be answered from the cache: no new HTTP call.
        let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
        let second = client.stream_chat(&req, Some(obs_tx)).await.unwrap();
        assert_eq!(second.content, "Cached answer");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "cache hit must not touch the network");
        assert_eq!(second.usage.input_tokens, 0, "replayed answers are not billed");
        let mut replayed = String::new();
        while let Ok(ev) = obs_rx.try_recv() {
            if let StreamObserver::Text(delta) = ev {
                replayed.push_str(&delta);
            }
        }
        assert_eq!(replayed, "Cached answer", "cached deltas must be replayed to the observer");

        // A different request is a miss and goes back to the provider.
        let mut other = req.clone();
        other.messages[0].content = Some(crate::MessageContent::Text("hola!".to_string()));
        let third = client.stream_chat(&other, None).await.unwrap();
        assert_eq!(third.content, "Cached answer");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stream_chat_with_cancel_aborts_sse_and_preserves_partial_text() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf).await;
            let chunk1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Partial answer \"}}]}\n\n";
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            sock.write_all(headers.as_bytes()).await.unwrap();
            sock.write_all(chunk1.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();
            // Hang the SSE stream intentionally so cancellation interrupts immediately.
            tokio::time::sleep(Duration::from_secs(30)).await;
        });

        let cfg = ProviderConfig {
            name: "mock".to_string(),
            base_url: format!("http://{addr}"),
            api_key: "test".to_string(),
            api_key_env: "".to_string(),
            model: "mock-model".to_string(),
            vision_model: "".to_string(),
            supports_vision: false,
            temperature: 0.0,
            max_tokens: 128,
            timeout_secs: 30,
            fallbacks: Vec::new(),
            ..ProviderConfig::default()
        };
        let client = LlmClient::new(&cfg, "test".to_string(), Vec::new()).unwrap();
        let req = CompletionRequest {
            model: "mock-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(crate::MessageContent::Text("hi".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            tools: Vec::new(),
            temperature: 0.0,
            max_tokens: 128,
            reasoning_effort: None,
        };

        let cancel = CancelSignal::new();
        let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            while let Some(ev) = obs_rx.recv().await {
                if matches!(ev, StreamObserver::Text(_)) {
                    cancel_trigger.trigger();
                    break;
                }
            }
        });

        let started = std::time::Instant::now();
        let outcome = client
            .stream_chat_with_cancel(&req, Some(obs_tx), Some(&cancel))
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(3));
        match outcome {
            StreamOutcome::Cancelled(partial) => {
                assert_eq!(partial.content, "Partial answer ");
            }
            StreamOutcome::Completed(_) => panic!("expected cancellation"),
        }
    }

    #[tokio::test]
    async fn sse_error_frame_is_extracted_and_fails_loudly() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let body = concat!(
                ": processing\n\n",
                "data: {\"error\":{\"type\":\"invalid_request_error\",\"code\":\"request_rejected\",\"message\":\"Every route rejected this request\",\"status\":400}}\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let cfg = ProviderConfig {
            name: "mock-sse-err".to_string(),
            base_url: format!("http://{addr}"),
            api_key: String::new(),
            api_key_env: String::new(),
            model: "mock-model".to_string(),
            timeout_secs: 10,
            fallbacks: Vec::new(),
            ..ProviderConfig::default()
        };
        let client = LlmClient::new(&cfg, "test".to_string(), Vec::new()).unwrap();
        let req = CompletionRequest {
            model: "mock-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(crate::MessageContent::Text("hi".to_string())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            tools: Vec::new(),
            temperature: 0.0,
            max_tokens: 128,
            reasoning_effort: None,
        };

        let err = client.stream_chat(&req, None).await.unwrap_err().to_string();
        assert!(err.contains("SSE error"), "got: {err}");
        assert!(err.contains("400"), "got: {err}");
        assert!(err.contains("request_rejected"), "got: {err}");
    }
}
