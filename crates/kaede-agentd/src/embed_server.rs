use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use kaede_core::config::AgentConfig;
use kaede_core::paths::KaedePaths;
use kaede_memory::KaedeMemory;
use kaede_memory::embeddings::{EmbedKind, Embedder, LocalFastEmbedder, build_direct_local_embedder};
use kaede_memory::types::RecallRequest;
use serde::Deserialize;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

#[derive(Clone)]
struct EmbedServerState {
    cfg: AgentConfig,
    embedder: Arc<LocalFastEmbedder>,
    memory: Option<Arc<KaedeMemory>>,
}

#[derive(Deserialize)]
struct EmbedBody {
    #[serde(default)]
    texts: Value,
    #[serde(default)]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct RecallBody {
    query: String,
    #[serde(default = "default_max_chars")]
    max_chars: usize,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_max_chars() -> usize {
    1800
}
fn default_limit() -> usize {
    4
}

async fn health_handler(State(state): State<EmbedServerState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "provider": "fastembed-rs",
        "model": state.cfg.memory.embed_model,
        "dim": state.cfg.memory.embed_dim,
        "vector_name": "dense",
        "collection": state.cfg.memory.collection,
    }))
}

async fn embed_handler(
    State(state): State<EmbedServerState>,
    Json(body): Json<EmbedBody>,
) -> (StatusCode, Json<Value>) {
    let texts: Vec<String> = match body.texts {
        Value::String(s) => vec![s],
        Value::Array(arr) => arr
            .into_iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(s),
                other => Some(other.to_string()),
            })
            .collect(),
        Value::Null => Vec::new(),
        other => vec![other.to_string()],
    };
    let kind = if body
        .kind
        .as_deref()
        .is_some_and(|k| k.eq_ignore_ascii_case("query"))
    {
        EmbedKind::Query
    } else {
        EmbedKind::Document
    };
    match state.embedder.embed(&texts, kind).await {
        Ok(vectors) => {
            let dim = vectors.first().map_or(state.cfg.memory.embed_dim, Vec::len);
            (
                StatusCode::OK,
                Json(json!({ "vectors": vectors, "dim": dim })),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{err:#}") })),
        ),
    }
}

async fn recall_handler(
    State(state): State<EmbedServerState>,
    Json(body): Json<RecallBody>,
) -> (StatusCode, Json<Value>) {
    let query = body.query.trim().to_string();
    if query.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "query is required" })),
        );
    }
    let Some(ref mem) = state.memory else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "memory handle unavailable" })),
        );
    };
    let req = RecallRequest {
        query: Some(query.clone()),
        limit: body.limit.clamp(1, 10),
        max_chars: body.max_chars.clamp(500, 6000),
        ..Default::default()
    };
    match mem.recall_with_hits(&req).await {
        Ok((hits, block)) => {
            let top = hits.first();
            (
                StatusCode::OK,
                Json(json!({
                    "block": block,
                    "top_score": top.map_or(0.0, |h| h.score),
                    "top_base": top.map_or(0.0, |h| h.base),
                    "top_kind": top.map_or("", |h| h.kind.as_str()),
                    "top_id": top.map_or("", |h| h.id.as_str()),
                })),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("{err:#}") })),
        ),
    }
}

async fn invalidate_handler(State(state): State<EmbedServerState>) -> Json<Value> {
    if let Some(ref mem) = state.memory {
        mem.invalidate_local_cache().await;
    }
    Json(json!({ "ok": true }))
}

fn parse_loopback_addr(embed_url: &str) -> Option<(SocketAddr, String)> {
    let url = reqwest::Url::parse(embed_url.trim()).ok()?;
    let host = url.host_str()?;
    let port = url.port().unwrap_or(7451);
    let ip: std::net::IpAddr = match host {
        "127.0.0.1" => "127.0.0.1".parse().ok()?,
        "localhost" => "127.0.0.1".parse().ok()?,
        "::1" => "::1".parse().ok()?,
        _ => return None,
    };
    let addr = SocketAddr::new(ip, port);
    let health = format!("http://{addr}/health");
    Some((addr, health))
}

fn build_router(state: EmbedServerState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/embed", post(embed_handler))
        .route("/recall", post(recall_handler))
        .route("/invalidate", post(invalidate_handler))
        .with_state(state)
}

/// Inspect `cfg.memory.embed_url`: if nothing external owns the local `/embed` endpoint yet,
/// instantiate ONE shared `LocalFastEmbedder` in-process and expose `/embed` + `/recall` + `/invalidate`
/// so CLI and external MCP clients reuse the warm model without loading duplicate 612MB ONNX weights.
pub async fn prepare_shared_local_embedder(
    cfg: &AgentConfig,
) -> Option<(SocketAddr, Arc<LocalFastEmbedder>)> {
    if !cfg.memory.enabled {
        return None;
    }
    let prov = cfg.memory.embed_provider.trim().to_ascii_lowercase();
    if prov != "" && prov != "fastembed" {
        return None;
    }
    let (addr, health_url) = parse_loopback_addr(&cfg.memory.embed_url)?;

    let probe = reqwest::Client::builder()
        .timeout(Duration::from_millis(250))
        .build()
        .ok()?;
    if probe
        .get(&health_url)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
    {
        tracing::info!(
            url = %health_url,
            "external embed daemon already active; reusing shared HTTP endpoint"
        );
        return None;
    }

    let embedder = Arc::new(build_direct_local_embedder(&cfg.memory));
    Some((addr, embedder))
}

/// Spawn the `/embed` HTTP listener on `addr` bound to `embedder` and `memory`.
pub async fn spawn_embed_listener(
    addr: SocketAddr,
    cfg: AgentConfig,
    embedder: Arc<LocalFastEmbedder>,
    memory: Arc<KaedeMemory>,
) {
    let warm = Arc::clone(&embedder);
    tokio::spawn(async move {
        if let Err(err) = warm.warm_up().await {
            tracing::warn!(error = %err, "background FastEmbed model warmup failed (will retry on first request)");
        } else {
            tracing::info!(model = %warm.model_name(), "FastEmbed ONNX model loaded and warm in memory");
        }
    });

    match TcpListener::bind(addr).await {
        Ok(listener) => {
            tracing::info!(%addr, "Kaede Memory HTTP embed/recall listener active");
            let state = EmbedServerState {
                cfg,
                embedder,
                memory: Some(memory),
            };
            tokio::spawn(async move {
                if let Err(err) = axum::serve(listener, build_router(state)).await {
                    tracing::warn!(error = %err, "embed HTTP listener exited");
                }
            });
        }
        Err(err) => {
            tracing::warn!(%addr, error = %err, "could not bind local embed HTTP listener; daemon keeps direct in-process FastEmbed");
        }
    }
}

/// Foreground HTTP service (`kaede memory service`) sharing the Jina FastEmbed model on localhost.
pub async fn run_standalone_embed_service(
    cfg: AgentConfig,
    paths: KaedePaths,
) -> anyhow::Result<()> {
    paths.ensure_dirs()?;
    let (addr, _) = parse_loopback_addr(&cfg.memory.embed_url)
        .unwrap_or_else(|| ("127.0.0.1:7451".parse().unwrap(), String::new()));

    let env_map = cfg.load_env_map(&paths);
    let q_key = cfg.resolve_secret(&cfg.memory.qdrant_api_key, &cfg.memory.qdrant_api_key_env, &env_map);
    let embedder = Arc::new(build_direct_local_embedder(&cfg.memory));
    embedder.warm_up().await?;

    let mut mem = KaedeMemory::open_with_embedder(cfg.memory.clone(), q_key, embedder.clone())?;
    let vault = kaede_memory::CredentialVault::open(&paths.vault_db, &paths.vault_key)?;
    mem = mem.with_vault(Arc::new(vault));
    let mem = Arc::new(mem);
    let _ = mem.ensure_ready().await;

    let listener = TcpListener::bind(addr).await?;
    tracing::info!(%addr, model = %cfg.memory.embed_model, "Kaede Memory service listening");
    let state = EmbedServerState {
        cfg,
        embedder,
        memory: Some(mem),
    };
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}
