use anyhow::{Context, bail};
use async_trait::async_trait;
use fastembed::{
    InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel,
};
use kaede_core::config::MemoryConfig;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, OnceCell};

#[derive(Debug, Clone, Copy)]
pub enum EmbedKind {
    Query,
    Document,
}

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed(&self, texts: &[String], kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>>;

    async fn embed_one(&self, text: &str, kind: EmbedKind) -> anyhow::Result<Vec<f32>> {
        let mut vecs = self.embed(&[text.to_string()], kind).await?;
        vecs.pop().context("embedding response returned zero vectors")
    }
}

/// Calls a local HTTP embedding daemon (e.g. `POST http://127.0.0.1:7451/embed`).
pub struct HttpEmbedder {
    client: Client,
    url: String,
}

impl HttpEmbedder {
    pub fn new(url: String) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .expect("reqwest client");
        Self { client, url }
    }
}

#[derive(Serialize)]
struct HttpEmbedReq<'a> {
    texts: &'a [String],
    kind: &'a str,
}

#[derive(Deserialize)]
struct HttpEmbedResp {
    vectors: Vec<Vec<f32>>,
}

#[async_trait]
impl Embedder for HttpEmbedder {
    async fn embed(&self, texts: &[String], kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let kind_str = match kind {
            EmbedKind::Query => "query",
            EmbedKind::Document => "document",
        };
        let resp = self
            .client
            .post(&self.url)
            .json(&HttpEmbedReq {
                texts,
                kind: kind_str,
            })
            .send()
            .await
            .with_context(|| format!("failed to contact embed daemon at {}", self.url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("embed daemon returned {status}: {body}");
        }
        let parsed: HttpEmbedResp = resp.json().await?;
        Ok(parsed.vectors)
    }
}

/// Calls any OpenAI-compatible `/v1/embeddings` endpoint (Ollama, llama-server, OpenAI).
pub struct OpenAiEmbedder {
    client: Client,
    url: String,
    api_key: String,
    model: String,
}

impl OpenAiEmbedder {
    pub fn new(url: String, api_key: String, model: String) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("reqwest client");
        Self {
            client,
            url,
            api_key,
            model,
        }
    }
}

#[derive(Serialize)]
struct OpenAiEmbedReq<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct OpenAiEmbedResp {
    data: Vec<OpenAiEmbedItem>,
}

#[derive(Deserialize)]
struct OpenAiEmbedItem {
    embedding: Vec<f32>,
}

#[async_trait]
impl Embedder for OpenAiEmbedder {
    async fn embed(&self, texts: &[String], _kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut req = self.client.post(&self.url).json(&OpenAiEmbedReq {
            model: &self.model,
            input: texts,
        });
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("failed to call embeddings endpoint {}", self.url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("embeddings endpoint returned {status}: {body}");
        }
        let parsed: OpenAiEmbedResp = resp.json().await?;
        Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
    }
}

/// Resolve the FastEmbed cache directory (`FASTEMBED_CACHE_PATH`, `FASTEMBED_CACHE_DIR`, or `~/.cache/fastembed`).
pub fn fastembed_cache_root() -> PathBuf {
    for var in ["FASTEMBED_CACHE_PATH", "FASTEMBED_CACHE_DIR"] {
        if let Some(val) = std::env::var_os(var)
            && !val.is_empty()
        {
            return PathBuf::from(val);
        }
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("fastembed")
}

/// Canonical HuggingFace-style repository folder name used by both Python and Rust FastEmbed.
pub fn model_repo_dir(cache_root: &Path, model_name: &str) -> PathBuf {
    let slug = format!("models--{}", model_name.trim().replace('/', "--"));
    cache_root.join(slug)
}

fn snapshot_onnx_path(snapshot: &Path) -> Option<PathBuf> {
    let nested = snapshot.join("onnx/model.onnx");
    if nested.exists() {
        return Some(nested);
    }
    let flat = snapshot.join("model.onnx");
    if flat.exists() {
        return Some(flat);
    }
    None
}

fn snapshot_is_complete(snapshot: &Path) -> bool {
    snapshot_onnx_path(snapshot).is_some()
        && snapshot.join("tokenizer.json").exists()
        && snapshot.join("config.json").exists()
        && snapshot.join("special_tokens_map.json").exists()
        && snapshot.join("tokenizer_config.json").exists()
}

/// Locate an already-downloaded complete model snapshot directory in the FastEmbed cache.
pub fn find_cached_snapshot(cache_root: &Path, model_name: &str) -> Option<PathBuf> {
    let snapshots_dir = model_repo_dir(cache_root, model_name).join("snapshots");
    let entries = std::fs::read_dir(&snapshots_dir).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.into_iter().find(|d| snapshot_is_complete(d))
}

async fn download_hf_file(
    client: &Client,
    model_name: &str,
    rel_path: &str,
    dest: &Path,
) -> anyhow::Result<()> {
    if dest.exists() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        model_name.trim(),
        rel_path
    );
    let tmp = dest.with_extension("part");
    let mut resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed downloading {url}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("HuggingFace download {url} failed with {status}: {body}");
    }
    let mut file = std::fs::File::create(&tmp)?;
    while let Some(chunk) = resp.chunk().await? {
        file.write_all(&chunk)?;
    }
    file.flush()?;
    drop(file);
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Ensure all ONNX and tokenizer files for `model_name` exist locally, downloading cleanly if missing.
pub async fn ensure_model_files(cache_root: &Path, model_name: &str) -> anyhow::Result<PathBuf> {
    let model = if model_name.trim().is_empty() {
        "jinaai/jina-embeddings-v2-base-es"
    } else {
        model_name.trim()
    };
    if let Some(existing) = find_cached_snapshot(cache_root, model) {
        return Ok(existing);
    }

    let snapshot = model_repo_dir(cache_root, model)
        .join("snapshots")
        .join("main");
    let client = Client::builder()
        .timeout(Duration::from_secs(600))
        .build()?;

    const REQUIRED: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "onnx/model.onnx",
    ];
    for rel in REQUIRED {
        let dest = snapshot.join(rel);
        download_hf_file(&client, model, rel, &dest).await?;
    }
    if !snapshot_is_complete(&snapshot) {
        bail!(
            "downloaded model files in {} are incomplete",
            snapshot.display()
        );
    }
    Ok(snapshot)
}

fn load_local_text_embedding(snapshot: &Path) -> anyhow::Result<TextEmbedding> {
    let onnx_path = snapshot_onnx_path(snapshot).with_context(|| {
        format!(
            "missing onnx/model.onnx or model.onnx in {}",
            snapshot.display()
        )
    })?;
    let config_bytes = std::fs::read(snapshot.join("config.json"))
        .with_context(|| format!("failed to read config.json in {}", snapshot.display()))?;
    let cfg_json: Value = serde_json::from_slice(&config_bytes).unwrap_or(Value::Null);
    let max_len = cfg_json
        .get("model_max_length")
        .or_else(|| cfg_json.get("max_position_embeddings"))
        .and_then(|v| v.as_u64())
        .map(|n| (n as usize).clamp(128, 8192))
        .unwrap_or(8192);
    let pooling = match cfg_json
        .get("emb_pooler")
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("cls") => Pooling::Cls,
        _ => Pooling::Mean,
    };

    let onnx_bytes = std::fs::read(&onnx_path)?;
    let tokenizer_files = TokenizerFiles {
        tokenizer_file: std::fs::read(snapshot.join("tokenizer.json"))?,
        config_file: config_bytes,
        special_tokens_map_file: std::fs::read(snapshot.join("special_tokens_map.json"))?,
        tokenizer_config_file: std::fs::read(snapshot.join("tokenizer_config.json"))?,
    };
    let user_model = UserDefinedEmbeddingModel::new(onnx_bytes, tokenizer_files).with_pooling(pooling);
    let opts = InitOptionsUserDefined::new().with_max_length(max_len);
    TextEmbedding::try_new_from_user_defined(user_model, opts)
        .map_err(|e| anyhow::anyhow!("failed loading FastEmbed ONNX model: {e}"))
}

/// Native in-process FastEmbed ONNX embedder running `jinaai/jina-embeddings-v2-base-es` (768-dim Mean pooling).
pub struct LocalFastEmbedder {
    model_name: String,
    cache_root: PathBuf,
    engine: OnceCell<Arc<std::sync::Mutex<TextEmbedding>>>,
}

impl LocalFastEmbedder {
    pub fn new(model_name: String) -> Self {
        let model = if model_name.trim().is_empty() {
            "jinaai/jina-embeddings-v2-base-es".to_string()
        } else {
            model_name.trim().to_string()
        };
        Self {
            model_name: model,
            cache_root: fastembed_cache_root(),
            engine: OnceCell::new(),
        }
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub async fn warm_up(&self) -> anyhow::Result<()> {
        let _ = self.get_or_init().await?;
        Ok(())
    }

    async fn get_or_init(&self) -> anyhow::Result<&Arc<std::sync::Mutex<TextEmbedding>>> {
        self.engine
            .get_or_try_init(|| async {
                let snapshot = ensure_model_files(&self.cache_root, &self.model_name).await?;
                let loaded = tokio::task::spawn_blocking(move || load_local_text_embedding(&snapshot))
                    .await
                    .context("FastEmbed loader task panicked")??;
                Ok(Arc::new(std::sync::Mutex::new(loaded)))
            })
            .await
    }
}

#[async_trait]
impl Embedder for LocalFastEmbedder {
    async fn embed(&self, texts: &[String], _kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let engine = self.get_or_init().await?.clone();
        let owned = texts.to_vec();
        tokio::task::spawn_blocking(move || {
            let mut guard = engine
                .lock()
                .map_err(|_| anyhow::anyhow!("FastEmbed mutex poisoned"))?;
            guard
                .embed(owned, None)
                .map_err(|e| anyhow::anyhow!("FastEmbed inference failed: {e}"))
        })
        .await
        .context("FastEmbed inference task panicked")?
    }
}

/// FastEmbed embedder that reuses an already-warm HTTP `/embed` daemon when running
/// (preventing duplicate 612MB model loads across CLI/MCP processes) and transparently runs
/// native in-process ONNX inference when no HTTP daemon is active.
pub struct SmartFastEmbedder {
    http: Option<HttpEmbedder>,
    health_url: Option<String>,
    probe: Client,
    health_cache: Mutex<(Option<Instant>, bool)>,
    local: Arc<LocalFastEmbedder>,
}

impl SmartFastEmbedder {
    pub fn new(embed_url: String, model_name: String) -> Self {
        let trimmed = embed_url.trim().to_string();
        let (http, health_url) = if trimmed.is_empty() {
            (None, None)
        } else {
            let h = trimmed
                .strip_suffix("/embed")
                .map(|prefix| format!("{prefix}/health"))
                .unwrap_or_else(|| format!("{}/health", trimmed.trim_end_matches('/')));
            (Some(HttpEmbedder::new(trimmed)), Some(h))
        };
        let probe = Client::builder()
            .timeout(Duration::from_millis(250))
            .build()
            .expect("reqwest client");
        Self {
            http,
            health_url,
            probe,
            health_cache: Mutex::new((None, false)),
            local: Arc::new(LocalFastEmbedder::new(model_name)),
        }
    }

    async fn http_daemon_available(&self) -> bool {
        let Some(ref health_url) = self.health_url else {
            return false;
        };
        {
            let guard = self.health_cache.lock().await;
            if let (Some(at), alive) = *guard
                && at.elapsed() < Duration::from_secs(15)
            {
                return alive;
            }
        }
        let alive = self
            .probe
            .get(health_url)
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        let mut guard = self.health_cache.lock().await;
        *guard = (Some(Instant::now()), alive);
        alive
    }
}

#[async_trait]
impl Embedder for SmartFastEmbedder {
    async fn embed(&self, texts: &[String], kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ref http) = self.http
            && self.http_daemon_available().await
        {
            match http.embed(texts, kind).await {
                Ok(vecs) => return Ok(vecs),
                Err(_) => {
                    let mut guard = self.health_cache.lock().await;
                    *guard = (Some(Instant::now()), false);
                }
            }
        }
        self.local.embed(texts, kind).await
    }
}

/// Build the production embedder from `MemoryConfig`.
pub fn build_embedder(cfg: &MemoryConfig, api_key: String) -> anyhow::Result<Box<dyn Embedder>> {
    match cfg.embed_provider.trim().to_lowercase().as_str() {
        "openai" => Ok(Box::new(OpenAiEmbedder::new(
            cfg.embed_url.clone(),
            api_key,
            cfg.embed_model.clone(),
        ))),
        "http" => {
            if cfg.embed_url.trim().is_empty() {
                bail!("memory.embed_provider='http' requires non-empty memory.embed_url");
            }
            Ok(Box::new(HttpEmbedder::new(cfg.embed_url.clone())))
        }
        "" | "fastembed" => Ok(Box::new(SmartFastEmbedder::new(
            cfg.embed_url.clone(),
            cfg.embed_model.clone(),
        ))),
        other => bail!(
            "unsupported embed_provider '{other}'; Kaede Memory requires neural embeddings ('fastembed', 'http', or 'openai')"
        ),
    }
}

/// Build a direct in-process `LocalFastEmbedder` (used when hosting the local `/embed` HTTP server).
pub fn build_direct_local_embedder(cfg: &MemoryConfig) -> LocalFastEmbedder {
    LocalFastEmbedder::new(cfg.embed_model.clone())
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    pub struct TestHashEmbedder {
        dim: usize,
    }

    impl TestHashEmbedder {
        pub fn new(dim: usize) -> Self {
            Self { dim: dim.max(64) }
        }

        fn fold_ascii_lower(text: &str) -> String {
            let mut out = String::with_capacity(text.len());
            for ch in text.chars() {
                for lc in ch.to_lowercase() {
                    let mapped = match lc {
                        'á' | 'à' | 'ä' | 'â' => 'a',
                        'é' | 'è' | 'ë' | 'ê' => 'e',
                        'í' | 'ì' | 'ï' | 'î' => 'i',
                        'ó' | 'ò' | 'ö' | 'ô' => 'o',
                        'ú' | 'ù' | 'ü' | 'û' => 'u',
                        'ñ' => 'n',
                        _ => lc,
                    };
                    out.push(mapped);
                }
            }
            out
        }

        pub fn vectorize(&self, text: &str) -> Vec<f32> {
            let mut vec = vec![0.0f32; self.dim];
            let lower = Self::fold_ascii_lower(text);
            let tokens: Vec<&str> = lower
                .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '/')
                .filter(|t| t.len() >= 2)
                .collect();

            const BUCKETS: &[(&str, &[&str])] = &[
                (
                    "job_search",
                    &[
                        "trabajo",
                        "empleo",
                        "vacante",
                        "postul",
                        "oferta",
                        "job",
                        "career",
                        "busc",
                    ],
                ),
                (
                    "workflow",
                    &["workflow", "flujo", "procedimiento", "pasos"],
                ),
            ];

            for tok in &tokens {
                Self::add_feature(&mut vec, tok.as_bytes(), 1.5);
                if tok.len() >= 5 && tok.is_char_boundary(5) {
                    Self::add_feature(&mut vec, format!("stem:{}", &tok[..5]).as_bytes(), 0.7);
                }
                for (bucket, terms) in BUCKETS {
                    if terms
                        .iter()
                        .any(|term| *tok == *term || (term.len() >= 4 && tok.starts_with(term)))
                    {
                        Self::add_feature(&mut vec, format!("concept:{bucket}").as_bytes(), 3.0);
                    }
                }
                let bytes = tok.as_bytes();
                if bytes.len() >= 3 {
                    for win in bytes.windows(3) {
                        Self::add_feature(&mut vec, win, 0.55);
                    }
                }
            }
            let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                for v in &mut vec {
                    *v /= norm;
                }
            }
            vec
        }

        fn add_feature(vec: &mut [f32], bytes: &[u8], weight: f32) {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            let idx = (h as usize) % vec.len();
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            vec[idx] += sign * weight;
        }
    }

    #[async_trait]
    impl Embedder for TestHashEmbedder {
        async fn embed(&self, texts: &[String], _kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|t| self.vectorize(t)).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_embedder_rejects_removed_lexical_provider() {
        let cfg = MemoryConfig {
            embed_provider: "lexical".into(),
            ..Default::default()
        };
        assert!(build_embedder(&cfg, String::new()).is_err());

        let ok_cfg = MemoryConfig::default();
        assert!(build_embedder(&ok_cfg, String::new()).is_ok());
    }

    #[test]
    fn model_repo_dir_matches_huggingface_cache_layout() {
        let p = model_repo_dir(
            Path::new("/tmp/fastembed"),
            "jinaai/jina-embeddings-v2-base-es",
        );
        assert_eq!(
            p,
            PathBuf::from("/tmp/fastembed/models--jinaai--jina-embeddings-v2-base-es")
        );
    }

    #[tokio::test]
    #[ignore = "requires local jina-embeddings-v2-base-es cache and running 127.0.0.1:7451/embed daemon"]
    async fn rust_fastembed_matches_python_jina_vectors_1_to_1() {
        let local = LocalFastEmbedder::new("jinaai/jina-embeddings-v2-base-es".into());
        let http = HttpEmbedder::new("http://127.0.0.1:7451/embed".into());
        let samples = vec![
            "búscame trabajo remoto de backend en Rust".to_string(),
            "postularme a ofertas laborales en LinkedIn y GetOnBoard".to_string(),
        ];
        let v_rust = local.embed(&samples, EmbedKind::Query).await.unwrap();
        let v_py = http.embed(&samples, EmbedKind::Query).await.unwrap();
        assert_eq!(v_rust.len(), 2);
        assert_eq!(v_rust[0].len(), 768);
        assert_eq!(v_py[0].len(), 768);

        for (a, b) in v_rust.iter().zip(v_py.iter()) {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = dot / (na * nb);
            assert!(cos > 0.999, "expected ~1.0 cosine parity, got {cos}");
        }
    }
}
