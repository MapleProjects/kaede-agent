use anyhow::{Context, bail};
use async_trait::async_trait;
use kaede_core::config::MemoryConfig;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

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

/// Deterministic normalized signed feature-hashing embedder for offline zero-dependency setups and tests.
pub struct LexicalEmbedder {
    dim: usize,
}

impl LexicalEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(64) }
    }

    pub fn vectorize(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let lower = text.to_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '/')
            .filter(|t| t.len() >= 2)
            .collect();

        for tok in &tokens {
            Self::add_feature(&mut vec, tok.as_bytes(), 1.5);
            let bytes = tok.as_bytes();
            if bytes.len() >= 3 {
                for win in bytes.windows(3) {
                    Self::add_feature(&mut vec, win, 0.7);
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
impl Embedder for LexicalEmbedder {
    async fn embed(&self, texts: &[String], _kind: EmbedKind) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.vectorize(t)).collect())
    }
}

pub fn build_embedder(cfg: &MemoryConfig, api_key: String) -> Box<dyn Embedder> {
    match cfg.embed_provider.trim().to_lowercase().as_str() {
        "openai" => Box::new(OpenAiEmbedder::new(
            cfg.embed_url.clone(),
            api_key,
            cfg.embed_model.clone(),
        )),
        "lexical" => Box::new(LexicalEmbedder::new(cfg.embed_dim)),
        _ => Box::new(HttpEmbedder::new(cfg.embed_url.clone())),
    }
}
