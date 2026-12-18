use crate::types::{BackendFilter, BackendPoint, DENSE_VECTOR};
use anyhow::{Context, bail};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::{Map, Value, json};
use std::time::Duration;

#[async_trait]
pub trait VectorBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    async fn ensure_collection(&self, collection: &str, dim: usize) -> anyhow::Result<bool>;

    async fn count_points(&self, collection: &str) -> anyhow::Result<usize>;

    async fn facet_entities(
        &self,
        collection: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, usize)>>;

    async fn query_points(
        &self,
        collection: &str,
        vector: &[f32],
        filter: Option<&BackendFilter>,
        limit: usize,
        score_threshold: Option<f32>,
    ) -> anyhow::Result<Vec<BackendPoint>>;

    async fn retrieve(&self, collection: &str, ids: &[String]) -> anyhow::Result<Vec<BackendPoint>>;

    async fn upsert(
        &self,
        collection: &str,
        id: &str,
        vector: Vec<f32>,
        payload: Map<String, Value>,
    ) -> anyhow::Result<()>;

    async fn set_payload(
        &self,
        collection: &str,
        id: &str,
        patch: Map<String, Value>,
    ) -> anyhow::Result<()>;

    async fn overwrite_payload(
        &self,
        collection: &str,
        id: &str,
        payload: Map<String, Value>,
    ) -> anyhow::Result<()>;

    async fn delete_points(&self, collection: &str, ids: &[String]) -> anyhow::Result<()>;

    async fn scroll(
        &self,
        collection: &str,
        filter: Option<&BackendFilter>,
        limit: usize,
        offset: Option<Value>,
        with_vectors: bool,
    ) -> anyhow::Result<(Vec<BackendPoint>, Option<Value>)>;
}

/// Pure Rust REST client for Qdrant matching Kaede Recall's exact collection and payload schema.
pub struct QdrantBackend {
    client: Client,
    base_url: String,
    api_key: String,
}

impl QdrantBackend {
    pub fn new(base_url: String, api_key: String) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
            .expect("reqwest client");
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
        }
    }

    fn apply_auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if self.api_key.is_empty() {
            builder
        } else {
            builder.header("api-key", &self.api_key)
        }
    }

    async fn send_json(&self, req: reqwest::RequestBuilder) -> anyhow::Result<Value> {
        let mut attempt = 0u32;
        loop {
            let cloned = req
                .try_clone()
                .context("internal error cloning Qdrant request")?;
            let res = self.apply_auth(cloned).send().await;
            match res {
                Ok(resp) if resp.status().is_success() => {
                    let body: Value = resp.json().await?;
                    return Ok(body);
                }
                Ok(resp) if resp.status().as_u16() == 404 => {
                    let body = resp.text().await.unwrap_or_default();
                    bail!("404: {body}");
                }
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    if (status.is_server_error() || status.as_u16() == 429) && attempt < 2 {
                        attempt += 1;
                        tokio::time::sleep(Duration::from_millis(200 * attempt as u64)).await;
                        continue;
                    }
                    bail!("Qdrant HTTP {status}: {body}");
                }
                Err(err) => {
                    if attempt < 2 {
                        attempt += 1;
                        tokio::time::sleep(Duration::from_millis(200 * attempt as u64)).await;
                        continue;
                    }
                    return Err(err).context("Qdrant request failed");
                }
            }
        }
    }

    fn filter_to_json(filter: &BackendFilter) -> Option<Value> {
        let mut must = Vec::new();
        let mut must_not = Vec::new();
        let mut should = Vec::new();

        if !filter.kinds.is_empty() {
            must.push(json!({ "key": "kind", "match": { "any": filter.kinds } }));
        }
        if let Some(ref scope) = filter.scope {
            must.push(json!({ "key": "scope", "match": { "value": scope } }));
        }
        if let Some(ref project) = filter.project {
            must.push(json!({ "key": "project", "match": { "value": project } }));
        } else if filter.project_is_empty {
            must.push(json!({ "is_empty": { "key": "project" } }));
        }
        if let Some(ref status) = filter.status {
            must.push(json!({ "key": "status", "match": { "value": status } }));
        }
        if !filter.entities.is_empty() {
            must.push(json!({ "key": "entities", "match": { "any": filter.entities } }));
        }
        for (k, v) in &filter.extra {
            must.push(json!({ "key": k, "match": { "value": v } }));
        }
        if filter.must_not_superseded {
            must_not.push(json!({ "key": "status", "match": { "value": "superseded" } }));
        }
        if filter.must_not_deprecated {
            must_not.push(json!({ "key": "deprecated", "match": { "value": true } }));
        }
        for term in &filter.text_should_any {
            should.push(json!({ "key": "text", "match": { "text": term } }));
        }

        if must.is_empty() && must_not.is_empty() && should.is_empty() {
            return None;
        }
        let mut obj = Map::new();
        if !must.is_empty() {
            obj.insert("must".into(), Value::Array(must));
        }
        if !must_not.is_empty() {
            obj.insert("must_not".into(), Value::Array(must_not));
        }
        if !should.is_empty() {
            obj.insert("should".into(), Value::Array(should));
        }
        Some(Value::Object(obj))
    }

    fn parse_point(val: &Value) -> Option<BackendPoint> {
        let id = match val.get("id")? {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => return None,
        };
        let score = val
            .get("score")
            .and_then(|s| s.as_f64())
            .unwrap_or(0.0) as f32;
        let payload = val
            .get("payload")
            .and_then(|p| p.as_object())
            .cloned()
            .unwrap_or_default();
        let vector = val.get("vector").and_then(|v| {
            if let Some(arr) = v.as_array() {
                Some(
                    arr.iter()
                        .filter_map(|x| x.as_f64().map(|f| f as f32))
                        .collect(),
                )
            } else {
                v.get(DENSE_VECTOR).and_then(|d| {
                    d.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                })
            }
        });
        Some(BackendPoint {
            id,
            score,
            payload,
            vector,
        })
    }
}

const KEYWORD_FIELDS: &[&str] = &[
    "kind",
    "scope",
    "status",
    "project",
    "entity",
    "repo",
    "host",
    "tags",
    "rel",
    "from_id",
    "to_id",
    "procedure_id",
    "hash",
    "source",
    "superseded_by",
    "entities",
];
const DATETIME_FIELDS: &[&str] = &["created_at", "updated_at", "valid_from", "valid_to"];

#[async_trait]
impl VectorBackend for QdrantBackend {
    fn backend_name(&self) -> &'static str {
        "qdrant"
    }

    async fn ensure_collection(&self, collection: &str, dim: usize) -> anyhow::Result<bool> {
        let url = format!("{}/collections/{collection}", self.base_url);
        let exists = self
            .apply_auth(self.client.get(&url))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        if exists {
            return Ok(false);
        }

        let create_body = json!({
            "vectors": {
                (DENSE_VECTOR): {
                    "size": dim,
                    "distance": "Cosine"
                }
            },
            "on_disk_payload": true
        });
        let _ = self.send_json(self.client.put(&url).json(&create_body)).await?;

        let idx_url = format!("{}/collections/{collection}/index?wait=true", self.base_url);
        for field in KEYWORD_FIELDS {
            let _ = self
                .send_json(
                    self.client
                        .put(&idx_url)
                        .json(&json!({ "field_name": field, "field_schema": "keyword" })),
                )
                .await;
        }
        for field in DATETIME_FIELDS {
            let _ = self
                .send_json(
                    self.client
                        .put(&idx_url)
                        .json(&json!({ "field_name": field, "field_schema": "datetime" })),
                )
                .await;
        }
        let _ = self
            .send_json(
                self.client
                    .put(&idx_url)
                    .json(&json!({ "field_name": "deprecated", "field_schema": "bool" })),
            )
            .await;
        let _ = self
            .send_json(self.client.put(&idx_url).json(&json!({
                "field_name": "text",
                "field_schema": {
                    "type": "text",
                    "tokenizer": "word",
                    "lowercase": true
                }
            })))
            .await;
        Ok(true)
    }

    async fn count_points(&self, collection: &str) -> anyhow::Result<usize> {
        let url = format!("{}/collections/{collection}/points/count", self.base_url);
        let res = self
            .send_json(self.client.post(&url).json(&json!({ "exact": true })))
            .await?;
        Ok(res["result"]["count"].as_u64().unwrap_or(0) as usize)
    }

    async fn facet_entities(
        &self,
        collection: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<(String, usize)>> {
        let url = format!("{}/collections/{collection}/facet", self.base_url);
        let body = json!({
            "key": "entities",
            "limit": limit,
            "exact": true
        });
        let res = self.send_json(self.client.post(&url).json(&body)).await?;
        let mut out = Vec::new();
        if let Some(hits) = res["result"]["hits"].as_array() {
            for hit in hits {
                if let Some(val) = hit["value"].as_str() {
                    let count = hit["count"].as_u64().unwrap_or(0) as usize;
                    out.push((val.to_string(), count));
                }
            }
        }
        Ok(out)
    }

    async fn query_points(
        &self,
        collection: &str,
        vector: &[f32],
        filter: Option<&BackendFilter>,
        limit: usize,
        score_threshold: Option<f32>,
    ) -> anyhow::Result<Vec<BackendPoint>> {
        let url = format!("{}/collections/{collection}/points/query", self.base_url);
        let mut body = Map::new();
        body.insert("query".into(), json!(vector));
        body.insert("using".into(), json!(DENSE_VECTOR));
        body.insert("limit".into(), json!(limit));
        body.insert("with_payload".into(), json!(true));
        body.insert("with_vector".into(), json!(false));
        if let Some(f) = filter.and_then(Self::filter_to_json) {
            body.insert("filter".into(), f);
        }
        if let Some(th) = score_threshold {
            body.insert("score_threshold".into(), json!(th));
        }

        let res = self
            .send_json(self.client.post(&url).json(&Value::Object(body)))
            .await?;
        let points = res["result"]["points"]
            .as_array()
            .or_else(|| res["result"].as_array())
            .cloned()
            .unwrap_or_default();
        Ok(points.iter().filter_map(Self::parse_point).collect())
    }

    async fn retrieve(&self, collection: &str, ids: &[String]) -> anyhow::Result<Vec<BackendPoint>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/collections/{collection}/points", self.base_url);
        let body = json!({
            "ids": ids,
            "with_payload": true,
            "with_vector": false
        });
        let res = self.send_json(self.client.post(&url).json(&body)).await?;
        let points = res["result"].as_array().cloned().unwrap_or_default();
        Ok(points.iter().filter_map(Self::parse_point).collect())
    }

    async fn upsert(
        &self,
        collection: &str,
        id: &str,
        vector: Vec<f32>,
        payload: Map<String, Value>,
    ) -> anyhow::Result<()> {
        let url = format!("{}/collections/{collection}/points?wait=true", self.base_url);
        let body = json!({
            "points": [{
                "id": id,
                "vector": { (DENSE_VECTOR): vector },
                "payload": payload
            }]
        });
        let _ = self.send_json(self.client.put(&url).json(&body)).await?;
        Ok(())
    }

    async fn set_payload(
        &self,
        collection: &str,
        id: &str,
        patch: Map<String, Value>,
    ) -> anyhow::Result<()> {
        let url = format!(
            "{}/collections/{collection}/points/payload?wait=true",
            self.base_url
        );
        let body = json!({
            "payload": patch,
            "points": [id]
        });
        let _ = self.send_json(self.client.post(&url).json(&body)).await?;
        Ok(())
    }

    async fn overwrite_payload(
        &self,
        collection: &str,
        id: &str,
        payload: Map<String, Value>,
    ) -> anyhow::Result<()> {
        let url = format!(
            "{}/collections/{collection}/points/payload?wait=true",
            self.base_url
        );
        let body = json!({
            "payload": payload,
            "points": [id]
        });
        let _ = self.send_json(self.client.put(&url).json(&body)).await?;
        Ok(())
    }

    async fn delete_points(&self, collection: &str, ids: &[String]) -> anyhow::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let url = format!(
            "{}/collections/{collection}/points/delete?wait=true",
            self.base_url
        );
        let body = json!({ "points": ids });
        let _ = self.send_json(self.client.post(&url).json(&body)).await?;
        Ok(())
    }

    async fn scroll(
        &self,
        collection: &str,
        filter: Option<&BackendFilter>,
        limit: usize,
        offset: Option<Value>,
        with_vectors: bool,
    ) -> anyhow::Result<(Vec<BackendPoint>, Option<Value>)> {
        let url = format!("{}/collections/{collection}/points/scroll", self.base_url);
        let mut body = Map::new();
        body.insert("limit".into(), json!(limit));
        body.insert("with_payload".into(), json!(true));
        body.insert("with_vector".into(), json!(with_vectors));
        if let Some(off) = offset {
            body.insert("offset".into(), off);
        }
        if let Some(f) = filter.and_then(Self::filter_to_json) {
            body.insert("filter".into(), f);
        }
        let res = self
            .send_json(self.client.post(&url).json(&Value::Object(body)))
            .await?;
        let points = res["result"]["points"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter_map(Self::parse_point)
            .collect();
        let next = res["result"]
            .get("next_page_offset")
            .filter(|v| !v.is_null())
            .cloned();
        Ok((points, next))
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    /// Pure in-memory `VectorBackend` double used exclusively by unit tests.
    #[derive(Default)]
    pub struct MockVectorBackend {
        collections: Arc<Mutex<HashMap<String, Vec<(String, Vec<f32>, Map<String, Value>)>>>>,
    }

    impl MockVectorBackend {
        pub fn new() -> Self {
            Self::default()
        }

        fn matches_filter(payload: &Map<String, Value>, filter: &BackendFilter) -> bool {
            if !filter.kinds.is_empty() {
                let k = payload.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                if !filter.kinds.iter().any(|x| x == k) {
                    return false;
                }
            }
            if let Some(ref scope) = filter.scope {
                let s = payload.get("scope").and_then(|v| v.as_str()).unwrap_or("");
                if s != scope {
                    return false;
                }
            }
            if let Some(ref project) = filter.project {
                let p = payload.get("project").and_then(|v| v.as_str()).unwrap_or("");
                if p != project {
                    return false;
                }
            } else if filter.project_is_empty
                && payload
                    .get("project")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty())
            {
                return false;
            }
            if let Some(ref status) = filter.status {
                let st = payload.get("status").and_then(|v| v.as_str()).unwrap_or("");
                if st != status {
                    return false;
                }
            }
            if !filter.entities.is_empty() {
                let ents: Vec<&str> = payload
                    .get("entities")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                if !filter.entities.iter().any(|e| ents.contains(&e.as_str())) {
                    return false;
                }
            }
            for (k, expected) in &filter.extra {
                if payload.get(k) != Some(expected) {
                    return false;
                }
            }
            if filter.must_not_superseded
                && payload.get("status").and_then(|v| v.as_str()) == Some("superseded")
            {
                return false;
            }
            if filter.must_not_deprecated
                && payload.get("deprecated").and_then(|v| v.as_bool()) == Some(true)
            {
                return false;
            }
            if !filter.text_should_any.is_empty() {
                let body = payload
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                if !filter
                    .text_should_any
                    .iter()
                    .any(|term| body.contains(&term.to_lowercase()))
                {
                    return false;
                }
            }
            true
        }

        fn cosine(a: &[f32], b: &[f32]) -> f32 {
            if a.len() != b.len() || a.is_empty() {
                return 0.0;
            }
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for (x, y) in a.iter().zip(b.iter()) {
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            let denom = na.sqrt() * nb.sqrt();
            if denom == 0.0 { 0.0 } else { dot / denom }
        }
    }

    #[async_trait]
    impl VectorBackend for MockVectorBackend {
        fn backend_name(&self) -> &'static str {
            "mock"
        }

        async fn ensure_collection(&self, collection: &str, _dim: usize) -> anyhow::Result<bool> {
            let mut map = self.collections.lock().unwrap();
            let inserted = !map.contains_key(collection);
            map.entry(collection.to_string()).or_default();
            Ok(inserted)
        }

        async fn count_points(&self, collection: &str) -> anyhow::Result<usize> {
            let map = self.collections.lock().unwrap();
            Ok(map.get(collection).map_or(0, Vec::len))
        }

        async fn facet_entities(
            &self,
            collection: &str,
            limit: usize,
        ) -> anyhow::Result<Vec<(String, usize)>> {
            let map = self.collections.lock().unwrap();
            let mut counts: HashMap<String, usize> = HashMap::new();
            if let Some(items) = map.get(collection) {
                for (_, _, payload) in items {
                    if let Some(arr) = payload.get("entities").and_then(|v| v.as_array()) {
                        for v in arr {
                            if let Some(s) = v.as_str() {
                                *counts.entry(s.to_string()).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            let mut out: Vec<(String, usize)> = counts.into_iter().collect();
            out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out.truncate(limit);
            Ok(out)
        }

        async fn query_points(
            &self,
            collection: &str,
            vector: &[f32],
            filter: Option<&BackendFilter>,
            limit: usize,
            score_threshold: Option<f32>,
        ) -> anyhow::Result<Vec<BackendPoint>> {
            let map = self.collections.lock().unwrap();
            let mut scored = Vec::new();
            if let Some(items) = map.get(collection) {
                for (id, vec, payload) in items {
                    if let Some(f) = filter
                        && !Self::matches_filter(payload, f)
                    {
                        continue;
                    }
                    let score = Self::cosine(vector, vec);
                    if let Some(th) = score_threshold
                        && score < th
                    {
                        continue;
                    }
                    scored.push(BackendPoint {
                        id: id.clone(),
                        score,
                        payload: payload.clone(),
                        vector: None,
                    });
                }
            }
            scored.sort_by(|a, b| b.score.total_cmp(&a.score));
            scored.truncate(limit);
            Ok(scored)
        }

        async fn retrieve(
            &self,
            collection: &str,
            ids: &[String],
        ) -> anyhow::Result<Vec<BackendPoint>> {
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            let map = self.collections.lock().unwrap();
            let mut out = Vec::new();
            if let Some(items) = map.get(collection) {
                for want in ids {
                    if let Some((id, _, payload)) = items.iter().find(|(id, _, _)| id == want) {
                        out.push(BackendPoint {
                            id: id.clone(),
                            score: 1.0,
                            payload: payload.clone(),
                            vector: None,
                        });
                    }
                }
            }
            Ok(out)
        }

        async fn upsert(
            &self,
            collection: &str,
            id: &str,
            vector: Vec<f32>,
            payload: Map<String, Value>,
        ) -> anyhow::Result<()> {
            let mut map = self.collections.lock().unwrap();
            let items = map.entry(collection.to_string()).or_default();
            if let Some(slot) = items.iter_mut().find(|(eid, _, _)| eid == id) {
                slot.1 = vector;
                slot.2 = payload;
            } else {
                items.push((id.to_string(), vector, payload));
            }
            Ok(())
        }

        async fn set_payload(
            &self,
            collection: &str,
            id: &str,
            patch: Map<String, Value>,
        ) -> anyhow::Result<()> {
            let mut map = self.collections.lock().unwrap();
            if let Some(items) = map.get_mut(collection)
                && let Some((_, _, payload)) = items.iter_mut().find(|(eid, _, _)| eid == id)
            {
                for (k, v) in patch {
                    payload.insert(k, v);
                }
            }
            Ok(())
        }

        async fn overwrite_payload(
            &self,
            collection: &str,
            id: &str,
            payload: Map<String, Value>,
        ) -> anyhow::Result<()> {
            let mut map = self.collections.lock().unwrap();
            if let Some(items) = map.get_mut(collection)
                && let Some((_, _, slot)) = items.iter_mut().find(|(eid, _, _)| eid == id)
            {
                *slot = payload;
            }
            Ok(())
        }

        async fn delete_points(&self, collection: &str, ids: &[String]) -> anyhow::Result<()> {
            let mut map = self.collections.lock().unwrap();
            if let Some(items) = map.get_mut(collection) {
                items.retain(|(eid, _, _)| !ids.iter().any(|x| x == eid));
            }
            Ok(())
        }

        async fn scroll(
            &self,
            collection: &str,
            filter: Option<&BackendFilter>,
            limit: usize,
            offset: Option<Value>,
            with_vectors: bool,
        ) -> anyhow::Result<(Vec<BackendPoint>, Option<Value>)> {
            let skip = offset.and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let map = self.collections.lock().unwrap();
            let mut out = Vec::new();
            let mut matched_idx = 0usize;
            let mut has_more = false;
            if let Some(items) = map.get(collection) {
                for (id, vec, payload) in items {
                    if let Some(f) = filter
                        && !Self::matches_filter(payload, f)
                    {
                        continue;
                    }
                    if matched_idx < skip {
                        matched_idx += 1;
                        continue;
                    }
                    if out.len() >= limit {
                        has_more = true;
                        break;
                    }
                    out.push(BackendPoint {
                        id: id.clone(),
                        score: 0.0,
                        payload: payload.clone(),
                        vector: if with_vectors { Some(vec.clone()) } else { None },
                    });
                    matched_idx += 1;
                }
            }
            let next = if has_more {
                Some(json!(skip + out.len()))
            } else {
                None
            };
            Ok((out, next))
        }
    }
}
