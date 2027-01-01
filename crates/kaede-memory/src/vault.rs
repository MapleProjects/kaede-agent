//! Encrypted credential vault tree (`vault.db`) integrated with Kaede Memory.
//!
//! Secrets (passwords, API keys, tokens, account credentials) NEVER live in vector embeddings
//! or plain memory nodes. They are encrypted individually with ChaCha20-Poly1305 (`ring::aead`)
//! using a per-record random 96-bit nonce and AAD bound to the credential ID, while non-secret
//! metadata (`category`, `service`, `label`, `username`, `tags`, `entities`, `linked_ids`,
//! `secret_hint`) stays searchable in a hierarchical tree and synced as a masked pointer node
//! inside `KaedeMemory`.

use crate::engine::KaedeMemory;
use crate::entities::{extract_identifiers, merge_entities};
use crate::ids::point_id_for;
use crate::types::{WriteRequest};
use anyhow::{Context, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use chrono::Utc;
use regex::Regex;
use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use ring::rand::{SecureRandom, SystemRandom};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialSummary {
    pub id: String,
    pub category: String,
    pub service: String,
    pub label: String,
    pub kind: String,
    pub username: String,
    pub url: String,
    pub notes: String,
    pub tags: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    pub linked_ids: Vec<String>,
    pub secret_hint: String,
    pub created_at: String,
    pub updated_at: String,
    pub last_used_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialSecret {
    pub summary: CredentialSummary,
    pub secret: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialSaveRequest {
    pub id: Option<String>,
    pub category: Option<String>,
    pub service: String,
    pub label: Option<String>,
    pub kind: Option<String>,
    pub username: Option<String>,
    pub secret: String,
    pub url: Option<String>,
    pub notes: Option<String>,
    pub tags: Vec<String>,
    #[serde(default)]
    pub entities: Vec<String>,
    pub linked_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialUpdateRequest {
    pub id: String,
    pub category: Option<String>,
    pub service: Option<String>,
    pub label: Option<String>,
    pub kind: Option<String>,
    pub username: Option<String>,
    pub secret: Option<String>,
    pub url: Option<String>,
    pub notes: Option<String>,
    pub tags: Option<Vec<String>>,
    pub entities: Option<Vec<String>>,
    pub linked_ids: Option<Vec<String>>,
}

pub struct CredentialVault {
    conn: Arc<Mutex<Connection>>,
    key: [u8; 32],
    rng: SystemRandom,
}

impl CredentialVault {
    /// Open (or initialize) the encrypted SQLite credential vault and master key.
    pub fn open(db_path: &Path, key_path: &Path) -> anyhow::Result<Self> {
        let rng = SystemRandom::new();
        let key = load_or_create_key(key_path, &rng)?;

        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)
            .with_context(|| format!("failed to open credential vault at {}", db_path.display()))?;
        restrict_file_perms(db_path);

        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS credentials (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                service TEXT NOT NULL,
                label TEXT NOT NULL,
                kind TEXT NOT NULL,
                username TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                entities_json TEXT NOT NULL DEFAULT '[]',
                linked_ids_json TEXT NOT NULL DEFAULT '[]',
                secret_nonce BLOB NOT NULL,
                secret_cipher BLOB NOT NULL,
                secret_hint TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_used_at TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_cred_tree ON credentials(category, service, label);",
        )?;
        let _ = conn.execute(
            "ALTER TABLE credentials ADD COLUMN entities_json TEXT NOT NULL DEFAULT '[]'",
            [],
        );

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            key,
            rng,
        })
    }

    fn encrypt_secret(&self, id: &str, plaintext: &str) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        let mut nonce_bytes = [0u8; 12];
        self.rng
            .fill(&mut nonce_bytes)
            .map_err(|_| anyhow::anyhow!("CSPRNG failed generating nonce"))?;
        let unbound = UnboundKey::new(&CHACHA20_POLY1305, &self.key)
            .map_err(|_| anyhow::anyhow!("invalid ChaCha20-Poly1305 key"))?;
        let key = LessSafeKey::new(unbound);
        let nonce = Nonce::assume_unique_for_key(nonce_bytes);
        let mut buf = plaintext.as_bytes().to_vec();
        key.seal_in_place_append_tag(nonce, Aad::from(id.as_bytes()), &mut buf)
            .map_err(|_| anyhow::anyhow!("AEAD encryption failed"))?;
        Ok((nonce_bytes.to_vec(), buf))
    }

    fn decrypt_secret(
        &self,
        id: &str,
        nonce_raw: &[u8],
        cipher_raw: &[u8],
    ) -> anyhow::Result<String> {
        let nonce_arr: [u8; 12] = nonce_raw
            .try_into()
            .map_err(|_| anyhow::anyhow!("corrupted nonce length for credential '{id}'"))?;
        let unbound = UnboundKey::new(&CHACHA20_POLY1305, &self.key)
            .map_err(|_| anyhow::anyhow!("invalid ChaCha20-Poly1305 key"))?;
        let key = LessSafeKey::new(unbound);
        let nonce = Nonce::assume_unique_for_key(nonce_arr);
        let mut buf = cipher_raw.to_vec();
        let plain = key
            .open_in_place(nonce, Aad::from(id.as_bytes()), &mut buf)
            .map_err(|_| {
                anyhow::anyhow!(
                    "failed to decrypt credential '{id}' (wrong vault key or tampered data)"
                )
            })?;
        String::from_utf8(plain.to_vec()).context("decrypted secret is not valid UTF-8")
    }

    /// Store or update a credential, encrypting its secret and merging tags/entities/links.
    pub fn save(&self, req: CredentialSaveRequest) -> anyhow::Result<CredentialSummary> {
        let service = req.service.trim().to_lowercase();
        if service.is_empty() {
            bail!("Credential 'service' cannot be empty");
        }
        if req.secret.is_empty() {
            bail!("Credential 'secret' cannot be empty");
        }
        let kind = normalize_kind(req.kind.as_deref().unwrap_or("account"));
        let category = req
            .category
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_lowercase())
            .unwrap_or_else(|| infer_category(&service, &kind));
        let username = req.username.unwrap_or_default().trim().to_string();
        let label = req
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if username.is_empty() {
                    service.clone()
                } else {
                    format!("{service} ({username})")
                }
            });
        let url = req.url.unwrap_or_default().trim().to_string();
        let notes = req.notes.unwrap_or_default().trim().to_string();

        let id = req
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| make_cred_id(&category, &service, &label, &username));

        let (nonce, cipher) = self.encrypt_secret(&id, &req.secret)?;
        let secret_hint = mask_secret(&req.secret);
        let now = Utc::now().to_rfc3339();

        let extracted = extract_credential_entities(&category, &service, &label, &username, &url, &notes);
        let new_entities = merge_entities(&req.entities, &extracted);

        let conn = self.conn.lock().unwrap();
        let existing: Option<(String, String, String, String)> = conn
            .query_row(
                "SELECT tags_json, entities_json, linked_ids_json, created_at FROM credentials WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;

        let (tags, entities, linked_ids, created_at) =
            if let Some((t_raw, e_raw, l_raw, c_at)) = existing {
                let old_tags: Vec<String> = serde_json::from_str(&t_raw).unwrap_or_default();
                let old_ents: Vec<String> = serde_json::from_str(&e_raw).unwrap_or_default();
                let old_links: Vec<String> = serde_json::from_str(&l_raw).unwrap_or_default();
                (
                    merge_strings(old_tags, req.tags),
                    merge_entities(&old_ents, &new_entities),
                    merge_strings(old_links, req.linked_ids),
                    c_at,
                )
            } else {
                (
                    merge_strings(Vec::new(), req.tags),
                    new_entities,
                    merge_strings(Vec::new(), req.linked_ids),
                    now.clone(),
                )
            };

        let tags_json = serde_json::to_string(&tags)?;
        let entities_json = serde_json::to_string(&entities)?;
        let linked_json = serde_json::to_string(&linked_ids)?;

        conn.execute(
            "INSERT INTO credentials (
                id, category, service, label, kind, username, url, notes,
                tags_json, entities_json, linked_ids_json, secret_nonce, secret_cipher, secret_hint,
                created_at, updated_at, last_used_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, NULL)
            ON CONFLICT(id) DO UPDATE SET
                category = excluded.category,
                service = excluded.service,
                label = excluded.label,
                kind = excluded.kind,
                username = excluded.username,
                url = excluded.url,
                notes = excluded.notes,
                tags_json = excluded.tags_json,
                entities_json = excluded.entities_json,
                linked_ids_json = excluded.linked_ids_json,
                secret_nonce = excluded.secret_nonce,
                secret_cipher = excluded.secret_cipher,
                secret_hint = excluded.secret_hint,
                updated_at = excluded.updated_at",
            params![
                id,
                category,
                service,
                label,
                kind,
                username,
                url,
                notes,
                tags_json,
                entities_json,
                linked_json,
                nonce,
                cipher,
                secret_hint,
                created_at,
                now
            ],
        )?;

        Ok(CredentialSummary {
            id,
            category,
            service,
            label,
            kind,
            username,
            url,
            notes,
            tags,
            entities,
            linked_ids,
            secret_hint,
            created_at,
            updated_at: now,
            last_used_at: None,
        })
    }

    /// Edit metadata, tags, entities, links, and/or rotate secret on an existing credential.
    pub fn update(&self, req: CredentialUpdateRequest) -> anyhow::Result<Option<CredentialSummary>> {
        let id = req.id.trim().to_string();
        if id.is_empty() {
            bail!("Credential 'id' cannot be empty");
        }

        let existing = self.fetch_one_row(&id)?;
        let Some((mut summary, mut nonce, mut cipher)) = existing else {
            return Ok(None);
        };

        if let Some(cat) = req.category
            && !cat.trim().is_empty()
        {
            summary.category = cat.trim().to_lowercase();
        }
        if let Some(svc) = req.service
            && !svc.trim().is_empty()
        {
            summary.service = svc.trim().to_lowercase();
        }
        if let Some(lbl) = req.label
            && !lbl.trim().is_empty()
        {
            summary.label = lbl.trim().to_string();
        }
        if let Some(k) = req.kind
            && !k.trim().is_empty()
        {
            summary.kind = normalize_kind(&k);
        }
        if let Some(u) = req.username {
            summary.username = u.trim().to_string();
        }
        if let Some(u) = req.url {
            summary.url = u.trim().to_string();
        }
        if let Some(n) = req.notes {
            summary.notes = n.trim().to_string();
        }
        if let Some(t) = req.tags {
            summary.tags = merge_strings(Vec::new(), t);
        }
        if let Some(l) = req.linked_ids {
            summary.linked_ids = merge_strings(Vec::new(), l);
        }
        let extracted = extract_credential_entities(
            &summary.category,
            &summary.service,
            &summary.label,
            &summary.username,
            &summary.url,
            &summary.notes,
        );
        summary.entities = match req.entities {
            Some(explicit) => merge_entities(&explicit, &extracted),
            None => merge_entities(&summary.entities, &extracted),
        };

        if let Some(new_secret) = req.secret {
            if new_secret.is_empty() {
                bail!("Cannot set an empty credential secret");
            }
            let (n, c) = self.encrypt_secret(&id, &new_secret)?;
            nonce = n;
            cipher = c;
            summary.secret_hint = mask_secret(&new_secret);
        }
        summary.updated_at = Utc::now().to_rfc3339();

        let tags_json = serde_json::to_string(&summary.tags)?;
        let entities_json = serde_json::to_string(&summary.entities)?;
        let linked_json = serde_json::to_string(&summary.linked_ids)?;

        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE credentials SET
                category = ?1, service = ?2, label = ?3, kind = ?4,
                username = ?5, url = ?6, notes = ?7,
                tags_json = ?8, entities_json = ?9, linked_ids_json = ?10,
                secret_nonce = ?11, secret_cipher = ?12, secret_hint = ?13,
                updated_at = ?14
             WHERE id = ?15",
            params![
                summary.category,
                summary.service,
                summary.label,
                summary.kind,
                summary.username,
                summary.url,
                summary.notes,
                tags_json,
                entities_json,
                linked_json,
                nonce,
                cipher,
                summary.secret_hint,
                summary.updated_at,
                id
            ],
        )?;

        Ok(Some(summary))
    }

    fn fetch_one_row(&self, id: &str) -> anyhow::Result<Option<(CredentialSummary, Vec<u8>, Vec<u8>)>> {
        let conn = self.conn.lock().unwrap();
        let row = conn
            .query_row(
                "SELECT id, category, service, label, kind, username, url, notes,
                        tags_json, entities_json, linked_ids_json, secret_hint,
                        created_at, updated_at, last_used_at, secret_nonce, secret_cipher
                 FROM credentials WHERE id = ?1",
                params![id.trim()],
                |r| {
                    let summary = row_to_summary(r)?;
                    let nonce: Vec<u8> = r.get(15)?;
                    let cipher: Vec<u8> = r.get(16)?;
                    Ok((summary, nonce, cipher))
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Precision-ranked metadata search using exact service/tag/entity/token scoring (never decrypts secrets).
    pub fn find(
        &self,
        query: Option<&str>,
        category: Option<&str>,
        service: Option<&str>,
        linked_id: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<CredentialSummary>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, category, service, label, kind, username, url, notes,
                    tags_json, entities_json, linked_ids_json, secret_hint,
                    created_at, updated_at, last_used_at
             FROM credentials
             ORDER BY category ASC, service ASC, label ASC",
        )?;
        let rows = stmt.query_map([], row_to_summary)?;
        let q_lower = query
            .map(|s| fold_lower(s.trim()))
            .filter(|s| !s.is_empty());
        let cat_lower = category
            .map(|s| fold_lower(s.trim()))
            .filter(|s| !s.is_empty());
        let svc_lower = service
            .map(|s| fold_lower(s.trim()))
            .filter(|s| !s.is_empty());
        let link_filter = linked_id.map(str::trim).filter(|s| !s.is_empty());

        let mut scored: Vec<(f32, CredentialSummary)> = Vec::new();
        for row in rows {
            let item = row?;
            if let Some(ref c) = cat_lower
                && fold_lower(&item.category) != *c
            {
                continue;
            }
            if let Some(ref s) = svc_lower
                && !fold_lower(&item.service).contains(s.as_str())
            {
                continue;
            }
            if let Some(lid) = link_filter
                && !item.linked_ids.iter().any(|x| x == lid)
            {
                continue;
            }
            if let Some(ref q) = q_lower {
                let s = score_credential(&item, q);
                if s <= 0.0 {
                    continue;
                }
                scored.push((s, item));
            } else {
                scored.push((1.0, item));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.category.cmp(&b.1.category))
                .then_with(|| a.1.service.cmp(&b.1.service))
        });
        scored.truncate(limit.max(1));
        Ok(scored.into_iter().map(|(_, c)| c).collect())
    }

    /// Return masked credentials associated with any workflow or memory ID in `ids`.
    pub fn find_by_linked_ids(&self, ids: &[String]) -> anyhow::Result<Vec<CredentialSummary>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let target: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let all = self.find(None, None, None, None, 100)?;
        Ok(all
            .into_iter()
            .filter(|c| c.linked_ids.iter().any(|l| target.contains(l.as_str())))
            .collect())
    }

    /// Return masked credentials matching either explicit `linked_ids` OR contextual
    /// service names, categories, and tags mentioned in the matched memory/workflow.
    pub fn find_contextual(
        &self,
        ids: &[String],
        context_blob: &str,
        context_tags: &[String],
        limit: usize,
    ) -> anyhow::Result<Vec<CredentialSummary>> {
        let all = self.find(None, None, None, None, 100)?;
        if all.is_empty() {
            return Ok(Vec::new());
        }
        let id_set: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let ctx_f = fold_lower(context_blob);
        let ctx_tokens: HashSet<String> = ctx_f
            .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
            .filter(|t| t.len() >= 3)
            .map(str::to_string)
            .collect();
        let ctx_tags: HashSet<String> = context_tags
            .iter()
            .map(|t| fold_lower(t))
            .filter(|t| t.len() >= 3)
            .collect();

        let mut scored: Vec<(f32, CredentialSummary)> = Vec::new();
        for c in all {
            let mut s = 0.0f32;
            if c.linked_ids.iter().any(|l| id_set.contains(l.as_str())) {
                s += 5.0;
            }
            let svc = fold_lower(&c.service);
            if svc.len() >= 4 && ctx_f.contains(&svc) {
                s += 3.0;
            }
            let cat = fold_lower(&c.category);
            if cat.len() >= 3
                && cat != "general"
                && cat != "account"
                && (ctx_tags.contains(&cat) || ctx_tokens.contains(&cat))
            {
                s += 2.0;
            }
            for tag in c.tags.iter().chain(c.entities.iter()) {
                let tf = fold_lower(tag);
                if tf.len() >= 3
                    && tf != "credential"
                    && (ctx_tags.contains(&tf) || ctx_tokens.contains(&tf))
                {
                    s += 1.5;
                }
            }
            if s >= 1.5 {
                scored.push((s, c));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.service.cmp(&b.1.service))
        });
        scored.truncate(limit.max(1));
        Ok(scored.into_iter().map(|(_, c)| c).collect())
    }

    /// Return sorted `(category, count)` buckets for lazy Vault Tree discovery.
    pub fn category_counts(&self) -> anyhow::Result<Vec<(String, usize)>> {
        let all = self.find(None, None, None, None, 100)?;
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for item in all {
            *counts.entry(item.category).or_insert(0) += 1;
        }
        Ok(counts.into_iter().collect())
    }

    /// Render the hierarchical category -> service -> account tree (masked, never plaintext secrets).
    pub fn render_tree(&self, category_filter: Option<&str>) -> anyhow::Result<String> {
        let items = self.find(None, category_filter, None, None, 100)?;
        if items.is_empty() {
            return Ok("Credential Vault Tree is empty.".to_string());
        }

        let mut tree: BTreeMap<String, BTreeMap<String, Vec<CredentialSummary>>> = BTreeMap::new();
        let total = items.len();
        for item in items {
            tree.entry(item.category.clone())
                .or_default()
                .entry(item.service.clone())
                .or_default()
                .push(item);
        }

        let mut lines = vec![format!("[Credential Vault Tree] ({total} entries)")];
        for (cat, services) in tree {
            lines.push(format!("├── {cat}/"));
            let svc_count = services.len();
            for (s_idx, (svc, creds)) in services.into_iter().enumerate() {
                let svc_branch = if s_idx + 1 == svc_count { "└──" } else { "├──" };
                let svc_pad = if s_idx + 1 == svc_count { "    " } else { "│   " };
                lines.push(format!("│   {svc_branch} {svc}/"));
                for cred in creds {
                    let user_part = if cred.username.is_empty() {
                        String::new()
                    } else {
                        format!(" | user: {}", cred.username)
                    };
                    let tags_part = if cred.tags.is_empty() {
                        String::new()
                    } else {
                        format!(" | tags: [{}]", cred.tags.join(", "))
                    };
                    let links_part = if cred.linked_ids.is_empty() {
                        String::new()
                    } else {
                        format!(" | links: [{}]", cred.linked_ids.join(", "))
                    };
                    lines.push(format!(
                        "│   {svc_pad}└── {} | {} | {}{} | secret: {}{}{}",
                        cred.id,
                        cred.kind,
                        cred.label,
                        user_part,
                        cred.secret_hint,
                        tags_part,
                        links_part
                    ));
                }
            }
        }
        Ok(lines.join("\n"))
    }

    /// Decrypt and return one credential secret by ID (and bump `last_used_at`).
    pub fn get_secret(&self, id: &str) -> anyhow::Result<Option<CredentialSecret>> {
        let Some((mut summary, nonce, cipher)) = self.fetch_one_row(id)? else {
            return Ok(None);
        };
        let secret = self.decrypt_secret(&summary.id, &nonce, &cipher)?;
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().unwrap();
        let _ = conn.execute(
            "UPDATE credentials SET last_used_at = ?1 WHERE id = ?2",
            params![now, summary.id],
        );
        summary.last_used_at = Some(now);
        Ok(Some(CredentialSecret { summary, secret }))
    }

    /// Associate a memory or workflow ID with a stored credential.
    pub fn link(&self, id: &str, target_id: &str) -> anyhow::Result<bool> {
        let target = target_id.trim();
        if target.is_empty() {
            bail!("target_id cannot be empty");
        }
        let conn = self.conn.lock().unwrap();
        let raw: Option<String> = conn
            .query_row(
                "SELECT linked_ids_json FROM credentials WHERE id = ?1",
                params![id.trim()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(raw_json) = raw else {
            return Ok(false);
        };
        let old: Vec<String> = serde_json::from_str(&raw_json).unwrap_or_default();
        let merged = merge_strings(old, vec![target.to_string()]);
        let updated = serde_json::to_string(&merged)?;
        conn.execute(
            "UPDATE credentials SET linked_ids_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![updated, Utc::now().to_rfc3339(), id.trim()],
        )?;
        Ok(true)
    }

    /// Remove a workflow or memory ID link from a credential.
    pub fn unlink(&self, id: &str, target_id: &str) -> anyhow::Result<bool> {
        let target = target_id.trim();
        let conn = self.conn.lock().unwrap();
        let raw: Option<String> = conn
            .query_row(
                "SELECT linked_ids_json FROM credentials WHERE id = ?1",
                params![id.trim()],
                |r| r.get(0),
            )
            .optional()?;
        let Some(raw_json) = raw else {
            return Ok(false);
        };
        let mut links: Vec<String> = serde_json::from_str(&raw_json).unwrap_or_default();
        links.retain(|x| x != target);
        let updated = serde_json::to_string(&links)?;
        conn.execute(
            "UPDATE credentials SET linked_ids_json = ?1, updated_at = ?2 WHERE id = ?3",
            params![updated, Utc::now().to_rfc3339(), id.trim()],
        )?;
        Ok(true)
    }

    pub fn delete(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute("DELETE FROM credentials WHERE id = ?1", params![id.trim()])?;
        Ok(changed > 0)
    }
}

/// Integrated KaedeMemory <-> CredentialVault bridge.
/// Keeps a non-secret `kind = "credential"` pointer node synced in KaedeMemory so semantic
/// recall, entity slotting, and graph edges find linked accounts without ever storing secrets in vectors.
impl KaedeMemory {
    pub fn vault(&self) -> Option<&Arc<CredentialVault>> {
        self.vault.as_ref()
    }

    async fn remove_credential_pointers(&self, cred_id: &str) {
        let source_tag = format!("vault:{cred_id}");
        let filter = crate::types::BackendFilter {
            kinds: vec!["credential".to_string()],
            ..Default::default()
        };
        let mut offset = None;
        let mut to_delete = Vec::new();
        while let Ok((points, next)) = self
            .backend
            .scroll(&self.cfg.collection, Some(&filter), 256, offset, false)
            .await
        {
            for p in points {
                let src_match = p.payload.get("source").and_then(|v| v.as_str())
                    == Some(source_tag.as_str());
                let text_match = p
                    .payload
                    .get("text")
                    .and_then(|v| v.as_str())
                    .is_some_and(|t| t.contains(&format!("Vault ID: {cred_id}")));
                if src_match || text_match {
                    to_delete.push(p.id);
                }
            }
            if next.is_none() {
                break;
            }
            offset = next;
        }
        if !to_delete.is_empty() {
            let _ = self
                .backend
                .delete_points(&self.cfg.collection, &to_delete)
                .await;
            self.invalidate_caches().await;
        }
    }

    async fn sync_credential_pointer(&self, cred: &CredentialSummary) {
        self.remove_credential_pointers(&cred.id).await;

        let summary = format!(
            "Credential ref [{}]: {} / {} (id={})",
            cred.category, cred.service, cred.label, cred.id
        );
        let mut lines = vec![
            format!("Vault ID: {}", cred.id),
            format!("Tree Path: {}/{}", cred.category, cred.service),
            format!("Kind: {} | Label: {}", cred.kind, cred.label),
        ];
        if !cred.username.is_empty() {
            lines.push(format!("Username: {}", cred.username));
        }
        if !cred.url.is_empty() {
            lines.push(format!("URL: {}", cred.url));
        }
        if !cred.notes.is_empty() {
            lines.push(format!("Notes: {}", cred.notes));
        }
        lines.push(format!("Masked Secret: {}", cred.secret_hint));
        if !cred.linked_ids.is_empty() {
            lines.push(format!("Linked IDs: {}", cred.linked_ids.join(", ")));
        }
        lines.push("Secret is encrypted in Vault; call `credential(action=\"get\", id=...)` only when authenticating.".to_string());

        let mut tags = cred.tags.clone();
        if !tags.iter().any(|t| t == "credential") {
            tags.push("credential".to_string());
        }
        let mut entities = cred.entities.clone();
        entities.push(cred.service.clone());
        entities.push(cred.category.clone());

        let links: Vec<String> = cred
            .linked_ids
            .iter()
            .map(|lid| format!("authenticates:{lid}"))
            .collect();

        let _ = self
            .write_node(WriteRequest {
                kind: "credential".to_string(),
                text: lines.join("\n"),
                summary: Some(summary),
                scope: "global".to_string(),
                project: None,
                tags,
                entities,
                links,
                supersedes_id: None,
                source: Some(format!("vault:{}", cred.id)),
            })
            .await;
    }

    pub async fn save_credential(
        &self,
        req: CredentialSaveRequest,
    ) -> anyhow::Result<CredentialSummary> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        let saved = vault.save(req)?;
        self.sync_credential_pointer(&saved).await;
        self.invalidate_caches().await;
        Ok(saved)
    }

    pub async fn update_credential(
        &self,
        req: CredentialUpdateRequest,
    ) -> anyhow::Result<Option<CredentialSummary>> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        let updated = vault.update(req)?;
        if let Some(ref cred) = updated {
            self.sync_credential_pointer(cred).await;
            self.invalidate_caches().await;
        }
        Ok(updated)
    }

    pub async fn delete_credential(&self, id: &str) -> anyhow::Result<bool> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        let removed = vault.delete(id)?;
        if removed {
            self.remove_credential_pointers(id).await;
            self.invalidate_caches().await;
        }
        Ok(removed)
    }

    pub async fn link_credential(&self, id: &str, target_id: &str) -> anyhow::Result<bool> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        if !vault.link(id, target_id)? {
            return Ok(false);
        }
        if let Some(cred) = vault.find(Some(id), None, None, None, 1)?.into_iter().next() {
            self.sync_credential_pointer(&cred).await;
        }
        self.invalidate_caches().await;
        Ok(true)
    }

    pub async fn unlink_credential(&self, id: &str, target_id: &str) -> anyhow::Result<bool> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        if !vault.unlink(id, target_id)? {
            return Ok(false);
        }
        if let Some(cred) = vault.find(Some(id), None, None, None, 1)?.into_iter().next() {
            self.sync_credential_pointer(&cred).await;
        }
        self.invalidate_caches().await;
        Ok(true)
    }

    pub fn find_credentials(
        &self,
        query: Option<&str>,
        category: Option<&str>,
        service: Option<&str>,
        linked_id: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<Vec<CredentialSummary>> {
        let Some(ref vault) = self.vault else {
            return Ok(Vec::new());
        };
        vault.find(query, category, service, linked_id, limit)
    }

    pub fn get_credential_secret(&self, id: &str) -> anyhow::Result<Option<CredentialSecret>> {
        let Some(ref vault) = self.vault else {
            bail!("Credential vault is not attached");
        };
        vault.get_secret(id)
    }

    pub fn credential_tree(&self, category: Option<&str>) -> anyhow::Result<String> {
        let Some(ref vault) = self.vault else {
            return Ok("Credential Vault is not initialized.".to_string());
        };
        vault.render_tree(category)
    }

    pub fn linked_credentials_for_ids(&self, ids: &[String]) -> Vec<CredentialSummary> {
        self.vault
            .as_ref()
            .and_then(|v| v.find_by_linked_ids(ids).ok())
            .unwrap_or_default()
    }

    pub fn contextual_credentials_for_hits(
        &self,
        ids: &[String],
        context_blob: &str,
        context_tags: &[String],
        limit: usize,
    ) -> Vec<CredentialSummary> {
        self.vault
            .as_ref()
            .and_then(|v| v.find_contextual(ids, context_blob, context_tags, limit).ok())
            .unwrap_or_default()
    }

    pub fn vault_category_summary(&self) -> Option<String> {
        let vault = self.vault.as_ref()?;
        let cats = vault.category_counts().ok()?;
        if cats.is_empty() {
            return None;
        }
        let shown: Vec<String> = cats
            .iter()
            .take(6)
            .map(|(cat, cnt)| format!("{cat} ({cnt})"))
            .collect();
        let mut s = shown.join(", ");
        if cats.len() > 6 {
            s.push_str(&format!(", +{} more", cats.len() - 6));
        }
        Some(s)
    }
}

/// Detect accidental plaintext API keys, private keys, or passwords in plain memory text.
pub fn contains_possible_secret(text: &str) -> Option<&'static str> {
    static PRIV_KEY_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----").unwrap());
    static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(?:sk-[A-Za-z0-9_-]{18,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})\b").unwrap()
    });
    static PASS_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:password|passwd|contrase[nñ]a|api_key|secret_key)\s*[:=]\s*[^\s]{6,}").unwrap()
    });

    if PRIV_KEY_RE.is_match(text) {
        return Some("private key block");
    }
    if TOKEN_RE.is_match(text) {
        return Some("API token prefix");
    }
    if PASS_ASSIGN_RE.is_match(text) {
        return Some("explicit password/secret assignment");
    }
    None
}

fn row_to_summary(r: &rusqlite::Row<'_>) -> rusqlite::Result<CredentialSummary> {
    let tags_raw: String = r.get(8)?;
    let ents_raw: String = r.get(9)?;
    let links_raw: String = r.get(10)?;
    Ok(CredentialSummary {
        id: r.get(0)?,
        category: r.get(1)?,
        service: r.get(2)?,
        label: r.get(3)?,
        kind: r.get(4)?,
        username: r.get(5)?,
        url: r.get(6)?,
        notes: r.get(7)?,
        tags: serde_json::from_str(&tags_raw).unwrap_or_default(),
        entities: serde_json::from_str(&ents_raw).unwrap_or_default(),
        linked_ids: serde_json::from_str(&links_raw).unwrap_or_default(),
        secret_hint: r.get(11)?,
        created_at: r.get(12)?,
        updated_at: r.get(13)?,
        last_used_at: r.get(14)?,
    })
}

fn extract_credential_entities(
    category: &str,
    service: &str,
    label: &str,
    username: &str,
    url: &str,
    notes: &str,
) -> Vec<String> {
    let combined = format!("{category} {service} {label} {username} {url} {notes}");
    let mut base = extract_identifiers(&combined);
    base.push(service.to_lowercase());
    base.push(category.to_lowercase());
    if let Some(domain) = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split('/')
        .next()
        .map(str::trim)
        .filter(|d| !d.is_empty())
    {
        base.push(domain.to_lowercase());
    }
    if let Some((_, email_domain)) = username.split_once('@')
        && !email_domain.trim().is_empty()
    {
        base.push(email_domain.trim().to_lowercase());
    }
    merge_entities(&[], &base)
}

fn fold_lower(text: &str) -> String {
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

fn score_credential(item: &CredentialSummary, q_folded: &str) -> f32 {
    if fold_lower(&item.id) == q_folded {
        return 10.0;
    }
    let svc = fold_lower(&item.service);
    let usr = fold_lower(&item.username);
    let lbl = fold_lower(&item.label);
    let cat = fold_lower(&item.category);
    let url = fold_lower(&item.url);
    let notes = fold_lower(&item.notes);
    let tags: Vec<String> = item.tags.iter().map(|t| fold_lower(t)).collect();
    let ents: Vec<String> = item.entities.iter().map(|e| fold_lower(e)).collect();

    let mut score = 0.0f32;
    if svc == q_folded || usr == q_folded {
        score += 3.0;
    }
    let tokens: Vec<&str> = q_folded
        .split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_')
        .filter(|t| t.len() >= 2)
        .collect();
    if tokens.is_empty() {
        return 0.0;
    }
    let mut matched = 0usize;
    for tok in &tokens {
        let mut tok_hit = false;
        if svc.contains(tok) {
            score += if svc == *tok { 2.0 } else { 1.2 };
            tok_hit = true;
        }
        if tags.iter().any(|t| t == tok) || ents.iter().any(|e| e == tok) {
            score += 1.4;
            tok_hit = true;
        } else if tags.iter().any(|t| t.contains(tok)) || ents.iter().any(|e| e.contains(tok)) {
            score += 0.8;
            tok_hit = true;
        }
        if usr.contains(tok) {
            score += 1.1;
            tok_hit = true;
        }
        if lbl.contains(tok) || cat == *tok || url.contains(tok) {
            score += 0.7;
            tok_hit = true;
        }
        if notes.contains(tok) {
            score += 0.4;
            tok_hit = true;
        }
        if tok_hit {
            matched += 1;
        }
    }
    if matched == 0 {
        return 0.0;
    }
    // Require majority of multi-word query tokens to match, or exact entity/service hit.
    let coverage = matched as f32 / tokens.len() as f32;
    if tokens.len() >= 2 && coverage < 0.5 && score < 1.5 {
        return 0.0;
    }
    score + coverage * 0.5
}

fn load_or_create_key(key_path: &Path, rng: &SystemRandom) -> anyhow::Result<[u8; 32]> {
    if let Ok(env_secret) = std::env::var("KAEDE_VAULT_KEY")
        && !env_secret.trim().is_empty()
    {
        let mut hasher = Sha256::new();
        hasher.update(env_secret.trim().as_bytes());
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        return Ok(out);
    }

    if key_path.exists() {
        let raw = fs::read_to_string(key_path)
            .with_context(|| format!("failed to read vault key {}", key_path.display()))?;
        let trimmed = raw.trim();
        if let Ok(bytes) = B64.decode(trimmed)
            && bytes.len() == 32
        {
            let mut out = [0u8; 32];
            out.copy_from_slice(&bytes);
            return Ok(out);
        }
        if let Ok(bytes) = hex::decode(trimmed)
            && bytes.len() == 32
        {
            let mut out = [0u8; 32];
            out.copy_from_slice(&bytes);
            return Ok(out);
        }
        bail!(
            "vault key at {} is corrupted (expected 32 bytes base64/hex)",
            key_path.display()
        );
    }

    if let Some(parent) = key_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut key = [0u8; 32];
    rng.fill(&mut key)
        .map_err(|_| anyhow::anyhow!("CSPRNG failed generating vault key"))?;
    let encoded = B64.encode(key);
    fs::write(key_path, format!("{encoded}\n"))
        .with_context(|| format!("failed to write vault key {}", key_path.display()))?;
    restrict_file_perms(key_path);
    Ok(key)
}

fn restrict_file_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
}

fn normalize_kind(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "api_key" | "apikey" => "api_key",
        "token" | "pat" => "token",
        "password" | "pass" => "password",
        "ssh" | "ssh_key" => "ssh_key",
        "account" | "login" => "account",
        _ => "other",
    }
    .to_string()
}

fn infer_category(service: &str, kind: &str) -> String {
    if kind == "api_key" {
        return "api".to_string();
    }
    if service.contains("mail")
        || service.contains("proton")
        || service.contains("gmail")
        || service.contains("outlook")
    {
        return "email".to_string();
    }
    if service.contains("github")
        || service.contains("gitlab")
        || service.contains("npm")
        || service.contains("crates")
    {
        return "dev".to_string();
    }
    if service.contains("trabajo")
        || service.contains("empleo")
        || service.contains("linkedin")
        || service.contains("computrabajo")
    {
        return "work".to_string();
    }
    if service.contains("ssh")
        || service.contains("postgres")
        || service.contains("aws")
        || service.contains("docker")
        || service.contains("qdrant")
    {
        return "infra".to_string();
    }
    "other".to_string()
}

fn make_cred_id(category: &str, service: &str, label: &str, username: &str) -> String {
    let slug: String = service
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .chars()
        .take(20)
        .collect();
    let uid = point_id_for(&["cred", category, service, label, username]);
    let short_hex: String = uid.chars().filter(|c| *c != '-').take(8).collect();
    format!(
        "cred-{}-{short_hex}",
        if slug.is_empty() { "item" } else { &slug }
    )
}

fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 4 {
        "••••".to_string()
    } else if chars.len() <= 8 {
        let tail: String = chars[chars.len() - 2..].iter().collect();
        format!("••••{tail}")
    } else {
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("••••{tail}")
    }
}

fn merge_strings(existing: Vec<String>, additions: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in existing.into_iter().chain(additions) {
        let t = item.trim().to_string();
        if !t.is_empty() && seen.insert(t.clone()) {
            out.push(t);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::test_helpers::MockVectorBackend;
    use crate::embeddings::test_helpers::TestHashEmbedder;
    use kaede_core::config::MemoryConfig;
    use uuid::Uuid;

    #[test]
    fn vault_encrypts_edits_ranks_tags_and_reveals_on_get() {
        let root = std::env::temp_dir().join(format!("kaede-vault-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let db = root.join("vault.db");
        let key = root.join("vault.key");

        let vault = CredentialVault::open(&db, &key).unwrap();
        let saved = vault
            .save(CredentialSaveRequest {
                id: None,
                category: Some("email".into()),
                service: "protonmail".into(),
                label: Some("Main Proton".into()),
                kind: Some("account".into()),
                username: Some("alice@proton.me".into()),
                secret: "SuperSecretPass#2026".into(),
                url: Some("https://mail.proton.me".into()),
                notes: Some("2FA recovery in safe".into()),
                tags: vec!["personal".into(), "empleo".into()],
                entities: vec!["proton".into()],
                linked_ids: vec!["wf-job-search".into()],
            })
            .unwrap();

        assert!(saved.id.starts_with("cred-protonmail-"));
        assert_eq!(saved.secret_hint, "••••2026");

        // Ranked search by tag finds the right account accurately.
        let by_tag = vault.find(Some("empleo proton"), None, None, None, 5).unwrap();
        assert_eq!(by_tag.len(), 1);
        assert_eq!(by_tag[0].id, saved.id);

        // Tree and find never leak the raw secret.
        let tree = vault.render_tree(None).unwrap();
        assert!(tree.contains("email/"), "{tree}");
        assert!(tree.contains("protonmail/"), "{tree}");
        assert!(tree.contains("wf-job-search"), "{tree}");
        assert!(!tree.contains("SuperSecretPass#2026"), "{tree}");

        // Edit metadata + rotate secret freely via update.
        let updated = vault
            .update(CredentialUpdateRequest {
                id: saved.id.clone(),
                category: None,
                service: None,
                label: Some("Main Proton Work".into()),
                kind: None,
                username: None,
                secret: Some("RotatedPass#9999".into()),
                url: None,
                notes: Some("Updated recovery code".into()),
                tags: Some(vec!["trabajo".into(), "correo".into()]),
                entities: None,
                linked_ids: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(updated.label, "Main Proton Work");
        assert_eq!(updated.secret_hint, "••••9999");

        // Explicit get_secret decrypts and returns rotated secret.
        let revealed = vault.get_secret(&saved.id).unwrap().unwrap();
        assert_eq!(revealed.secret, "RotatedPass#9999");
        assert!(revealed.summary.last_used_at.is_some());

        // Raw SQLite file does not contain plaintext secret.
        let raw_db = fs::read(&db).unwrap();
        assert!(!String::from_utf8_lossy(&raw_db).contains("RotatedPass#9999"));
        assert!(!String::from_utf8_lossy(&raw_db).contains("SuperSecretPass#2026"));

        assert!(vault.delete(&saved.id).unwrap());
        assert!(vault.get_secret(&saved.id).unwrap().is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn kaede_memory_integrates_vault_pointer_without_leaking_secret() {
        let root = std::env::temp_dir().join(format!("kaede-mem-vault-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let cfg = MemoryConfig {
            embed_dim: 256,
            ..Default::default()
        };
        let backend = Arc::new(MockVectorBackend::new());
        let embedder = Arc::new(TestHashEmbedder::new(256));
        let vault = Arc::new(
            CredentialVault::open(&root.join("vault.db"), &root.join("vault.key")).unwrap(),
        );
        let mem = KaedeMemory::with_components(cfg, backend, embedder).with_vault(vault);

        let saved = mem
            .save_credential(CredentialSaveRequest {
                id: None,
                category: Some("work".into()),
                service: "multitrabajos".into(),
                label: Some("Portal empleo Ecuador".into()),
                kind: Some("account".into()),
                username: Some("jobseeker@example.com".into()),
                secret: "SecretPortalPwd!77".into(),
                url: Some("https://www.multitrabajos.com".into()),
                notes: None,
                tags: vec!["empleo".into(), "postulacion".into()],
                entities: vec![],
                linked_ids: vec![],
            })
            .await
            .unwrap();

        // Memory recall finds the non-secret pointer node by tag/entity, never leaking plaintext password.
        let recalled = mem
            .recall(&crate::types::RecallRequest {
                query: Some("cuenta multitrabajos empleo".into()),
                limit: 3,
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(recalled.contains(&saved.id), "{recalled}");
        assert!(!recalled.contains("SecretPortalPwd!77"), "{recalled}");

        // Delete removes both vault secret and memory pointer node.
        assert!(mem.delete_credential(&saved.id).await.unwrap());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn secret_guard_flags_tokens_and_assignments() {
        assert!(contains_possible_secret("OpenAI key sk-1234567890abcdefghijklmnop").is_some());
        assert!(contains_possible_secret("password: mysecretvalue123").is_some());
        assert!(contains_possible_secret("Use credential cred-proton-12ab for login").is_none());
    }
}
