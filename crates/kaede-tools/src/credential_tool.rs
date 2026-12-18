//! Native `credential` tool backed by `KaedeMemory`'s encrypted `CredentialVault`.
//!
//! Lets the agent freely create, search (via tags/entities/tree), read/decrypt,
//! edit/rotate, link to workflows/memories, and delete credentials while keeping
//! secrets encrypted at rest and out of vector embeddings.

use crate::registry::ToolOutput;
use anyhow::{Context, bail};
use kaede_memory::{CredentialSaveRequest, CredentialSummary, CredentialUpdateRequest, KaedeMemory};
use serde_json::{Value, json};

pub fn tool_definition() -> (&'static str, &'static str, Value) {
    (
        "credential",
        "Manage encrypted accounts, passwords, API keys, and tokens in Kaede's Credential Vault Tree (integrated with Kaede Memory). \
         Supports tree view, ranked search by tags/entities/service, creating (`save`), reading/decrypting (`get`), \
         editing/rotating (`update`), linking to workflows/memories (`link`/`unlink`), and deleting (`delete`).",
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["tree", "find", "save", "get", "update", "link", "unlink", "delete"],
                    "description": "Operation to perform."
                },
                "id": { "type": "string", "description": "Credential ID (e.g. 'cred-protonmail-...'). Required for update/link/unlink/delete, optional for get if query/service matches uniquely." },
                "query": { "type": "string", "description": "Search query matching service, label, username, tags, or entities." },
                "category": { "type": "string", "description": "Tree branch (e.g. email, work, dev, api, infra, finance, personal, other)." },
                "service": { "type": "string", "description": "Service or platform name (e.g. protonmail, github, multitrabajos, openai)." },
                "label": { "type": "string", "description": "Human-friendly label." },
                "kind": { "type": "string", "enum": ["account", "api_key", "token", "password", "ssh_key", "other"] },
                "username": { "type": "string", "description": "Account username or email." },
                "secret": { "type": "string", "description": "Password, API key, token, or secret value (encrypted at rest)." },
                "url": { "type": "string", "description": "Login or API base URL." },
                "notes": { "type": "string", "description": "Non-secret usage notes (2FA hint, workspace, org)." },
                "tags": { "type": "string", "description": "Comma-separated tags (or JSON array) for precise recall." },
                "entities": { "type": "string", "description": "Comma-separated aliases/entities (or JSON array)." },
                "linked_ids": { "type": "string", "description": "Comma-separated workflow or memory IDs (or JSON array) linked to this credential." },
                "target_id": { "type": "string", "description": "Workflow or memory ID for link/unlink." },
                "linked_id": { "type": "string", "description": "Filter find by linked workflow/memory ID." },
                "limit": { "type": "integer", "description": "Max items for find." }
            },
            "required": ["action"]
        }),
    )
}

fn str_opt(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(|v| v.as_str()).map(str::to_string)
}

fn csv_or_array(args: &Value, key: &str) -> Option<Vec<String>> {
    match args.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => Some(
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect(),
        ),
        Some(Value::String(s)) => Some(
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect(),
        ),
        Some(_) => None,
    }
}

fn format_summary(c: &CredentialSummary) -> String {
    let mut parts = vec![format!(
        "- id={} [{}/{}] {} ({}) | secret={}",
        c.id, c.category, c.service, c.label, c.kind, c.secret_hint
    )];
    if !c.username.is_empty() {
        parts.push(format!("  user: {}", c.username));
    }
    if !c.url.is_empty() {
        parts.push(format!("  url: {}", c.url));
    }
    if !c.tags.is_empty() {
        parts.push(format!("  tags: {}", c.tags.join(", ")));
    }
    if !c.linked_ids.is_empty() {
        parts.push(format!("  linked_ids: {}", c.linked_ids.join(", ")));
    }
    if !c.notes.is_empty() {
        parts.push(format!("  notes: {}", c.notes));
    }
    parts.join("\n")
}

pub async fn call(memory: &KaedeMemory, args: &Value) -> anyhow::Result<ToolOutput> {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .context("credential requires 'action'")?
        .trim();

    match action {
        "tree" => {
            let cat = str_opt(args, "category");
            Ok(ToolOutput::ok(memory.credential_tree(cat.as_deref())?))
        }
        "find" => {
            let query = str_opt(args, "query");
            let cat = str_opt(args, "category");
            let svc = str_opt(args, "service");
            let linked = str_opt(args, "linked_id");
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            let hits = memory.find_credentials(
                query.as_deref(),
                cat.as_deref(),
                svc.as_deref(),
                linked.as_deref(),
                limit,
            )?;
            if hits.is_empty() {
                return Ok(ToolOutput::ok("No matching credentials found in vault.".to_string()));
            }
            let mut lines = vec![format!("Found {} credential(s) (secrets masked):", hits.len())];
            for c in &hits {
                lines.push(format_summary(c));
            }
            Ok(ToolOutput::ok(lines.join("\n")))
        }
        "save" => {
            let service = str_opt(args, "service")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .context("credential action='save' requires 'service'")?;
            let secret = str_opt(args, "secret")
                .filter(|s| !s.is_empty())
                .context("credential action='save' requires 'secret'")?;
            let saved = memory
                .save_credential(CredentialSaveRequest {
                    id: str_opt(args, "id"),
                    category: str_opt(args, "category"),
                    service,
                    label: str_opt(args, "label"),
                    kind: str_opt(args, "kind"),
                    username: str_opt(args, "username"),
                    secret,
                    url: str_opt(args, "url"),
                    notes: str_opt(args, "notes"),
                    tags: csv_or_array(args, "tags").unwrap_or_default(),
                    entities: csv_or_array(args, "entities").unwrap_or_default(),
                    linked_ids: csv_or_array(args, "linked_ids").unwrap_or_default(),
                })
                .await?;
            Ok(ToolOutput::ok(format!(
                "Saved encrypted credential:\n{}",
                format_summary(&saved)
            )))
        }
        "get" => {
            let explicit_id = str_opt(args, "id").filter(|s| !s.trim().is_empty());
            let target_id = if let Some(id) = explicit_id {
                id
            } else {
                let query = str_opt(args, "query");
                let svc = str_opt(args, "service");
                let cat = str_opt(args, "category");
                let hits = memory.find_credentials(
                    query.as_deref(),
                    cat.as_deref(),
                    svc.as_deref(),
                    None,
                    5,
                )?;
                if hits.is_empty() {
                    return Ok(ToolOutput::ok("No matching credential found in vault.".to_string()));
                }
                if hits.len() > 1 {
                    let mut lines = vec![
                        "Multiple credentials matched; specify exact `id` to decrypt:".to_string(),
                    ];
                    for c in &hits {
                        lines.push(format_summary(c));
                    }
                    return Ok(ToolOutput::ok(lines.join("\n")));
                }
                hits[0].id.clone()
            };

            match memory.get_credential_secret(&target_id)? {
                Some(sec) => {
                    let mut out = format!(
                        "Decrypted credential id={} [{}/{}] {}\nkind: {}\nsecret: {}",
                        sec.summary.id,
                        sec.summary.category,
                        sec.summary.service,
                        sec.summary.label,
                        sec.summary.kind,
                        sec.secret
                    );
                    if !sec.summary.username.is_empty() {
                        out.push_str(&format!("\nusername: {}", sec.summary.username));
                    }
                    if !sec.summary.url.is_empty() {
                        out.push_str(&format!("\nurl: {}", sec.summary.url));
                    }
                    if !sec.summary.notes.is_empty() {
                        out.push_str(&format!("\nnotes: {}", sec.summary.notes));
                    }
                    Ok(ToolOutput::ok(out))
                }
                None => Ok(ToolOutput::ok(format!("No credential found with id '{target_id}'."))),
            }
        }
        "update" => {
            let id = str_opt(args, "id")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .context("credential action='update' requires 'id'")?;
            let updated = memory
                .update_credential(CredentialUpdateRequest {
                    id: id.clone(),
                    category: str_opt(args, "category"),
                    service: str_opt(args, "service"),
                    label: str_opt(args, "label"),
                    kind: str_opt(args, "kind"),
                    username: str_opt(args, "username"),
                    secret: str_opt(args, "secret"),
                    url: str_opt(args, "url"),
                    notes: str_opt(args, "notes"),
                    tags: csv_or_array(args, "tags"),
                    entities: csv_or_array(args, "entities"),
                    linked_ids: csv_or_array(args, "linked_ids"),
                })
                .await?;
            match updated {
                Some(c) => Ok(ToolOutput::ok(format!(
                    "Updated credential:\n{}",
                    format_summary(&c)
                ))),
                None => Ok(ToolOutput::ok(format!("No credential found with id '{id}'."))),
            }
        }
        "link" => {
            let id = str_opt(args, "id")
                .filter(|s| !s.trim().is_empty())
                .context("credential action='link' requires 'id'")?;
            let target = str_opt(args, "target_id")
                .filter(|s| !s.trim().is_empty())
                .context("credential action='link' requires 'target_id'")?;
            if memory.link_credential(&id, &target).await? {
                Ok(ToolOutput::ok(format!("Linked credential {id} -> {target}")))
            } else {
                Ok(ToolOutput::ok(format!("No credential found with id '{id}'.")))
            }
        }
        "unlink" => {
            let id = str_opt(args, "id")
                .filter(|s| !s.trim().is_empty())
                .context("credential action='unlink' requires 'id'")?;
            let target = str_opt(args, "target_id")
                .filter(|s| !s.trim().is_empty())
                .context("credential action='unlink' requires 'target_id'")?;
            if memory.unlink_credential(&id, &target).await? {
                Ok(ToolOutput::ok(format!("Unlinked credential {id} from {target}")))
            } else {
                Ok(ToolOutput::ok(format!("No credential found with id '{id}'.")))
            }
        }
        "delete" => {
            let id = str_opt(args, "id")
                .filter(|s| !s.trim().is_empty())
                .context("credential action='delete' requires 'id'")?;
            if memory.delete_credential(&id).await? {
                Ok(ToolOutput::ok(format!("Deleted credential {id} from vault and memory index.")))
            } else {
                Ok(ToolOutput::ok(format!("No credential found with id '{id}'.")))
            }
        }
        other => bail!("unknown credential action '{other}'"),
    }
}
