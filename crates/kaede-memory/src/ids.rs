use sha2::{Digest, Sha256};
use std::sync::LazyLock;
use uuid::Uuid;

static POINT_NAMESPACE: LazyLock<Uuid> =
    LazyLock::new(|| Uuid::new_v5(&Uuid::NAMESPACE_URL, b"kaede-recall-mcp/point"));

/// Deterministic uuid5 (canonical dashed string) derived from identity parts.
pub fn point_id_for(parts: &[&str]) -> String {
    let payload = parts.join("\x00");
    Uuid::new_v5(&POINT_NAMESPACE, payload.as_bytes()).to_string()
}

/// Normalize text by trimming, lowercasing, and collapsing runs of whitespace.
pub fn normalize_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Content hash (`sha256(kind + "\0" + normalized_text)`) used for dedupe and deterministic IDs.
pub fn content_hash(kind: &str, text: &str) -> String {
    let norm = normalize_text(text);
    let mut hasher = Sha256::new();
    hasher.update(kind.as_bytes());
    hasher.update(b"\x00");
    hasher.update(norm.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_deterministic_and_dashed() {
        let digest = content_hash("fact", "  Hello   World ");
        assert_eq!(digest, content_hash("fact", "hello world"));
        let id1 = point_id_for(&["memory", "fact", &digest, "global", ""]);
        let id2 = point_id_for(&["memory", "fact", &digest, "global", ""]);
        assert_eq!(id1, id2);
        assert_eq!(id1.len(), 36);
        assert_eq!(id1.chars().filter(|c| *c == '-').count(), 4);
    }
}
