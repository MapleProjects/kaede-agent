use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

pub const BONUS_FIRST: f32 = 0.04;
pub const BONUS_SECOND: f32 = 0.02;
pub const BONUS_CAP: f32 = 0.06;
pub const BONUS_FLOOR: f32 = 0.30;
pub const DEFAULT_MAX_ENTITY_SHARE: f32 = 0.12;

static IDENT_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"[/\\][\w./\\-]{2,}").unwrap(),                   // paths
        Regex::new(r"\b[\w.-]+/[\w.-]+\b").unwrap(),                  // owner/repo
        Regex::new(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b").unwrap(),    // kebab-case
        Regex::new(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b").unwrap(),    // snake_case
        Regex::new(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b").unwrap(),// CamelCase
        Regex::new(r"\b[a-zA-Z]+\d+[a-zA-Z0-9]*\b").unwrap(),         // esp32, v3, h264
        Regex::new(r"\b[A-Z]{2,}\b").unwrap(),                        // acronyms
    ]
});

static EDGE_TRIM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^[\s.,;:!?()\[\]{}'"`]+|[\s.,;:!?()\[\]{}'"`]+$"#).unwrap()
});
static WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static NUMERIC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d+(?:[.,]\d+)*$").unwrap());
static HEX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:0x)?[0-9a-f]{7,}$").unwrap());
static UNIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\d+(?:[.,]\d+)?\s*(?:ms|us|ns|s|sec|secs|min|mins|h|hr|hrs|kb|mb|gb|tb|kib|mib|gib|tib|b|bit|bits|px|fps|hz|khz|mhz|ghz|w|kw|v|mv|a|ma|mah|wh|kwh|mm|cm|km|kg|mg|ml|l|mbps|gbps|kbps|rpm|dpi|ppi|%|ºc|°c|c|f)$",
    )
    .unwrap()
});

pub fn normalize_entity(value: &str) -> String {
    let trimmed = value.trim().to_lowercase();
    let collapsed = WS_RE.replace_all(&trimmed, " ");
    EDGE_TRIM.replace_all(&collapsed, "").to_string()
}

pub fn is_noise(token: &str) -> bool {
    if token.chars().count() < 2 {
        return true;
    }
    if token.chars().all(|c| c.is_ascii_digit()) || NUMERIC_RE.is_match(token) {
        return true;
    }
    if HEX_RE.is_match(token) {
        return true;
    }
    if UNIT_RE.is_match(token) {
        return true;
    }
    false
}

/// Extract structural technical identifiers from arbitrary text with zero hardcoded vocabularies.
pub fn extract_identifiers(text: &str) -> Vec<String> {
    let mut found: Vec<(usize, String)> = Vec::new();
    for pat in IDENT_PATTERNS.iter() {
        for m in pat.find_iter(text) {
            let token = normalize_entity(m.as_str());
            if is_noise(&token) {
                continue;
            }
            if m.start() > 0 {
                let prev = text[..m.start()].chars().next_back().unwrap_or('\0');
                if prev.is_ascii_digit() || prev == '.' || prev == ',' {
                    continue;
                }
            }
            found.push((m.start(), token));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())));

    let mut out = Vec::new();
    for (_, tok) in found {
        if !out.contains(&tok) {
            out.push(tok);
            if out.len() == 20 {
                break;
            }
        }
    }
    out
}

pub fn merge_entities(declared: &[String], extracted: &[String]) -> Vec<String> {
    let mut merged = Vec::new();
    for raw in declared.iter().chain(extracted.iter()) {
        let token = normalize_entity(raw);
        if !token.is_empty() && !is_noise(&token) && !merged.contains(&token) {
            merged.push(token);
        }
    }
    merged
}

pub fn entity_bonus(query_entities: &[String], hit_entities: &[String]) -> f32 {
    if query_entities.is_empty() || hit_entities.is_empty() {
        return 0.0;
    }
    let qset: HashSet<&str> = query_entities.iter().map(String::as_str).collect();
    let hset: HashSet<&str> = hit_entities.iter().map(String::as_str).collect();
    let hits = qset.intersection(&hset).count();
    match hits {
        0 => 0.0,
        1 => BONUS_FIRST,
        _ => (BONUS_FIRST + BONUS_SECOND).min(BONUS_CAP),
    }
}

/// Dynamic entity alias registry populated from backend facet values and updated live on write.
#[derive(Debug, Default)]
pub struct EntityRegistry {
    known: HashSet<String>,
    compiled: Option<Regex>,
}

impl EntityRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.known.len()
    }

    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub fn clear(&mut self) {
        self.known.clear();
        self.compiled = None;
    }

    pub fn add(&mut self, values: &[String]) -> usize {
        let mut added = 0;
        for raw in values {
            let token = normalize_entity(raw);
            if token.chars().count() < 2 || is_noise(&token) {
                continue;
            }
            if self.known.insert(token) {
                added += 1;
            }
        }
        if added > 0 {
            self.compiled = None;
        }
        added
    }

    fn ensure_compiled(&mut self) {
        if self.compiled.is_some() || self.known.is_empty() {
            return;
        }
        let mut terms: Vec<&str> = self.known.iter().map(String::as_str).collect();
        terms.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let joined = terms
            .into_iter()
            .map(regex::escape)
            .collect::<Vec<_>>()
            .join("|");
        if let Ok(re) = Regex::new(&format!(r"(?i)(?:^|[^\w])({})(?:$|[^\w])", joined)) {
            self.compiled = Some(re);
        }
    }

    /// Match known collection entities inside a user query without mutating non-alphanumeric boundaries.
    pub fn match_query(&mut self, query: &str) -> Vec<String> {
        if query.trim().is_empty() || self.known.is_empty() {
            return Vec::new();
        }
        self.ensure_compiled();
        let Some(ref re) = self.compiled else {
            return Vec::new();
        };
        let mut found = Vec::new();
        // Scan iteratively advancing past the matched group so overlapping boundary chars match cleanly.
        let mut offset = 0;
        while offset < query.len() {
            let Some(caps) = re.captures(&query[offset..]) else {
                break;
            };
            let Some(inner) = caps.get(1) else {
                break;
            };
            let token = normalize_entity(inner.as_str());
            if !token.is_empty() && !found.contains(&token) {
                found.push(token);
            }
            offset += inner.end();
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_structural_identifiers_and_drops_noise() {
        let ids = extract_identifiers(
            "Check /etc/systemd/system/foo.service with MapleAgent and esp32-s3 at 100ms 32GB deadbeef12",
        );
        assert!(ids.contains(&"/etc/systemd/system/foo.service".to_string()));
        assert!(ids.contains(&"mapleagent".to_string()));
        assert!(ids.contains(&"esp32-s3".to_string()));
        assert!(!ids.iter().any(|t| t == "100ms" || t == "32gb" || t == "deadbeef12"));
    }

    #[test]
    fn entity_registry_matches_longest_and_multiple_entities() {
        let mut reg = EntityRegistry::new();
        reg.add(&[
            "rpi".into(),
            "raspberry-pi".into(),
            "kaede-agent".into(),
        ]);
        let matched = reg.match_query("Why did rpi and kaede-agent fail?");
        assert_eq!(matched, vec!["rpi".to_string(), "kaede-agent".to_string()]);
    }
}
