//! Dynamic detection and normalization of per-model reasoning effort levels.
//!
//! OpenAI-compatible gateways (including CheaperInference) report whether a
//! model supports reasoning and which request field it accepts (`reasoning` vs
//! `reasoning_effort`), but usually omit the exact enum of accepted effort
//! strings. This module inspects `/v1/models` metadata first and then probes
//! the highest supported effort tier (`max` -> `xhigh` -> `high` -> `medium`
//! -> `low` -> `minimal`) directly against the provider, honoring both HTTP
//! 400 rejections and gateway downgrade headers such as `x-ci-warning`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Canonical reasoning effort ladder, ordered strictly from highest to lowest.
pub const REASONING_EFFORT_LADDER: &[&str] = &[
    "max", "xhigh", "high", "medium", "low", "minimal", "none",
];

/// Minimal non-empty sentinel for historical assistant `reasoning_content`.
///
/// Providers such as DeepSeek V4.1 Flash 1214 on CheaperInference silently
/// switch into non-reasoning mode (`reasoning_tokens = 0`) whenever any prior
/// assistant message omits `reasoning_content` or sends `""`. A single space
/// keeps thinking mode active without inflating context or replaying stale CoT.
pub const REASONING_HISTORY_SENTINEL: &str = " ";

/// Per-message ceiling for replaying genuine `reasoning_content` inside the
/// active user turn before falling back to head+tail clipping.
pub const ACTIVE_TURN_REASONING_MAX_CHARS: usize = 4_000;

/// Wire format used to pass the reasoning effort on `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningParamStyle {
    /// Nested object: `"reasoning": { "effort": "<level>" }` (OpenRouter / CI default).
    #[default]
    Nested,
    /// Top-level field: `"reasoning_effort": "<level>"` (OpenAI Chat Completions style).
    TopLevel,
    /// Model does not advertise or accept a portable reasoning effort parameter.
    None,
}

/// Cached reasoning capabilities discovered for a single model ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelReasoningCaps {
    pub model: String,
    pub supports_reasoning: bool,
    pub param_style: ReasoningParamStyle,
    /// Supported levels ordered highest -> lowest.
    pub supported_efforts: Vec<String>,
    /// Highest active (non-`none`) level detected, or `None` if reasoning is unsupported.
    pub highest_effort: Option<String>,
    /// How this entry was obtained (`api-enum`, `api+probe`, `api-metadata`, `probe`, `fallback`, `disabled`).
    pub source: String,
    /// Unix epoch seconds when detection last ran.
    pub checked_at: u64,
    /// Optional note such as a gateway downgrade warning observed in `x-ci-warning`.
    #[serde(default)]
    pub note: Option<String>,
    /// Set when the provider explicitly rejects `reasoning_content` on input
    /// assistant messages with HTTP 400/422 so future turns omit it cleanly.
    #[serde(default)]
    pub strip_reasoning_history: bool,
}

impl ModelReasoningCaps {
    /// Returns true if this cache entry is older than `ttl_secs`.
    pub fn is_stale(&self, now_secs: u64, ttl_secs: u64) -> bool {
        ttl_secs > 0 && now_secs.saturating_sub(self.checked_at) > ttl_secs
    }

    /// Fallback entry used when the API cannot be reached and no prior cache exists.
    pub fn fallback(model: &str, supports_reasoning: bool, now_secs: u64, note: Option<String>) -> Self {
        if !supports_reasoning {
            return Self {
                model: model.to_string(),
                supports_reasoning: false,
                param_style: ReasoningParamStyle::None,
                supported_efforts: Vec::new(),
                highest_effort: None,
                source: "disabled".to_string(),
                checked_at: now_secs,
                note,
                strip_reasoning_history: false,
            };
        }
        Self {
            model: model.to_string(),
            supports_reasoning: true,
            param_style: ReasoningParamStyle::Nested,
            supported_efforts: vec![
                "high".to_string(),
                "medium".to_string(),
                "low".to_string(),
                "none".to_string(),
            ],
            highest_effort: Some("high".to_string()),
            source: "fallback".to_string(),
            checked_at: now_secs,
            note,
            strip_reasoning_history: false,
        }
    }
}

/// Normalize a user-facing global reasoning setting (`auto`, `max`, ..., `none`).
///
/// Empty string maps to `"auto"` so the default behavior dynamically picks the
/// highest reasoning effort the API supports for the active model.
pub fn normalize_reasoning_setting(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "highest" | "default" => Some("auto"),
        "max" => Some("max"),
        "xhigh" => Some("xhigh"),
        "high" => Some("high"),
        "medium" => Some("medium"),
        "low" => Some("low"),
        "minimal" => Some("minimal"),
        "none" | "off" => Some("none"),
        _ => None,
    }
}

/// Normalize an explicit wire reasoning effort level (`max` .. `none`).
///
/// Returns `None` for `"auto"`, empty strings, or unrecognized tokens.
pub fn normalized_reasoning_effort(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "max" => Some("max"),
        "xhigh" => Some("xhigh"),
        "high" => Some("high"),
        "medium" => Some("medium"),
        "low" => Some("low"),
        "minimal" => Some("minimal"),
        "none" | "off" => Some("none"),
        _ => None,
    }
}

/// Order and deduplicate effort strings from highest to lowest using [`REASONING_EFFORT_LADDER`].
pub fn sort_and_dedup_efforts(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for &level in REASONING_EFFORT_LADDER {
        if raw
            .iter()
            .any(|item| normalized_reasoning_effort(item) == Some(level))
        {
            out.push(level.to_string());
        }
    }
    out
}

/// Pick the highest non-`none` effort from a sorted or unsorted slice.
pub fn highest_non_none(efforts: &[String]) -> Option<String> {
    let sorted = sort_and_dedup_efforts(efforts);
    sorted.into_iter().find(|e| e != "none")
}

/// Build the descending list of candidate efforts from a confirmed ceiling down to `none`.
pub fn ladder_from_ceiling(ceiling: &str) -> Vec<String> {
    let Some(norm) = normalized_reasoning_effort(ceiling) else {
        return Vec::new();
    };
    let Some(start) = REASONING_EFFORT_LADDER.iter().position(|&lvl| lvl == norm) else {
        return Vec::new();
    };
    REASONING_EFFORT_LADDER[start..]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Inspect a single `/v1/models` JSON entry to determine reasoning capability,
/// preferred parameter style, and any explicitly advertised effort enum.
pub fn caps_from_model_entry(
    entry: &Value,
) -> (Option<bool>, ReasoningParamStyle, Option<Vec<String>>) {
    let cap_reasoning = entry
        .get("capabilities")
        .and_then(|c| c.get("reasoning"))
        .and_then(Value::as_bool)
        .or_else(|| entry.get("supports_reasoning").and_then(Value::as_bool));

    let feature_reasoning = entry
        .get("features")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|f| f.eq_ignore_ascii_case("reasoning"))
        });

    let params: Vec<String> = match entry.get("supported_parameters") {
        Some(Value::Object(map)) => map
            .get("/v1/chat/completions")
            .or_else(|| map.get("chat_completions"))
            .or_else(|| map.values().next())
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(|s| s.to_ascii_lowercase())
                    .collect()
            })
            .unwrap_or_default(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.to_ascii_lowercase())
            .collect(),
        _ => Vec::new(),
    };

    let has_nested = params.iter().any(|p| p == "reasoning");
    let has_top = params.iter().any(|p| p == "reasoning_effort");
    let has_thinking = params.iter().any(|p| p == "thinking");

    let supports = match cap_reasoning {
        Some(false) if !has_nested && !has_top && !has_thinking => Some(false),
        Some(true) => Some(true),
        _ if feature_reasoning || has_nested || has_top || has_thinking => Some(true),
        _ => cap_reasoning,
    };

    let style = if has_nested {
        ReasoningParamStyle::Nested
    } else if has_top {
        ReasoningParamStyle::TopLevel
    } else if supports == Some(false) {
        ReasoningParamStyle::None
    } else {
        ReasoningParamStyle::Nested
    };

    // Check if the provider/gateway directly publishes an effort enum.
    let explicit_enum = [
        entry.get("reasoning_efforts"),
        entry.get("supported_reasoning_efforts"),
        entry.get("effort_levels"),
        entry
            .get("capabilities")
            .and_then(|c| c.get("reasoning_efforts")),
        entry
            .get("capabilities")
            .and_then(|c| c.get("supported_reasoning_efforts")),
    ]
    .into_iter()
    .flatten()
    .find_map(Value::as_array)
    .map(|arr| {
        let items: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        sort_and_dedup_efforts(&items)
    })
    .filter(|v| !v.is_empty());

    (supports, style, explicit_enum)
}

/// Extract allowed effort tokens mentioned in a provider HTTP 400/422 error body.
pub fn parse_allowed_efforts_from_error(body: &str) -> Vec<String> {
    let lower = body.to_ascii_lowercase();
    // Require an explicit enumeration marker so a rejection like
    // "unsupported effort max" never mistakes the rejected token for an allowed one.
    let Some(slice) = [
        "one of",
        "supported values",
        "allowed values",
        "valid values",
        "accepted values",
        "valid options",
        "choose from",
        "must be",
    ]
    .iter()
    .filter_map(|hint| lower.find(hint).map(|idx| &lower[idx + hint.len()..]))
    .next() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for token in slice.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(norm) = normalized_reasoning_effort(token)
            && !found.iter().any(|x: &String| x == norm)
        {
            found.push(norm.to_string());
        }
    }
    sort_and_dedup_efforts(&found)
}

/// Parse a gateway downgrade notice such as CheaperInference's `x-ci-warning` header.
///
/// Examples:
/// - `"reasoning_effort minimal is served as low"` -> `Some("low")`
/// - `"reasoning.effort max downgraded to xhigh"` -> `Some("xhigh")`
pub fn parse_warning_served_effort(warning: &str) -> Option<String> {
    let lower = warning.to_ascii_lowercase();
    if !lower.contains("reasoning") && !lower.contains("effort") {
        return None;
    }
    for marker in [
        "served as ",
        "using ",
        "downgraded to ",
        "clamped to ",
        "mapped to ",
        "replaced with ",
    ] {
        if let Some(idx) = lower.find(marker) {
            let rest = &lower[idx + marker.len()..];
            let tok: String = rest
                .trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if let Some(norm) = normalized_reasoning_effort(&tok) {
                return Some(norm.to_string());
            }
        }
    }
    None
}

/// True when an error message represents an HTTP 400/422 complaining about reasoning parameters.
pub fn is_reasoning_param_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    let is_client_err = lower.contains("400") || lower.contains("422") || lower.contains("bad request");
    let mentions_reasoning = lower.contains("reasoning_effort")
        || lower.contains("reasoning.effort")
        || lower.contains("\"reasoning\"")
        || lower.contains("'reasoning'")
        || (lower.contains("reasoning") && lower.contains("effort"));
    is_client_err && mentions_reasoning
}

/// True when an HTTP 400/422 rejects `reasoning_content` inside assistant input messages.
///
/// Explicitly returns `false` for DeepSeek-style errors demanding that
/// `reasoning_content` be passed back (`required`, `missing`, `must be passed`).
pub fn is_reasoning_history_rejected(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    let is_client_err =
        lower.contains("400") || lower.contains("422") || lower.contains("bad request");
    if !is_client_err || !lower.contains("reasoning_content") {
        return false;
    }
    let demands_it = lower.contains("must be passed")
        || lower.contains("required")
        || lower.contains("missing")
        || lower.contains("cannot be empty");
    if demands_it {
        return false;
    }
    lower.contains("unknown")
        || lower.contains("unrecognized")
        || lower.contains("unexpected")
        || lower.contains("not allowed")
        || lower.contains("not permitted")
        || lower.contains("not supported")
        || lower.contains("unsupported")
        || lower.contains("extra_forbidden")
        || lower.contains("extra field")
        || lower.contains("additional propert")
        || lower.contains("invalid field")
        || lower.contains("forbidden")
}

/// Bound genuine active-turn `reasoning_content` with a UTF-8 safe head+tail clip
/// so both the initial plan and final decision survive without blowing up payloads.
pub fn clip_reasoning_for_history(raw: &str, max_chars: usize) -> String {
    let total = raw.chars().count();
    if total <= max_chars || max_chars < 32 {
        return raw.chars().take(max_chars).collect();
    }
    let marker = "\n[...]\n";
    let avail = max_chars.saturating_sub(marker.chars().count());
    let head_len = avail * 3 / 8;
    let tail_len = avail - head_len;
    let head: String = raw.chars().take(head_len).collect();
    let tail: String = raw.chars().skip(total - tail_len).collect();
    format!("{head}{marker}{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_settings_and_efforts_including_max_and_none() {
        assert_eq!(normalize_reasoning_setting(""), Some("auto"));
        assert_eq!(normalize_reasoning_setting("AUTO"), Some("auto"));
        assert_eq!(normalize_reasoning_setting("highest"), Some("auto"));
        assert_eq!(normalize_reasoning_setting("max"), Some("max"));
        assert_eq!(normalize_reasoning_setting("off"), Some("none"));
        assert_eq!(normalize_reasoning_setting("turbo"), None);

        assert_eq!(normalized_reasoning_effort("auto"), None);
        assert_eq!(normalized_reasoning_effort(""), None);
        assert_eq!(normalized_reasoning_effort("MAX"), Some("max"));
        assert_eq!(normalized_reasoning_effort("xhigh"), Some("xhigh"));
        assert_eq!(normalized_reasoning_effort("off"), Some("none"));
    }

    #[test]
    fn parses_cheaperinference_and_openai_model_entries() {
        let ci_entry = json!({
            "id": "deepseek-v4.1-flash-1214",
            "capabilities": { "reasoning": true },
            "features": ["reasoning", "tool-use"],
            "supported_parameters": {
                "/v1/chat/completions": ["max_tokens", "reasoning", "include_reasoning"]
            }
        });
        assert_eq!(
            caps_from_model_entry(&ci_entry),
            (Some(true), ReasoningParamStyle::Nested, None)
        );

        let top_entry = json!({
            "id": "o4-test",
            "supported_parameters": ["max_tokens", "reasoning_effort"],
            "reasoning_efforts": ["low", "high", "medium"]
        });
        assert_eq!(
            caps_from_model_entry(&top_entry),
            (
                Some(true),
                ReasoningParamStyle::TopLevel,
                Some(vec!["high".into(), "medium".into(), "low".into()])
            )
        );

        let non_reasoning = json!({
            "id": "mistral-nemo",
            "capabilities": { "reasoning": false },
            "supported_parameters": { "/v1/chat/completions": ["max_tokens", "temperature"] }
        });
        assert_eq!(
            caps_from_model_entry(&non_reasoning),
            (Some(false), ReasoningParamStyle::None, None)
        );
    }

    #[test]
    fn parses_error_enums_and_downgrade_warnings() {
        let err = "Invalid value 'max' for reasoning_effort; expected one of: 'low', 'medium', 'high'.";
        assert_eq!(
            parse_allowed_efforts_from_error(err),
            vec!["high".to_string(), "medium".to_string(), "low".to_string()]
        );
        assert!(parse_allowed_efforts_from_error("unsupported effort max").is_empty());
        assert!(parse_allowed_efforts_from_error("invalid reasoning_effort: xhigh").is_empty());
        assert_eq!(
            parse_warning_served_effort("reasoning_effort minimal is served as low").as_deref(),
            Some("low")
        );
        assert_eq!(
            parse_warning_served_effort("reasoning.effort max downgraded to xhigh").as_deref(),
            Some("xhigh")
        );
        assert!(is_reasoning_param_error("provider ci returned 400 Bad Request: unsupported reasoning_effort 'max'"));
        assert!(!is_reasoning_param_error("provider ci returned 429 Too Many Requests: reasoning timeout"));
    }

    #[test]
    fn ladder_from_ceiling_preserves_descending_order() {
        assert_eq!(
            ladder_from_ceiling("xhigh"),
            vec!["xhigh", "high", "medium", "low", "minimal", "none"]
        );
        assert_eq!(highest_non_none(&["low".into(), "max".into(), "none".into()]).as_deref(), Some("max"));
    }

    #[test]
    fn detects_reasoning_history_rejection_and_clips_utf8_safely() {
        assert!(is_reasoning_history_rejected(
            "400 Bad Request: unknown field `reasoning_content` in assistant message"
        ));
        assert!(is_reasoning_history_rejected(
            "HTTP 422: reasoning_content is not allowed on input"
        ));
        assert!(!is_reasoning_history_rejected(
            "400 Bad Request: The reasoning_content in the thinking mode must be passed back"
        ));
        assert!(!is_reasoning_history_rejected(
            "400 Bad Request: missing required field reasoning_content"
        ));
        assert!(!is_reasoning_history_rejected(
            "429 Too Many Requests: reasoning_content rate limit"
        ));

        let long = format!("INICIO-áéíóú-{}FINAL-ñ", "x".repeat(500));
        let clipped = clip_reasoning_for_history(&long, 100);
        assert!(clipped.chars().count() <= 100);
        assert!(clipped.starts_with("INICIO-áéíóú-"));
        assert!(clipped.ends_with("FINAL-ñ"));
        assert!(clipped.contains("\n[...]\n"));
    }
}
