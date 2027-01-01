//! Streaming OpenAI-compatible & CheaperInference LLM client with vision,
//! reasoning_content support, and prefix-cache telemetry.

pub mod cache;
pub mod client;
pub mod json_minify;
pub mod reasoning;
pub mod types;
pub mod vision;

pub use cache::{CacheStats, ResponseCache, cache_key};
pub use client::{
    CancelSignal, LlmClient, StreamObserver, StreamOutcome, build_payload,
    build_payload_with_reasoning, build_payload_with_reasoning_style, reasoning_is_degenerate,
};
pub use json_minify::{minify_json, minify_json_in_text};
pub use reasoning::{
    ACTIVE_TURN_REASONING_MAX_CHARS, ModelReasoningCaps, REASONING_EFFORT_LADDER,
    REASONING_HISTORY_SENTINEL, ReasoningParamStyle, caps_from_model_entry,
    clip_reasoning_for_history, highest_non_none, is_reasoning_history_rejected,
    is_reasoning_param_error, ladder_from_ceiling, normalize_reasoning_setting,
    normalized_reasoning_effort, parse_allowed_efforts_from_error, parse_warning_served_effort,
    sort_and_dedup_efforts,
};
pub use types::{
    ApiToolCall, ApiToolFunction, ChatMessage, CompletionRequest, CompletionResult, ContentPart,
    MessageContent, ToolDefinition,
};
pub use vision::{encode_image_attachment, infer_image_mime, probe_image_file};
