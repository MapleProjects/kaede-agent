//! Streaming OpenAI-compatible & CheaperInference LLM client with vision,
//! reasoning_content support, and prefix-cache telemetry.

pub mod cache;
pub mod client;
pub mod types;
pub mod vision;

pub use cache::{CacheStats, ResponseCache, cache_key};
pub use client::{
    CancelSignal, LlmClient, StreamObserver, StreamOutcome, build_payload,
    build_payload_with_reasoning, normalized_reasoning_effort, reasoning_is_degenerate,
};
pub use types::{
    ApiToolCall, ApiToolFunction, ChatMessage, CompletionRequest, CompletionResult, ContentPart,
    MessageContent, ToolDefinition,
};
pub use vision::{encode_image_attachment, infer_image_mime, probe_image_file};
