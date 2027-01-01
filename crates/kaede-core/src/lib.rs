//! Core types, XDG paths, configuration, IPC protocol, and SQLite WAL persistence.

pub mod config;
pub mod json_minify;
pub mod paths;
pub mod protocol;
pub mod steps;
pub mod store;

pub use config::AgentConfig;
pub use json_minify::{minify_json, minify_json_in_text};
pub use paths::KaedePaths;
pub use protocol::{
    ChannelKind, ClientFrame, ImageAttachment, InterruptedSession, RouteTarget, ServerEvent,
    SessionSummary, StoredMessage, ToolCallRecord, UsageMetrics,
};
pub use store::StateStore;
