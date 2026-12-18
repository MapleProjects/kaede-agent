//! Core types, XDG paths, configuration, IPC protocol, and SQLite WAL persistence.

pub mod config;
pub mod paths;
pub mod protocol;
pub mod steps;
pub mod store;

pub use config::AgentConfig;
pub use paths::KaedePaths;
pub use protocol::{
    ChannelKind, ClientFrame, ImageAttachment, InterruptedSession, RouteTarget, ServerEvent,
    SessionSummary, StoredMessage, ToolCallRecord, UsageMetrics,
};
pub use store::StateStore;
