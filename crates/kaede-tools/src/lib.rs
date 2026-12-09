//! Native Rust tools, background job manager, MCP stdio client, and bounded tool registry.

pub mod mcp;
pub mod native;
pub mod registry;

pub use mcp::McpManager;
pub use native::{EditOp, JobFinishedEvent, JobManager, next_cron_epoch};
pub use registry::{
    AgentCallbacks, ParallelTaskSpec, ToolExecutionContext, ToolOutput, ToolPolicy, ToolRegistry,
};
