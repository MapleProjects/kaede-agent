//! Native Rust tools, background job manager, MCP stdio client, and bounded tool registry.

pub mod codebase;
pub mod mcp;
pub mod native;
pub mod registry;

pub use codebase::{call_http as codebase_call_http, is_codebase_tool};
pub use mcp::{McpManager, McpServerStatus};
pub use native::{
    EditOp, JobFinishedEvent, JobManager, clip_for_model, next_cron_epoch, sanitize_tool_output,
};
pub use registry::{
    AgentCallbacks, ParallelTaskSpec, ToolExecutionContext, ToolOutput, ToolPolicy, ToolRegistry,
};
