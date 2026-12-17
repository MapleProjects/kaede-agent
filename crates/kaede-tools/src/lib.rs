//! Native Rust tools, background job manager, MCP stdio client, and bounded tool registry.

pub mod bash_intercept;
pub mod codebase;
pub mod codebase_engine;
pub mod codebase_extract;
pub mod codebase_index;
pub mod codebase_tools;
pub mod json_query;
pub mod mcp;
pub mod native;
pub mod registry;
pub mod system_tools;

pub use codebase::{call_http as codebase_call_http, is_codebase_tool};
pub use codebase_tools::{CodebaseTools, NATIVE_CODEBASE_TOOLS, is_native_codebase_tool};
pub use system_tools::{SYSTEM_TOOLS, is_system_tool};
pub use mcp::{McpManager, McpServerStatus};
pub use native::{
    EditOp, JobFinishedEvent, JobManager, clip_for_model, next_cron_epoch, sanitize_tool_output,
};
pub use registry::{
    AgentCallbacks, ParallelTaskSpec, ToolExecutionContext, ToolOutput, ToolPolicy, ToolRegistry,
};
