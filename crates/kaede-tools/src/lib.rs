//! Native Rust tools, background job manager, MCP stdio client, and bounded tool registry.

pub mod mcp;
pub mod native;
pub mod registry;

pub use mcp::McpManager;
pub use native::JobManager;
pub use registry::{AgentCallbacks, ToolExecutionContext, ToolOutput, ToolRegistry};
