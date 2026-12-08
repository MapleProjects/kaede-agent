//! Central Kaede Agent daemon: shared session hub, ReAct loop, WebSocket/IPC server,
//! subagent orchestrator, scheduler, and messaging channel adapters.

pub mod channels;
pub mod daemon;
pub mod ws;

pub use daemon::{DaemonApp, run_daemon};
