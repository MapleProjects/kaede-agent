//! Central Kaede Agent daemon: shared session hub, ReAct loop, WebSocket/IPC server,
//! subagent orchestrator, scheduler, and messaging channel adapters.

pub mod agent_guard;
pub mod channels;
pub mod daemon;
pub mod embed_server;
pub mod ws;
pub mod verify;

pub use daemon::{DaemonApp, run_daemon};
