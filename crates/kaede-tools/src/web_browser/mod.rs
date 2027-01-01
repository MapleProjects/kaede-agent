//! Navegador real por CDP, portado de `kaede-web-tools` como módulo nativo.
//!
//! Antes era un MCP aparte (`kaede-web`). Ahora vive dentro del agente: las
//! tools `see`, `act` y `web` se ejecutan en este proceso, sin servidor MCP ni
//! subproceso.

pub mod adblock;
pub mod browser;
pub mod cdp;
pub mod frames;
pub mod gateway;
pub mod page;
pub mod shot;
pub mod tools;

pub use tools::{WEB_TOOLS, call, is_web_tool, tool_definitions};
