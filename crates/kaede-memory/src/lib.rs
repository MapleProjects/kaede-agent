//! Embedded Kaede Memory OS: typed long-term memory, dynamic entity slotting,
//! progressive context budgeting, pre-turn preflight, and Qdrant/SQLite backends.

pub mod backend;
pub mod embeddings;
pub mod engine;
pub mod entities;
pub mod ids;
pub mod types;

pub use engine::{KaedeMemory, PreflightOutput};
pub use types::{
    DeleteRequest, MemoryKind, MemoryStats, RecallHit, RecallRequest, UpdateRequest, WriteCandidate,
    WriteRequest, WriteResult,
};
