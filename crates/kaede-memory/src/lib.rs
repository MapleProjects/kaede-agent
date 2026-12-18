//! Kaede Memory OS: typed long-term memory, dynamic entity slotting,
//! progressive context budgeting, pre-turn preflight, Qdrant backend, and encrypted Vault.

pub mod backend;
pub mod embeddings;
pub mod engine;
pub mod entities;
pub mod ids;
pub mod types;
pub mod vault;
pub mod workflow;

pub use engine::{KaedeMemory, PreflightOutput};
pub use types::{
    DeleteRequest, MemoryKind, MemoryStats, RecallHit, RecallRequest, UpdateRequest,
    WorkflowMatch, WorkflowOptimizeRequest, WorkflowSaveRequest, WorkflowSaveResult,
    WriteCandidate, WriteRequest, WriteResult,
};
pub use vault::{
    CredentialSaveRequest, CredentialSecret, CredentialSummary, CredentialUpdateRequest,
    CredentialVault, contains_possible_secret,
};
