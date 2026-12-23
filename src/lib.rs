//! Porque personal intelligence: memory, turns, retrieval, consolidation.
//!
//! See `docs/memory-system.md`, `docs/memory-runbook.md`, and `docs/architecture.md`.

#[cfg(feature = "local-docker")]
pub mod local_stack;

pub mod artifacts;
pub mod audit;
pub mod config;
pub mod consolidation;
pub mod embedder;
pub mod error;
pub mod ideas;
pub mod memory;
pub mod persona;
pub mod profile;
pub mod scope;
pub mod storage;
pub mod training;

#[cfg(feature = "server")]
pub mod app;
#[cfg(feature = "server")]
pub mod graphiti;
#[cfg(feature = "server")]
pub mod llm;
#[cfg(feature = "server")]
pub mod personality;
#[cfg(feature = "server")]
pub mod transport;
#[cfg(feature = "server")]
pub mod turn;

#[cfg(feature = "scenario-harness")]
pub mod scenario_harness;

pub use error::PorqueMemoryError;
pub use scope::{AgentId, AgentScope, AgentScopeError};

#[cfg(feature = "server")]
pub use error::PorqueError;

use sqlx::PgPool;

/// Run embedded SQL migrations (memory layer + service schema).
pub async fn run_migrations(pool: &PgPool) -> Result<(), sqlx::migrate::MigrateError> {
    sqlx::migrate!("./migrations").run(pool).await
}

/// Back-compat alias for memory-only callers.
pub async fn run_memory_migrations(pool: &PgPool) -> Result<(), sqlx::migrate::MigrateError> {
    run_migrations(pool).await
}

#[cfg(feature = "server")]
pub use app::AppState;
#[cfg(feature = "server")]
pub use transport::http;
#[cfg(feature = "server")]
pub use turn::TurnEngine;
