//! Jarvis memory layer: durable memory in Postgres, semantic index (Qdrant client available by
//! default; use `NoopVectorIndex` or disable default Cargo features per runbook),
//! Redis hot cache, retrieval, reinforcement, and outbox semantics.
//!
//! See `docs/memory-system.md` and `docs/memory-runbook.md`.

pub mod error;
pub mod memory;
pub mod persona;
pub mod storage;

#[cfg(feature = "scenario-harness")]
pub mod scenario_harness;

pub use error::JarvisMemoryError;

use sqlx::PgPool;

/// Run embedded SQL migrations (memory layer only).
pub async fn run_memory_migrations(pool: &PgPool) -> Result<(), sqlx::migrate::MigrateError> {
    sqlx::migrate!("./migrations").run(pool).await
}
