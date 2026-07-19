//! Run consolidation jobs manually (idempotent by time range).
//!
//! ```text
//! export PORQUE_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
//! cargo run --example consolidation_demo
//! ```

use porque::consolidation::{run_job, ConsolidationJob};
use porque::run_migrations;
use porque::storage::PostgresMemoryStore;
use sqlx::postgres::PgPoolOptions;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let url = std::env::var("PORQUE_DATABASE_URL")
        .or_else(|_| std::env::var("DATABASE_URL"))
        .map_err(|_| "set PORQUE_DATABASE_URL or DATABASE_URL")?;

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&url)
        .await?;
    run_migrations(&pool).await?;

    let store = PostgresMemoryStore::new(pool.clone());

    println!("=== nightly consolidation ===");
    let nightly = run_job(ConsolidationJob::Nightly, &store, &pool).await?;
    println!("{nightly}");

    println!("=== nightly again (expect skip) ===");
    let skip = run_job(ConsolidationJob::Nightly, &store, &pool).await?;
    println!("{skip}");

    println!("=== weekly consolidation ===");
    let weekly = run_job(ConsolidationJob::Weekly, &store, &pool).await?;
    println!("{weekly}");

    Ok(())
}
