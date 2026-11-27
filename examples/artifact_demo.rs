//! Artifact store: create, fetch, supersede (Postgres only).
//!
//! ```text
//! export PORQUE_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
//! cargo run --example artifact_demo
//! ```

use porque::artifacts::{ArtifactStore, CreateArtifactRequest};
use porque::{run_migrations, AgentScope};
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

    let store = ArtifactStore::new(pool);
    let scope = AgentScope::Owner;

    let v1 = store
        .create(
            &scope,
            CreateArtifactRequest {
                artifact_type: "plan".into(),
                title: "Porque rollout plan".into(),
                content: "# Phase 1\nShip turn harness and HTTP API.".into(),
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                metadata: serde_json::json!({ "author": "demo" }),
                supersedes_id: None,
            },
        )
        .await?;
    println!("created v{} id={}", v1.version, v1.id);

    let loaded = store.get(&scope, v1.id).await?;
    println!(
        "fetched title={:?} chars={}",
        loaded.title,
        loaded.content.len()
    );

    let v2 = store
        .create(
            &scope,
            CreateArtifactRequest {
                artifact_type: "plan".into(),
                title: "Porque rollout plan (revised)".into(),
                content: "# Phase 1\nShip turn harness.\n# Phase 2\nConsolidation.".into(),
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                metadata: serde_json::json!({ "author": "demo", "revision": 2 }),
                supersedes_id: Some(v1.id),
            },
        )
        .await?;
    println!("superseded with v{} id={}", v2.version, v2.id);

    let by_domain = store.search_by_domain(&scope, "infra", 5).await?;
    println!("search infra: {} artifact(s)", by_domain.len());

    Ok(())
}
