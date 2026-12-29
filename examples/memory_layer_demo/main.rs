//! Full walkthrough of the `porque` memory layer: store APIs, reads, retrieval, reinforcement, outbox, Qdrant.
//!
//! From `porque/`:
//!
//! ```text
//! export DATABASE_URL=postgres://USER:PASSWORD@HOST:5432/db
//! cargo run --example memory_layer_demo
//! ```
//!
//! Optional:
//!
//! ```text
//! export REDIS_URL=redis://127.0.0.1/
//! export QDRANT_URL=http://127.0.0.1:6334
//! export QDRANT_COLLECTION=porque_mem_demo
//! export QDRANT_DIMS=4
//! ```
//!
//! Use a **dedicated** Postgres database for Porque so `_sqlx_migrations` does not clash with other services.

use std::sync::Arc;

use chrono::Utc;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;

use porque::memory::reinforcement::reinforce_pathway;
use porque::memory::{
    lexical_overlap, MemoryEdgeType, MemoryRetriever, MemoryState, MemoryType, PathwayOutcome,
    RetrievalLogEntry, RetrievalQuery, RetrieveOpts,
};
use porque::run_memory_migrations;
use porque::storage::traits::{
    ContradictionResolve, HotContextCache, PorqueMemoryStore, UpsertContradictionEntry, UpsertGoal,
    UpsertMemory, UpsertMemoryEdge, WarmPathBlobCache,
};
#[cfg(feature = "qdrant")]
use porque::storage::QdrantMemoryIndex;
use porque::storage::{
    drain_memory_outbox, InsertProfileVersion, InsertSuccessorHint, LocalHotCache,
    LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex, PostgresMemoryStore, RedisHotCache,
    RedisWarmBlobCache,
};
use porque::{AgentScope, PorqueMemoryError};

mod graph;
mod reinforce;
mod seed;
mod vector;

use seed::DemoStore;
use vector::{build_vector_index, LEX_SNIPPET};

#[tokio::main]
async fn main() {
    if let Err(e) = demo().await {
        eprintln!("memory_layer_demo failed: {e}");
        std::process::exit(1);
    }
}

async fn demo() -> Result<(), PorqueMemoryError> {
    let database_url = std::env::var("DATABASE_URL").map_err(|_| {
        PorqueMemoryError::InvalidState(
            "DATABASE_URL must be set (see examples/memory_layer_demo/main.rs header)".into(),
        )
    })?;

    let scope = AgentScope::Owner;

    println!("=== [1] Postgres: connect + migrate ===");
    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&database_url)
        .await?;
    run_memory_migrations(&pool).await?;
    let store = Arc::new(PostgresMemoryStore::new(pool));

    println!("=== [2] Vector index (Qdrant or noop) ===");
    let vector: Arc<dyn MemoryVectorIndex + Send + Sync> = build_vector_index().await?;
    let dims = vector.dimensions();

    println!("=== [3] Hot + warm cache (Redis or local) ===");
    let redis_url = std::env::var("REDIS_URL")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let hints: Arc<dyn HotContextCache + Send + Sync> = match &redis_url {
        Some(url) => Arc::new(RedisHotCache::connect(url.trim()).await?),
        None => Arc::new(LocalHotCache::default()),
    };

    let warm: Arc<dyn WarmPathBlobCache + Send + Sync> = match &redis_url {
        Some(url) => Arc::new(RedisWarmBlobCache::connect(url.trim()).await?),
        None => Arc::new(LocalWarmBlobCache::new()),
    };

    let steps = DemoStore {
        store: &store,
        scope: &scope,
    };

    steps.demo_profiles().await?;
    let goal_active = steps.demo_goals().await?;
    let memories = steps.seed_memories().await?;

    steps.demo_edges(&memories).await?;
    let contra_id = steps.demo_contradictions(&memories).await?;
    steps.demo_retrieval_log().await?;

    // --- Vector-backed row early (before retrieve) so Qdrant similarity can fire ---
    let embed_f32: Vec<f32> = (0..dims).map(|i| 0.15 + (i as f32) * 0.11).collect();
    let embed_f64: Vec<f64> = embed_f32.iter().map(|x| f64::from(*x)).collect();

    println!("=== [10] Index outbox: upsert_memory enqueue_index + peek_index_outbox + drain ===");
    let indexed_id = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Semantically indexed row {LEX_SNIPPET}."),
                summary: Some("vector row".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.9,
                importance: 0.7,
                applies_when: None,
                projects: vec![],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({ "embedding": embed_f64 }),
                enqueue_index: true,
            },
        )
        .await?;

    let pending = store.peek_index_outbox(64).await?;
    println!("peek_index_outbox pending rows: {}", pending.len());

    drain_memory_outbox(store.as_ref(), vector.as_ref(), 64).await?;
    println!("drain_memory_outbox done (indexed memory {indexed_id})");

    if vector.is_real_index() {
        let hits = vector
            .search_similar(&scope, &embed_f32, std::cmp::min(8, dims.max(1)))
            .await?;
        println!(
            "MemoryVectorIndex::search_similar (same embedding sketch): {:?}",
            hits.first()
        );
    }

    steps.demo_reads(&memories).await?;

    // --- Retriever ---
    println!("=== [12] MemoryRetriever (warm paths + redis hints optional) ===");
    let mut retrieve_opts = RetrieveOpts {
        redis_hints_degraded_ok: true,
        lexical_fallback_snippet: Some(LEX_SNIPPET.into()),
        profile_cache_key: Some("demo/profile".into()),
        goals_cache_key: Some("demo/goals".into()),
        warm_cache_ttl_secs: 120,
        minimum_loaded_before_fallback: 2,
        ..Default::default()
    };

    if redis_url.is_some() {
        hints
            .set_hint_ids(
                "memory_layer_demo",
                &[indexed_id],
                retrieve_opts.warm_cache_ttl_secs,
            )
            .await?;
        retrieve_opts.redis_hint_key = Some("memory_layer_demo".into());
    }

    let retriever = MemoryRetriever::with_warm(store.clone(), vector.clone(), hints, warm.clone());

    let session = Uuid::new_v4();
    let q = RetrievalQuery {
        query_vector: embed_f32.clone(),
        embedding_source_text: format!(
            "porque memory pattern_unique_kw infra {LEX_SNIPPET} Postgres"
        ),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: Some("infra".into()),
        active_projects: vec!["demo_project".into()],
        active_goal_ids: vec![goal_active],
        explicit_instruction: Some("keep it concise".into()),
        pattern_conflict_delta_threshold: 0.08,
    };

    println!("first retrieve ...");
    let (_warmup, _) = retriever
        .retrieve(
            &scope,
            &q,
            Uuid::new_v4(),
            Some(session),
            retrieve_opts.clone(),
        )
        .await?;

    println!("second retrieve ...");
    let (out, logs) = retriever
        .retrieve(
            &scope,
            &q,
            Uuid::new_v4(),
            Some(session),
            retrieve_opts.clone(),
        )
        .await?;

    println!(
        "retrieve -> profile_gen={:?} goals={} items_len={}",
        out.profile_snapshot
            .as_ref()
            .map(|p| &p.profile_data["gen"]),
        out.active_goals.len(),
        out.items.len(),
    );

    println!(
        "retrieve log actions sample: {}",
        logs.iter()
            .map(|entry| entry.action.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );

    if logs
        .iter()
        .any(|entry| entry.action == "filtered_active_contradiction")
    {
        println!("(saw filtered_active_contradiction from active contradiction)");
    }

    steps.demo_reinforcement(&memories, session).await?;

    println!("=== [14] retrieve with include_non_stable_memories ===");
    let mut opts_unstable = retrieve_opts.clone();
    opts_unstable.include_non_stable_memories = true;
    let (out_open, _) = retriever
        .retrieve(&scope, &q, Uuid::new_v4(), Some(session), opts_unstable)
        .await?;
    println!(
        "include_non_stable items={} degraded={:?}",
        out_open.items.len(),
        out_open.degraded
    );

    steps.demo_cleanup(&memories, contra_id).await?;

    println!("\nmemory_layer_demo finished OK.");
    Ok(())
}
