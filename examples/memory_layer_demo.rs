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

/// Shared by rows so `RetrieveOpts::lexical_fallback_snippet` can pull a wide candidate set.
const LEX_SNIPPET: &str = "example_layer_demo_fb";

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
            "DATABASE_URL must be set (see examples/memory_layer_demo.rs header)".into(),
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

    // --- Profiles: insert versions + fetch_latest_profile ---
    println!("=== [4] Profiles: insert_profile_version x2 + fetch_latest_profile ===");
    let profile_v7 = store
        .insert_profile_version(
            &scope,
            InsertProfileVersion {
                id: None,
                version: 7,
                profile_data: json!({ "gen": 7 }),
                derived_from: vec![],
                supersedes_id: None,
            },
        )
        .await?;

    let profile_v8 = store
        .insert_profile_version(
            &scope,
            InsertProfileVersion {
                id: None,
                version: 8,
                profile_data: json!({ "gen": 8 }),
                derived_from: vec![],
                supersedes_id: Some(profile_v7),
            },
        )
        .await?;

    let latest_profile = store.fetch_latest_profile(&scope).await?.unwrap();
    println!(
        "fetch_latest_profile -> version={} id_matches_v8={}",
        latest_profile.version,
        latest_profile.id == profile_v8
    );

    // --- Goals: active + non-active + fetch_active_goals_by_ids ---
    println!("=== [5] Goals: upsert_goal + fetch_active_goals_by_ids ===");
    let goal_active = store
        .upsert_goal(
            &scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "Active goal".into(),
                goal_type: "task".into(),
                status: "active".into(),
                confidence: 0.9,
                derived_from: vec![],
            },
        )
        .await?;

    let goal_archived = store
        .upsert_goal(
            &scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "Archived goal".into(),
                goal_type: "task".into(),
                status: "archived".into(),
                confidence: 0.5,
                derived_from: vec![],
            },
        )
        .await?;

    let active_only = store
        .fetch_active_goals_by_ids(&scope, &[goal_active, goal_archived])
        .await?;
    println!(
        "fetch_active_goals_by_ids(2 ids) returned {} rows (expect 1)",
        active_only.len()
    );

    // --- Memories: supersession, facts, interaction, pattern, artifact ---
    println!("=== [6] Memories: upsert_memory (types + supersession + applies_when) ===");

    let legacy_fact = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Legacy fact {LEX_SNIPPET} (superseded)."),
                summary: Some("legacy".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.8,
                importance: 0.5,
                applies_when: None,
                projects: vec!["demo_project".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let current_fact = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Current replacement for legacy. {LEX_SNIPPET}"),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.92,
                importance: 0.76,
                applies_when: None,
                projects: vec!["demo_project".into()],
                domain: Some("infra".into()),
                supersedes_id: Some(legacy_fact),
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let fact_a = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Fact A {LEX_SNIPPET} porque Postgres."),
                summary: Some("A".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.95,
                importance: 0.82,
                applies_when: None,
                projects: vec!["demo_project".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let fact_a = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: Some(fact_a),
                content: format!("Fact A (updated upsert). {LEX_SNIPPET} porque Postgres."),
                summary: Some("A-updated-by-demo".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.96,
                importance: 0.83,
                applies_when: None,
                projects: vec!["demo_project".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let fact_b = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Fact B contradictory partner {LEX_SNIPPET}."),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.9,
                importance: 0.55,
                applies_when: None,
                projects: vec![],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let interaction_id = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Interaction log: user asked about porque memory {LEX_SNIPPET}."),
                summary: None,
                memory_type: MemoryType::Interaction,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.88,
                importance: 0.6,
                applies_when: None,
                projects: vec!["demo_project".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let pattern_id = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Pattern: prefer concise answers in infra work {LEX_SNIPPET}."),
                summary: None,
                memory_type: MemoryType::Pattern,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.87,
                importance: 0.66,
                applies_when: Some(json!({
                    "topic_keywords": ["pattern_unique_kw"],
                    "modes": [],
                    "domains": ["infra"],
                })),
                projects: vec![],
                domain: Some("style".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let artifact_id = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Artifact / reference doc body {LEX_SNIPPET}."),
                summary: Some("artifact".into()),
                memory_type: MemoryType::Artifact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.99,
                importance: 0.4,
                applies_when: None,
                projects: vec![],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    println!(
        "row ids legacy={legacy_fact} current={current_fact} a={fact_a} b={fact_b} ix={interaction_id} pat={pattern_id} art={artifact_id}"
    );

    // --- Edges ---
    println!("=== [7] Graph: upsert_memory_edge + fetch_memory_edges_touching ===");
    store
        .upsert_memory_edge(
            &scope,
            UpsertMemoryEdge {
                from_id: fact_a,
                to_id: fact_b,
                edge_type: MemoryEdgeType::Contradicts,
                weight: 1.0,
            },
        )
        .await?;
    store
        .upsert_memory_edge(
            &scope,
            UpsertMemoryEdge {
                from_id: pattern_id,
                to_id: fact_a,
                edge_type: MemoryEdgeType::RelatesTo,
                weight: 1.0,
            },
        )
        .await?;
    store
        .upsert_memory_edge(
            &scope,
            UpsertMemoryEdge {
                from_id: pattern_id,
                to_id: fact_a,
                edge_type: MemoryEdgeType::Supports,
                weight: 0.95,
            },
        )
        .await?;

    let touching_a = store.fetch_memory_edges_touching(&scope, fact_a).await?;
    println!(
        "fetch_memory_edges_touching(fact_a): {} edges",
        touching_a.len()
    );

    // --- Contradictions (explicit row + retrieval pairwise filter uses active contradictions API) ---
    println!("=== [8] Contradictions: insert + fetch_* ===");
    let contra_id = store
        .insert_contradiction(
            &scope,
            UpsertContradictionEntry {
                memory_a_id: fact_a,
                memory_b_id: fact_b,
                domain: "infra".into(),
                state: "active".into(),
            },
        )
        .await?;

    let open_for_a = store
        .fetch_contradictions_for_memory(&scope, fact_a, false)
        .await?;
    println!(
        "fetch_contradictions_for_memory(active only) involving A: {}",
        open_for_a.len()
    );

    let batch_touch = store
        .fetch_active_contradictions_touching_any(&scope, &[fact_a, fact_b, artifact_id])
        .await?;
    println!(
        "fetch_active_contradictions_touching_any batch: {}",
        batch_touch.len()
    );

    // --- Manual retrieval_log append ---
    println!("=== [9] append_retrieval_logs (direct) ===");
    store
        .append_retrieval_logs(
            &scope,
            &[RetrievalLogEntry {
                retrieval_query_id: Uuid::new_v4(),
                session_id: Some(Uuid::new_v4()),
                memory_id: None,
                action: "demo_manual_append".into(),
                scores_json: json!({ "note": "memory_layer_demo" }),
            }],
        )
        .await?;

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

    // --- Direct reads ---
    println!("=== [11] Reads: fetch_memories + superseded_targets + fallback_candidates ===");
    let loaded = store
        .fetch_memories(
            &scope,
            &[legacy_fact, current_fact, fact_a, pattern_id, artifact_id],
        )
        .await?;
    println!("fetch_memories (5 ids) -> {}", loaded.len());

    let superseded_set = store
        .superseded_targets_among_ids(&scope, &[legacy_fact, current_fact, fact_a])
        .await?;
    println!(
        "superseded_targets_among_ids includes legacy_fact? {}",
        superseded_set.contains(&legacy_fact)
    );

    let fb = store
        .fallback_candidates(&scope, Utc::now(), Some(LEX_SNIPPET), 32_i64)
        .await?;
    println!("fallback_candidates({LEX_SNIPPET}) -> {} rows", fb.len());

    println!(
        "lexical_overlap sample: {:.3}",
        lexical_overlap("porque memory", "We use porque memory for durable facts",),
    );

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

    println!("=== [13] reinforce_pathway outcomes ===");
    reinforce_pathway(
        store.as_ref(),
        &scope,
        artifact_id,
        PathwayOutcome::Ignored,
        None,
        None,
        None,
    )
    .await?;

    let miss_corr = Uuid::new_v4();
    reinforce_pathway(
        store.as_ref(),
        &scope,
        interaction_id,
        PathwayOutcome::MissedButNeeded,
        None,
        Some(miss_corr),
        Some(session),
    )
    .await?;

    reinforce_pathway(
        store.as_ref(),
        &scope,
        current_fact,
        PathwayOutcome::Retrieved,
        None,
        None,
        None,
    )
    .await?;

    let fix_target = store
        .upsert_memory(
            &scope,
            UpsertMemory {
                id: None,
                content: format!("Row eligible for correction path {LEX_SNIPPET}."),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.93,
                importance: 0.72,
                applies_when: None,
                projects: vec![],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    reinforce_pathway(
        store.as_ref(),
        &scope,
        fix_target,
        PathwayOutcome::RetrievedCorrected,
        Some(InsertSuccessorHint {
            content: "Corrective interaction successor from demo".into(),
            summary: Some("reinforcement".into()),
        }),
        None,
        None,
    )
    .await?;

    let fix_row = store.fetch_memories(&scope, &[fix_target]).await?;
    println!(
        "after RetrievedCorrected, memory state={:?}",
        fix_row
            .first()
            .map(|m| m.state)
            .unwrap_or(MemoryState::Stable)
    );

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

    println!("=== [15] delete_memory_edge (Supports pattern->fact_a) ===");
    store
        .delete_memory_edge(&scope, pattern_id, fact_a, MemoryEdgeType::Supports)
        .await?;
    let edges_after = store.fetch_memory_edges_touching(&scope, fact_a).await?;
    println!(
        "fetch_memory_edges_touching(fact_a) after delete: {}",
        edges_after.len()
    );

    println!("=== [16] resolve_contradiction_record ===");
    store
        .resolve_contradiction_record(
            &scope,
            contra_id,
            ContradictionResolve {
                resolution: Some("demo resolved".into()),
                state: "resolved".into(),
            },
        )
        .await?;

    println!("\nmemory_layer_demo finished OK.");
    Ok(())
}

async fn build_vector_index() -> Result<Arc<dyn MemoryVectorIndex + Send + Sync>, PorqueMemoryError>
{
    #[cfg(feature = "qdrant")]
    {
        if let Ok(url) = std::env::var("QDRANT_URL").map(|s| s.trim().to_owned()) {
            if !url.is_empty() {
                let collection =
                    std::env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "porque_mem_demo".into());
                let dims: usize = std::env::var("QDRANT_DIMS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4);

                println!("Connecting QDRANT_URL={}", url.trim());
                let api_key = std::env::var("QDRANT_API_KEY")
                    .ok()
                    .filter(|k| !k.is_empty());

                let idx =
                    QdrantMemoryIndex::connect(url.trim(), api_key.as_deref(), collection, dims)
                        .await?;
                idx.ensure_collection().await?;
                println!("Qdrant ensure_collection OK");

                return Ok(Arc::new(idx));
            }
        }
    }

    println!("Using NoopVectorIndex dims=4 (set QDRANT_URL for live Qdrant)");
    Ok(Arc::new(NoopVectorIndex::new(4)))
}
