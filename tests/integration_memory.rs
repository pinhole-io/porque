//! Postgres integration tests. Requires `DATABASE_URL`.
//!
//! ```text
//! export DATABASE_URL=postgres://USER:PASSWORD@HOST:5432/porque
//! cargo test -p porque --test integration_memory -- --ignored --nocapture
//! ```

use std::sync::Arc;

use chrono::Utc;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;

use porque::memory::reinforcement::reinforce_pathway;
use porque::memory::MemoryEdgeType;
use porque::memory::UserProfileVersion;
use porque::memory::{MemoryRetriever, MemoryType, PathwayOutcome, RetrievalQuery, RetrieveOpts};
use porque::run_memory_migrations;
use porque::storage::finalize_memory_qdrant_payload;
use porque::storage::traits::{
    ContradictionResolve, InsertProfileVersion, PorqueMemoryStore, UpsertContradictionEntry,
    UpsertGoal, UpsertMemory, UpsertMemoryEdge,
};
use porque::storage::{
    HotContextCache, LocalHotCache, LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex,
    PostgresMemoryStore, WarmPathBlobCache,
};

fn env_url() -> Option<String> {
    std::env::var("DATABASE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
}

#[tokio::test]
#[ignore = "requires Postgres (DATABASE_URL)"]
async fn postgres_profile_goals_retrieval_reinforcement_roundtrip() {
    let Some(url) = env_url() else {
        panic!("DATABASE_URL must be set for ignored integration test");
    };

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&url)
        .await
        .expect("connect Postgres");

    run_memory_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));

    let vid = store
        .insert_profile_version(InsertProfileVersion {
            id: None,
            version: 1,
            profile_data: json!({ "tone": "neutral" }),
            derived_from: vec![],
            supersedes_id: None,
        })
        .await
        .expect("insert_profile_version");

    let prof = store
        .fetch_latest_profile()
        .await
        .expect("fetch_latest_profile");
    assert!(prof.is_some());
    let UserProfileVersion {
        id,
        version,
        ref profile_data,
        ..
    } = prof.unwrap();
    assert_eq!(id, vid);
    assert_eq!(version, 1);
    assert_eq!(profile_data["tone"], json!("neutral"));

    let gid = store
        .upsert_goal(UpsertGoal {
            id: Some(Uuid::new_v4()),
            statement: "ship memory layer".into(),
            goal_type: "milestone".into(),
            status: "active".into(),
            confidence: 0.9,
            derived_from: vec![],
        })
        .await
        .expect("upsert_goal");

    let goals = store
        .fetch_active_goals_by_ids(&[gid])
        .await
        .expect("goals");
    assert_eq!(goals.len(), 1);
    assert_eq!(goals[0].statement, "ship memory layer");

    let mid = store
        .upsert_memory(UpsertMemory {
            id: None,
            content: "postgres stores rows".into(),
            summary: None,
            memory_type: MemoryType::Fact,
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 0.9,
            importance: 0.5,
            applies_when: None,
            projects: vec![],
            domain: Some("infra".into()),
            supersedes_id: None,
                source_turn_id: None,
            state: "stable".into(),
            qdrant_payload: json!({}),
            enqueue_index: false,
        })
        .await
        .expect("upsert_memory");

    reinforce_pathway(
        store.as_ref(),
        mid,
        PathwayOutcome::Retrieved,
        None,
        None,
        None,
    )
    .await
    .expect("reinforce_pathway");

    let mid2 = store
        .upsert_memory(UpsertMemory {
            id: None,
            content: "successor clarification about postgres persistence".into(),
            summary: None,
            memory_type: MemoryType::Interaction,
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 0.85,
            importance: 0.55,
            applies_when: None,
            projects: vec![],
            domain: Some("infra".into()),
            supersedes_id: Some(mid),
                source_turn_id: None,
            state: "stable".into(),
            qdrant_payload: json!({}),
            enqueue_index: false,
        })
        .await
        .expect("upsert successor memory");

    store
        .upsert_memory_edge(UpsertMemoryEdge {
            from_id: mid,
            to_id: mid2,
            edge_type: MemoryEdgeType::RelatesTo,
            weight: 1.0,
        })
        .await
        .expect("upsert_memory_edge");

    let edges_mid = store.fetch_memory_edges_touching(mid).await.expect("edges");
    assert!(
        edges_mid
            .iter()
            .any(|e| { e.from_id == mid && e.to_id == mid2 }),
        "expected touching edge",
    );

    let cid = store
        .insert_contradiction(UpsertContradictionEntry {
            memory_a_id: mid,
            memory_b_id: mid2,
            domain: "infra".into(),
            state: "active".into(),
        })
        .await
        .expect("insert contradiction");

    let open = store
        .fetch_contradictions_for_memory(mid2, false)
        .await
        .expect("fetch contradictions open");
    assert!(
        open.iter().any(|c| c.id == cid),
        "expected open contradiction involving successor",
    );

    store
        .resolve_contradiction_record(
            cid,
            ContradictionResolve {
                resolution: Some("tests resolved".into()),
                state: "resolved".into(),
            },
        )
        .await
        .expect("resolve contradiction");

    let open_after = store
        .fetch_contradictions_for_memory(mid2, false)
        .await
        .expect("contradictions after resolve");
    assert!(!open_after.iter().any(|c| c.id == cid));

    let superseded = store
        .superseded_targets_among_ids(&[mid, mid2])
        .await
        .expect("superseded scan");
    assert!(
        superseded.contains(&mid),
        "legacy row mid should appear as superseded target",
    );

    assert_eq!(
        finalize_memory_qdrant_payload(json!({"embedding":[0.1,0.2]}), mid, &MemoryType::Fact)
            .unwrap()["source_kind"],
        json!("memory"),
    );

    let count: i32 = sqlx::query_scalar("SELECT retrieval_count FROM memories WHERE id = $1")
        .bind(mid)
        .fetch_one(store.pool())
        .await
        .expect("retrieval_count");
    assert_eq!(count, 1);

    let hints = Arc::new(LocalHotCache::default()) as Arc<dyn HotContextCache + Send + Sync>;
    let vector = Arc::new(NoopVectorIndex::new(4)) as Arc<dyn MemoryVectorIndex + Send + Sync>;
    let retriever = MemoryRetriever::new(store.clone(), vector, hints);

    let q = RetrievalQuery {
        query_vector: vec![0.0; 4],
        embedding_source_text: "postgres".into(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: Some("infra".into()),
        active_projects: vec![],
        active_goal_ids: vec![gid],
        explicit_instruction: None,
        pattern_conflict_delta_threshold: 0.08,
    };

    let mut ropts = RetrieveOpts::default();
    ropts.lexical_fallback_snippet = Some("postgres".into());

    let (out, _logs) = retriever
        .retrieve(&q, Uuid::new_v4(), None, ropts)
        .await
        .expect("retrieve");

    assert!(out.profile_snapshot.is_some());
    assert_eq!(out.profile_snapshot.as_ref().unwrap().id, vid);
    assert_eq!(out.active_goals.len(), 1);
    assert_eq!(out.active_goals[0].id, gid);
    assert!(
        !out.items.iter().any(|sm| sm.memory.id == mid),
        "superseded legacy row should not surface once successor exists",
    );
    assert!(
        out.items.iter().any(|sm| sm.memory.id == mid2),
        "successor interaction should survive retrieval filters",
    );
}

#[tokio::test]
#[ignore = "requires Postgres (DATABASE_URL)"]
async fn postgres_warm_blob_cache_profiles_goals_write_through() {
    let Some(url) = env_url() else {
        panic!("DATABASE_URL must be set for ignored integration test");
    };

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&url)
        .await
        .expect("connect Postgres");

    run_memory_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));

    store
        .insert_profile_version(InsertProfileVersion {
            id: None,
            version: 12,
            profile_data: json!({ "from": "db" }),
            derived_from: vec![],
            supersedes_id: None,
        })
        .await
        .expect("insert_profile_version");

    let gid = store
        .upsert_goal(UpsertGoal {
            id: Some(Uuid::new_v4()),
            statement: "cached goal ".into(),
            goal_type: "task".into(),
            status: "active".into(),
            confidence: 0.92,
            derived_from: vec![],
        })
        .await
        .expect("upsert_goal");

    let warm = Arc::new(LocalWarmBlobCache::new()) as Arc<dyn WarmPathBlobCache + Send + Sync>;
    warm.set_json("prof_key", serde_json::Value::Bool(true), 60)
        .await
        .expect("seed bad cache");

    let hints = Arc::new(LocalHotCache::default()) as Arc<dyn HotContextCache + Send + Sync>;
    let vector = Arc::new(NoopVectorIndex::new(4)) as Arc<dyn MemoryVectorIndex + Send + Sync>;
    let retriever = MemoryRetriever::with_warm(store.clone(), vector, hints, warm.clone());

    let q = RetrievalQuery {
        query_vector: vec![0.0_f32; 4],
        embedding_source_text: String::new(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: None,
        active_projects: vec![],
        active_goal_ids: vec![gid],
        explicit_instruction: None,
        pattern_conflict_delta_threshold: 0.08,
    };

    let mut ropts = RetrieveOpts::default();
    ropts.profile_cache_key = Some("prof_key".into());
    ropts.goals_cache_key = Some("go_key".into());

    let (out, _logs) = retriever
        .retrieve(&q, Uuid::new_v4(), None, ropts)
        .await
        .expect("retrieve warm");

    let prof_snap = out.profile_snapshot.expect("profile");
    assert_eq!(prof_snap.version, 12);
    assert_eq!(prof_snap.profile_data["from"], json!("db"));

    let cached_prof = serde_json::from_value::<UserProfileVersion>(
        warm.get_json("prof_key")
            .await
            .expect("cache get")
            .expect("warm profile"),
    )
    .expect("warm profile parses");
    assert_eq!(cached_prof.id, prof_snap.id);

    let goals_cached = warm
        .get_json("go_key")
        .await
        .expect("goals get")
        .expect("warm goals");

    assert_eq!(goals_cached["goals"][0]["id"], json!(gid.to_string()),);

    assert_eq!(out.active_goals.len(), 1);
    assert_eq!(out.active_goals[0].id, gid);
}

#[tokio::test]
#[ignore = "requires Postgres (DATABASE_URL)"]
async fn postgres_active_contradiction_filters_inferior_duplicate() {
    let Some(url) = env_url() else {
        panic!("DATABASE_URL must be set for ignored integration test");
    };

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&url)
        .await
        .expect("connect Postgres");

    run_memory_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));

    let m_a = store
        .upsert_memory(UpsertMemory {
            id: None,
            content: "alpha_lex_signal token plus uniq_contra_fallback".into(),
            summary: None,
            memory_type: MemoryType::Fact,
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 1.0,
            importance: 0.94,
            applies_when: None,
            projects: vec![],
            domain: Some("infra".into()),
            supersedes_id: None,
                source_turn_id: None,
            state: "stable".into(),
            qdrant_payload: json!({}),
            enqueue_index: false,
        })
        .await
        .expect("fact a");

    let m_b = store
        .upsert_memory(UpsertMemory {
            id: None,
            content: "other fact uniq_contra_fallback only".into(),
            summary: None,
            memory_type: MemoryType::Fact,
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 0.92,
            importance: 0.3,
            applies_when: None,
            projects: vec![],
            domain: Some("infra".into()),
            supersedes_id: None,
                source_turn_id: None,
            state: "stable".into(),
            qdrant_payload: json!({}),
            enqueue_index: false,
        })
        .await
        .expect("fact b");

    store
        .insert_contradiction(UpsertContradictionEntry {
            memory_a_id: m_a,
            memory_b_id: m_b,
            domain: "infra".into(),
            state: "active".into(),
        })
        .await
        .expect("insert contradiction");

    let hints = Arc::new(LocalHotCache::default()) as Arc<dyn HotContextCache + Send + Sync>;
    let vector = Arc::new(NoopVectorIndex::new(4)) as Arc<dyn MemoryVectorIndex + Send + Sync>;
    let retriever = MemoryRetriever::new(store.clone(), vector, hints);

    let q = RetrievalQuery {
        query_vector: vec![0.0_f32; 4],
        embedding_source_text: "alpha_lex_signal token".into(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: Some("infra".into()),
        active_projects: vec![],
        active_goal_ids: vec![],
        explicit_instruction: None,
        pattern_conflict_delta_threshold: 0.08,
    };

    let mut ropts = RetrieveOpts::default();
    ropts.lexical_fallback_snippet = Some("uniq_contra_fallback".into());

    let (out, logs) = retriever
        .retrieve(&q, Uuid::new_v4(), None, ropts)
        .await
        .expect("retrieve contra");

    assert!(
        logs.iter()
            .any(|l| { l.memory_id == Some(m_b) && l.action == "filtered_active_contradiction" }),
        "expected contradiction filter log for loser m_b logs={logs:?}",
    );
    assert!(
        out.items.iter().any(|sm| sm.memory.id == m_a),
        "winner should survive budget",
    );
    assert!(
        !out.items.iter().any(|sm| sm.memory.id == m_b),
        "inferior contradictory memory should drop after resolution",
    );
}
