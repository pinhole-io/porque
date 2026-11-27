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

use porque::artifacts::{ArtifactStore, CreateArtifactRequest};
use porque::memory::reinforcement::reinforce_pathway;
use porque::memory::MemoryEdgeType;
use porque::memory::UserProfileVersion;
use porque::memory::{MemoryRetriever, MemoryType, PathwayOutcome, RetrievalQuery, RetrieveOpts};
use porque::storage::finalize_memory_qdrant_payload;
use porque::storage::traits::{
    ContradictionResolve, InsertProfileVersion, PorqueMemoryStore, UpsertContradictionEntry,
    UpsertGoal, UpsertMemory, UpsertMemoryEdge,
};
use porque::storage::{
    HotContextCache, LocalHotCache, LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex,
    PostgresMemoryStore, PostgresTurnStore, TurnStore, WarmPathBlobCache,
};
use porque::{run_migrations, AgentId, AgentScope, PorqueMemoryError};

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

    run_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));
    let scope = AgentScope::Owner;

    let vid = store
        .insert_profile_version(
            &scope,
            InsertProfileVersion {
                id: None,
                version: 1,
                profile_data: json!({ "tone": "neutral" }),
                derived_from: vec![],
                supersedes_id: None,
            },
        )
        .await
        .expect("insert_profile_version");

    let prof = store
        .fetch_latest_profile(&scope)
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
        .upsert_goal(
            &scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "ship memory layer".into(),
                goal_type: "milestone".into(),
                status: "active".into(),
                confidence: 0.9,
                derived_from: vec![],
            },
        )
        .await
        .expect("upsert_goal");

    let goals = store
        .fetch_active_goals_by_ids(&scope, &[gid])
        .await
        .expect("goals");
    assert_eq!(goals.len(), 1);
    assert_eq!(goals[0].statement, "ship memory layer");

    let mid = store
        .upsert_memory(
            &scope,
            UpsertMemory {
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
            },
        )
        .await
        .expect("upsert_memory");

    reinforce_pathway(
        store.as_ref(),
        &scope,
        mid,
        PathwayOutcome::Retrieved,
        None,
        None,
        None,
    )
    .await
    .expect("reinforce_pathway");

    let mid2 = store
        .upsert_memory(
            &scope,
            UpsertMemory {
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
            },
        )
        .await
        .expect("upsert successor memory");

    store
        .upsert_memory_edge(
            &scope,
            UpsertMemoryEdge {
                from_id: mid,
                to_id: mid2,
                edge_type: MemoryEdgeType::RelatesTo,
                weight: 1.0,
            },
        )
        .await
        .expect("upsert_memory_edge");

    let edges_mid = store
        .fetch_memory_edges_touching(&scope, mid)
        .await
        .expect("edges");
    assert!(
        edges_mid
            .iter()
            .any(|e| { e.from_id == mid && e.to_id == mid2 }),
        "expected touching edge",
    );

    let cid = store
        .insert_contradiction(
            &scope,
            UpsertContradictionEntry {
                memory_a_id: mid,
                memory_b_id: mid2,
                domain: "infra".into(),
                state: "active".into(),
            },
        )
        .await
        .expect("insert contradiction");

    let open = store
        .fetch_contradictions_for_memory(&scope, mid2, false)
        .await
        .expect("fetch contradictions open");
    assert!(
        open.iter().any(|c| c.id == cid),
        "expected open contradiction involving successor",
    );

    store
        .resolve_contradiction_record(
            &scope,
            cid,
            ContradictionResolve {
                resolution: Some("tests resolved".into()),
                state: "resolved".into(),
            },
        )
        .await
        .expect("resolve contradiction");

    let open_after = store
        .fetch_contradictions_for_memory(&scope, mid2, false)
        .await
        .expect("contradictions after resolve");
    assert!(!open_after.iter().any(|c| c.id == cid));

    let superseded = store
        .superseded_targets_among_ids(&scope, &[mid, mid2])
        .await
        .expect("superseded scan");
    assert!(
        superseded.contains(&mid),
        "legacy row mid should appear as superseded target",
    );

    let finalized = finalize_memory_qdrant_payload(
        &scope,
        json!({"embedding":[0.1,0.2]}),
        mid,
        &MemoryType::Fact,
    )
    .unwrap();
    assert_eq!(finalized["source_kind"], json!("memory"));
    assert_eq!(finalized["agent_id"], json!("owner"));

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

    let ropts = RetrieveOpts {
        lexical_fallback_snippet: Some("postgres".into()),
        ..Default::default()
    };

    let (out, _logs) = retriever
        .retrieve(&scope, &q, Uuid::new_v4(), None, ropts)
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

    run_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));
    let scope = AgentScope::Owner;

    store
        .insert_profile_version(
            &scope,
            InsertProfileVersion {
                id: None,
                version: 12,
                profile_data: json!({ "from": "db" }),
                derived_from: vec![],
                supersedes_id: None,
            },
        )
        .await
        .expect("insert_profile_version");

    let gid = store
        .upsert_goal(
            &scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "cached goal ".into(),
                goal_type: "task".into(),
                status: "active".into(),
                confidence: 0.92,
                derived_from: vec![],
            },
        )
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

    let ropts = RetrieveOpts {
        profile_cache_key: Some("prof_key".into()),
        goals_cache_key: Some("go_key".into()),
        ..Default::default()
    };

    let (out, _logs) = retriever
        .retrieve(&scope, &q, Uuid::new_v4(), None, ropts)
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

    run_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool));
    let scope = AgentScope::Owner;

    let m_a = store
        .upsert_memory(
            &scope,
            UpsertMemory {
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
            },
        )
        .await
        .expect("fact a");

    let m_b = store
        .upsert_memory(
            &scope,
            UpsertMemory {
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
            },
        )
        .await
        .expect("fact b");

    store
        .insert_contradiction(
            &scope,
            UpsertContradictionEntry {
                memory_a_id: m_a,
                memory_b_id: m_b,
                domain: "infra".into(),
                state: "active".into(),
            },
        )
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

    let ropts = RetrieveOpts {
        lexical_fallback_snippet: Some("uniq_contra_fallback".into()),
        ..Default::default()
    };

    let (out, logs) = retriever
        .retrieve(&scope, &q, Uuid::new_v4(), None, ropts)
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

#[tokio::test]
#[ignore = "requires Postgres (DATABASE_URL)"]
async fn postgres_agent_scope_partition_isolates_owner_chief_and_bots() {
    let Some(url) = env_url() else {
        panic!("DATABASE_URL must be set for ignored integration test");
    };

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&url)
        .await
        .expect("connect Postgres");
    run_migrations(&pool).await.expect("migrate");

    let store = Arc::new(PostgresMemoryStore::new(pool.clone()));
    let turn_store = PostgresTurnStore::new(pool.clone());
    let artifacts = ArtifactStore::new(pool.clone());

    let bot_a = AgentScope::Bot(AgentId::new("alpha-bot").unwrap());
    let bot_b = AgentScope::Bot(AgentId::new("beta-bot").unwrap());
    let chief = AgentScope::Chief;

    // Independent profile version 1 per scope (`UNIQUE (agent_id, version)`).
    for (scope, label) in [(&bot_a, "alpha"), (&bot_b, "beta"), (&chief, "chief")] {
        store
            .insert_profile_version(
                scope,
                InsertProfileVersion {
                    id: None,
                    version: 1,
                    profile_data: json!({ "persona": label }),
                    derived_from: vec![],
                    supersedes_id: None,
                },
            )
            .await
            .expect("insert scoped profile v1");
    }
    assert_eq!(
        store
            .fetch_latest_profile(&bot_a)
            .await
            .unwrap()
            .unwrap()
            .profile_data["persona"],
        json!("alpha")
    );
    assert_eq!(
        store
            .fetch_latest_profile(&bot_b)
            .await
            .unwrap()
            .unwrap()
            .profile_data["persona"],
        json!("beta")
    );

    // Memory isolation across scopes.
    let secret_token = format!("scope_iso_{}", Uuid::new_v4().simple());
    let mem_a = store
        .upsert_memory(
            &bot_a,
            UpsertMemory {
                id: None,
                content: format!("alpha private fact {secret_token}"),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.95,
                importance: 0.9,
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
        .await
        .expect("insert bot_a memory");

    assert!(store
        .fetch_memories(&bot_b, &[mem_a])
        .await
        .unwrap()
        .is_empty());
    assert!(store
        .fallback_candidates(&bot_b, Utc::now(), Some(&secret_token), 16)
        .await
        .unwrap()
        .is_empty());

    // Cross-scope session and artifact access rejected with Conflict.
    let session_a = turn_store
        .create_session(&bot_a, None, json!({}))
        .await
        .expect("create bot_a session");
    assert!(matches!(
        turn_store.get_session(&bot_b, session_a.id).await,
        Err(PorqueMemoryError::Conflict(_))
    ));

    let art_a = artifacts
        .create(
            &bot_a,
            CreateArtifactRequest {
                artifact_type: "note".into(),
                title: "alpha note".into(),
                content: "private".into(),
                projects: vec![],
                domain: Some("infra".into()),
                metadata: json!({}),
                supersedes_id: None,
            },
        )
        .await
        .expect("create bot_a artifact");
    assert!(matches!(
        artifacts.get(&bot_b, art_a.id).await,
        Err(PorqueMemoryError::Conflict(_))
    ));
}
