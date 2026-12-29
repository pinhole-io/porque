use super::*;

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
