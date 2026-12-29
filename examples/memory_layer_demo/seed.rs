use super::*;

/// Store and scope shared by the demo steps.
#[derive(Clone, Copy)]
pub(crate) struct DemoStore<'a> {
    pub(crate) store: &'a PostgresMemoryStore,
    pub(crate) scope: &'a AgentScope,
}

/// Ids of the memory rows seeded by [`DemoStore::seed_memories`].
pub(crate) struct SeededMemories {
    pub(crate) legacy_fact: Uuid,
    pub(crate) current_fact: Uuid,
    pub(crate) fact_a: Uuid,
    pub(crate) fact_b: Uuid,
    pub(crate) interaction_id: Uuid,
    pub(crate) pattern_id: Uuid,
    pub(crate) artifact_id: Uuid,
}

impl DemoStore<'_> {
    pub(crate) async fn demo_profiles(&self) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        // --- Profiles: insert versions + fetch_latest_profile ---
        println!("=== [4] Profiles: insert_profile_version x2 + fetch_latest_profile ===");
        let profile_v7 = store
            .insert_profile_version(
                scope,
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
                scope,
                InsertProfileVersion {
                    id: None,
                    version: 8,
                    profile_data: json!({ "gen": 8 }),
                    derived_from: vec![],
                    supersedes_id: Some(profile_v7),
                },
            )
            .await?;

        let latest_profile = store.fetch_latest_profile(scope).await?.unwrap();
        println!(
            "fetch_latest_profile -> version={} id_matches_v8={}",
            latest_profile.version,
            latest_profile.id == profile_v8
        );
        Ok(())
    }

    pub(crate) async fn demo_goals(&self) -> Result<Uuid, PorqueMemoryError> {
        let Self { store, scope } = *self;

        // --- Goals: active + non-active + fetch_active_goals_by_ids ---
        println!("=== [5] Goals: upsert_goal + fetch_active_goals_by_ids ===");
        let goal_active = store
            .upsert_goal(
                scope,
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
                scope,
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
            .fetch_active_goals_by_ids(scope, &[goal_active, goal_archived])
            .await?;
        println!(
            "fetch_active_goals_by_ids(2 ids) returned {} rows (expect 1)",
            active_only.len()
        );
        Ok(goal_active)
    }

    pub(crate) async fn seed_memories(&self) -> Result<SeededMemories, PorqueMemoryError> {
        let Self { store, scope } = *self;

        // --- Memories: supersession, facts, interaction, pattern, artifact ---
        println!("=== [6] Memories: upsert_memory (types + supersession + applies_when) ===");

        let legacy_fact = store
            .upsert_memory(
                scope,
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
                scope,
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
                scope,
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
                scope,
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
                scope,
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
                scope,
                UpsertMemory {
                    id: None,
                    content: format!(
                        "Interaction log: user asked about porque memory {LEX_SNIPPET}."
                    ),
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
                scope,
                UpsertMemory {
                    id: None,
                    content: format!(
                        "Pattern: prefer concise answers in infra work {LEX_SNIPPET}."
                    ),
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
                scope,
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

        Ok(SeededMemories {
            legacy_fact,
            current_fact,
            fact_a,
            fact_b,
            interaction_id,
            pattern_id,
            artifact_id,
        })
    }
}
