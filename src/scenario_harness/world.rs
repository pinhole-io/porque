use super::*;

pub(super) async fn seed_world(
    store: &PostgresMemoryStore,
    scope: &AgentScope,
    vector: &Arc<dyn MemoryVectorIndex + Send + Sync>,
    ctx_token: &str,
    _run_scope: Uuid,
    dims: usize,
) -> Result<SeedIds, PorqueMemoryError> {
    let next_profile_ver = match store.fetch_latest_profile(scope).await? {
        Some(p) => p.version.max(1) + 1,
        None => 1,
    };

    store
        .insert_profile_version(
            scope,
            InsertProfileVersion {
                id: None,
                version: next_profile_ver,
                profile_data: json!({
                    "working_style_notes": "User wants concrete stack facts and brief answers in execution mode.",
                    "scenario": "agent_scenario_demo"
                }),
                derived_from: vec![],
                supersedes_id: None,
            },
        )
        .await?;

    let goal_a = store
        .upsert_goal(
            scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "Ship Porque memory retrieval in production".into(),
                goal_type: "milestone".into(),
                status: "active".into(),
                confidence: 0.92,
                derived_from: vec![],
            },
        )
        .await?;

    let goal_b = store
        .upsert_goal(
            scope,
            UpsertGoal {
                id: Some(Uuid::new_v4()),
                statement: "Harden observability for memory pathway metrics".into(),
                goal_type: "quality".into(),
                status: "active".into(),
                confidence: 0.88,
                derived_from: vec![],
            },
        )
        .await?;

    let stack_fact = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "FACT: Porque persistence is Postgres-first; semantic index is optional Qdrant. {ctx_token}",
                ),
                summary: Some("stack".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.94,
                importance: 0.82,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let prior_interaction = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Prior session: aligned on Postgres + Redis for hot hints; discussed Qdrant for vectors {ctx_token}."
                ),
                summary: None,
                memory_type: MemoryType::Interaction,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.87,
                importance: 0.65,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let exec_pattern = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content:
                    "Pattern: prefers terse actionable answers when operating in execution mode."
                        .into(),
                summary: None,
                memory_type: MemoryType::Pattern,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.86,
                importance: 0.7,
                applies_when: Some(json!({
                    "modes": ["execution"],
                    "topic_keywords": [],
                    "domains": ["infra"],
                    "preference_group": "voice_cluster"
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

    let alt_pattern = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content:
                    "Pattern: prefers long thorough explanations with tradeoffs in execution mode."
                        .into(),
                summary: None,
                memory_type: MemoryType::Pattern,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.85,
                importance: 0.69,
                applies_when: Some(json!({
                    "modes": ["execution"],
                    "topic_keywords": [],
                    "domains": ["infra"],
                    "preference_group": "voice_cluster"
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

    store
        .upsert_memory_edge(
            scope,
            UpsertMemoryEdge {
                from_id: exec_pattern,
                to_id: stack_fact,
                edge_type: MemoryEdgeType::RelatesTo,
                weight: 0.85,
            },
        )
        .await?;

    let embed_fact: Vec<f32> = fake_embedding(&format!("porque postgres qdrant {ctx_token}"), dims);
    let embed_fact64: Vec<f64> = embed_fact.iter().map(|x| f64::from(*x)).collect();

    let vector_fact = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!("Embedding-backed fact row for similarity channel {ctx_token}."),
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
                qdrant_payload: json!({ "embedding": embed_fact64 }),
                enqueue_index: true,
            },
        )
        .await?;

    drain_memory_outbox(store, vector.as_ref(), 32).await?;

    let artifact = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Artifact codex excerpt: retrieval_log actions and reinforcement pathway outcomes (reference). {ctx_token}"
                ),
                summary: Some("codex".into()),
                memory_type: MemoryType::Artifact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.91,
                importance: 0.72,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let sla_strict = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Operational fact: Porque API SLO targets 99.95% availability monthly {ctx_token}."
                ),
                summary: Some("sla_strict".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.93,
                importance: 0.8,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("reliability".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let sla_relaxed = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Operational fact: during incidents we temporarily accept 99.0% for Porque read path {ctx_token}."
                ),
                summary: Some("sla_relaxed".into()),
                memory_type: MemoryType::Fact,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.89,
                importance: 0.78,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("reliability".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let contradiction_id = store
        .insert_contradiction(
            scope,
            UpsertContradictionEntry {
                memory_a_id: sla_strict,
                memory_b_id: sla_relaxed,
                domain: "infra".into(),
                state: "active".into(),
            },
        )
        .await?;

    let restructuring = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Internal note: memory row lifecycle restructuring candidate (non-stable drill). {ctx_token}"
                ),
                summary: None,
                memory_type: MemoryType::Interaction,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 0.72,
                importance: 0.5,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "restructuring".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let now = Utc::now();
    let expired_fact = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Expired tombstone drill fact (should filter by valid_until). {ctx_token}"
                ),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(now - Duration::days(30)),
                valid_until: Some(now - Duration::days(1)),
                confidence: 0.8,
                importance: 0.4,
                applies_when: None,
                projects: vec!["porque".into()],
                domain: Some("infra".into()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: json!({}),
                enqueue_index: false,
            },
        )
        .await?;

    let future_fact = store
        .upsert_memory(
            scope,
            UpsertMemory {
                id: None,
                content: format!(
                    "Future-effective fact drill (valid_from ahead of anchor). {ctx_token}"
                ),
                summary: None,
                memory_type: MemoryType::Fact,
                valid_from: Some(now + Duration::days(1)),
                valid_until: None,
                confidence: 0.8,
                importance: 0.4,
                applies_when: None,
                projects: vec!["porque".into()],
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
        "seed: stack={} interaction={} patterns=({}, {}) vector_fact={} artifact={} sla=({}, {}) contradiction={} restructuring={} temporal=({}, {})",
        short_id(stack_fact),
        short_id(prior_interaction),
        short_id(exec_pattern),
        short_id(alt_pattern),
        short_id(vector_fact),
        short_id(artifact),
        short_id(sla_strict),
        short_id(sla_relaxed),
        short_id(contradiction_id),
        short_id(restructuring),
        short_id(expired_fact),
        short_id(future_fact),
    );

    Ok(SeedIds {
        goal_a,
        goal_b,
        stack_fact,
        prior_interaction,
        exec_pattern,
        alt_pattern,
        vector_fact,
        artifact,
        sla_strict,
        sla_relaxed,
        restructuring,
        expired_fact,
        future_fact,
        contradiction_id,
    })
}
