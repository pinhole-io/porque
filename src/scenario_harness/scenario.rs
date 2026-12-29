use super::turns::ScenarioTurns;
use super::*;

pub async fn run() -> Result<ScenarioRunSummary, PorqueMemoryError> {
    let cfg = RunConfig::from_env();
    let database_url = std::env::var("DATABASE_URL").map_err(|_| {
        PorqueMemoryError::InvalidState(
            "DATABASE_URL must be set (see examples/agent_scenario_demo.rs header)".into(),
        )
    })?;

    println!("--- Agent scenario: wiring store ---");
    let cap_active = if cfg.push_limits {
        TURNS_CAP_PUSH_LIMITS
    } else {
        TURNS_CAP_NORMAL
    };
    println!(
        "Config: AGENT_SCENARIO_TURNS={} (clamp {}..={}) · PUSH_LIMITS={} · VERBOSE={} · PRINT_MARKDOWN={}",
        cfg.turns,
        TURNS_CLAMP_MIN,
        cap_active,
        cfg.push_limits,
        cfg.verbose,
        cfg.print_retrieval_markdown
    );

    let pool = PgPoolOptions::new()
        .max_connections(if cfg.push_limits { 32 } else { 8 })
        .connect(&database_url)
        .await?;
    run_memory_migrations(&pool).await?;
    let store = Arc::new(PostgresMemoryStore::new(pool));

    let run_scope = Uuid::new_v4();
    let ctx_token = format!("agent_ctx_{run_scope}");
    println!("Run-scoped hook: lexical={ctx_token}");

    let vector: Arc<dyn MemoryVectorIndex + Send + Sync> = build_vector_index(run_scope).await?;
    let dims = vector.dimensions();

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

    let redis_hint_key = format!("agent_scenario:{run_scope}");
    let session_id = Some(Uuid::new_v4());

    let scope = AgentScope::Owner;
    println!(
        "\n=== Turn -1 · Seed (profile, goals, memories, contradiction, temporal, vector) ==="
    );
    let ids = seed_world(store.as_ref(), &scope, &vector, &ctx_token, run_scope, dims).await?;

    let harness = Harness {
        scope,
        store,
        vector,
        hints,
        warm,
        ctx_token,
        redis_url,
        dims,
        session_id,
        redis_hint_key,
        print_retrieval_markdown: cfg.print_retrieval_markdown,
    };

    println!(
        "\n=== Scripted block: up to {SCRIPTED_TURNS} condition turns, then stress tail to reach {} total ===",
        cfg.turns
    );

    let mut turn: u32 = 0;
    let turns = ScenarioTurns {
        harness: &harness,
        ids: &ids,
        cfg: &cfg,
        hint_default: [ids.prior_interaction, ids.stack_fact, ids.vector_fact],
    };

    // --- Fixed script (comprehensive conditions) ---
    for spec in 0..cfg.turns.min(SCRIPTED_TURNS) {
        turn += 1;
        turns.run_scripted_turn(spec, turn).await?;
    }

    let turn = turns.run_stress_tail(turn).await?;

    println!(
        "\n--- Agent scenario complete · {} turns{} · temporal(expired={}, future={}, restructuring={}) ---",
        turn,
        if cfg.push_limits {
            " · PUSH_LIMITS (heavy Postgres/Qdrant/Redis)"
        } else {
            ""
        },
        short_id(ids.expired_fact),
        short_id(ids.future_fact),
        short_id(ids.restructuring)
    );
    Ok(ScenarioRunSummary {
        ctx_token: harness.ctx_token.clone(),
        session_id: harness.session_id,
        vector_run_scope: run_scope,
        seeded_goal_a: ids.goal_a,
        seeded_goal_b: ids.goal_b,
    })
}
