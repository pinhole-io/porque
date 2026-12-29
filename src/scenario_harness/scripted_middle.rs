use super::turns::ScenarioTurns;
use super::*;

impl ScenarioTurns<'_> {
    pub(super) async fn run_budget_turn(
        &self,
        spec: usize,
        turn: u32,
    ) -> Result<(), PorqueMemoryError> {
        let Self {
            harness,
            ids,
            cfg,
            hint_default,
        } = *self;

        match spec {
            12 => {
                let mut o = harness.base_opts();
                o.max_budget_items = 3;
                let q = harness.mk_query(
                    "porque redis postgres qdrant retrieval stack",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "tight max_budget_items=3",
                        q,
                        o,
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            13 => {
                let mut o = harness.base_opts();
                o.minimum_loaded_before_fallback = 2;
                let q = harness.mk_query(
                    "fallback pressure porque infra lexically enriched",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "low minimum_loaded → lexical fallback",
                        q,
                        o,
                        Some(&[][..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            14 => {
                let q = harness.mk_query(
                    "porque codex reference documentation operators",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "artifact + facts",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            15 => {
                let q = harness.mk_query(
                    "SLA uptime targets incidents reliability porque api",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "contradiction pair · active tension",
                        q,
                        harness.base_opts(),
                        Some(&[ids.sla_strict, ids.sla_relaxed][..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            16 => {
                harness
                    .store
                    .resolve_contradiction_record(
                        &harness.scope,
                        ids.contradiction_id,
                        ContradictionResolve {
                            resolution: Some(
                                "agreed blended SLO under incident flag; doc in runbook".into(),
                            ),
                            state: "resolved".into(),
                        },
                    )
                    .await?;
                println!("Turn {turn} [resolve_contradiction_record · open → resolved]");
            }
            17 => {
                let q = harness.mk_query(
                    "SLA uptime targets incidents reliability porque api",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "post-resolve · both SLA facts may rank",
                        q,
                        harness.base_opts(),
                        Some(&[ids.sla_strict, ids.sla_relaxed][..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            18 => {
                let q = harness.mk_query(
                    "charlotte consumer service boundaries ownership",
                    Some("planning"),
                    Some("infra"),
                    &["charlotte"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "project overlap gate (charlotte-only query)",
                        q,
                        harness.base_opts(),
                        Some(&[][..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            _ => unreachable!("script index out of range"),
        }
        Ok(())
    }

    pub(super) async fn run_midrun_turn(
        &self,
        spec: usize,
        turn: u32,
    ) -> Result<(), PorqueMemoryError> {
        let Self {
            harness,
            ids,
            cfg,
            hint_default,
        } = *self;
        let ctx_token = &harness.ctx_token;
        let dims = harness.dims;

        match spec {
            19 => {
                let nv = match harness.store.fetch_latest_profile(&harness.scope).await? {
                    Some(p) => p.version.max(1) + 1,
                    None => 1,
                };
                harness
                    .store
                    .insert_profile_version(
                        &harness.scope,
                        InsertProfileVersion {
                            id: None,
                            version: nv,
                            profile_data: json!({
                                "working_style_notes": "Prefers citations to memory ids when answering.",
                                "scenario": "agent_scenario_demo_midrun",
                                "turn": turn,
                            }),
                            derived_from: vec![],
                            supersedes_id: None,
                        },
                    )
                    .await?;
                let q = harness.mk_query(
                    "profile aware answer style porque",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "new profile version (warm-cache write-through)",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            20 => {
                let embed: Vec<f32> = fake_embedding(
                    &format!("midrun indexed fact porque kafka {ctx_token}"),
                    dims,
                );
                let embed64: Vec<f64> = embed.iter().map(|x| f64::from(*x)).collect();
                let mid_vec = harness
                    .store
                    .upsert_memory(
                        &harness.scope,
                        UpsertMemory {
                            id: None,
                            content: format!(
                                "Mid-run vector-backed fact Kafka outbox pacing {ctx_token}."
                            ),
                            summary: Some("midrun_index".into()),
                            memory_type: MemoryType::Fact,
                            valid_from: Some(Utc::now()),
                            valid_until: None,
                            confidence: 0.88,
                            importance: 0.62,
                            applies_when: None,
                            projects: vec!["porque".into()],
                            domain: Some("infra".into()),
                            supersedes_id: None,
                            source_turn_id: None,
                            state: "stable".into(),
                            qdrant_payload: json!({ "embedding": embed64 }),
                            enqueue_index: true,
                        },
                    )
                    .await?;
                drain_memory_outbox(harness.store.as_ref(), harness.vector.as_ref(), 32).await?;
                println!(
                    "    → upsert + drain mid-run vector row id={}",
                    short_id(mid_vec)
                );

                let q = harness.mk_query(
                    "kafka streaming outbox porque memory indexing",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "vector hit after mid-run upsert",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            21 => {
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.alt_pattern,
                    PathwayOutcome::Ignored,
                    None,
                    None,
                    harness.session_id,
                )
                .await?;
                println!(
                    "Turn {turn} [pathway Ignored · alt_pattern] id={}",
                    short_id(ids.alt_pattern)
                );
            }
            22 => {
                let mut o = harness.base_opts();
                o.include_latest_profile = false;
                o.max_goal_items = 0;
                let q = harness.mk_query(
                    "minimal envelope no profile goals hydration",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "opts: omit profile · max_goal_items=0",
                        q,
                        o,
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            23 => {
                let mut o = harness.base_opts();
                o.lexical_fallback_snippet = Some("zzz_nonexistent_lexical_nonsense".into());
                let q = harness.mk_query(
                    "porque postgres still relevant",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "broken lexical snippet (vector + hints only)",
                        q,
                        o,
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            _ => unreachable!("script index out of range"),
        }
        Ok(())
    }
}
