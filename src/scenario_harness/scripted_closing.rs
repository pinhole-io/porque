use super::turns::ScenarioTurns;
use super::*;

impl ScenarioTurns<'_> {
    pub(super) async fn run_followup_turn(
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

        match spec {
            24 => {
                let q = harness.mk_query(
                    "retrieval logging reinforcement porque",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                let (out, _) = harness
                    .retrieve(
                        turn,
                        "reinforce top-5 Retrieved",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        false,
                    )
                    .await?;
                for sm in out.items.iter().take(5) {
                    reinforce_pathway(
                        harness.store.as_ref(),
                        &harness.scope,
                        sm.memory.id,
                        PathwayOutcome::Retrieved,
                        None,
                        None,
                        harness.session_id,
                    )
                    .await?;
                }
                println!("    → Reinforced up to 5 surfaced rows as Retrieved");
            }
            25 => {
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.artifact,
                    PathwayOutcome::MissedButNeeded,
                    None,
                    Some(Uuid::new_v4()),
                    harness.session_id,
                )
                .await?;
                println!("Turn {turn} [pathway MissedButNeeded · artifact]");
            }
            26 => {
                let q = harness.mk_query(
                    "rate limits circuit breakers bulkhead stability",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_b],
                    Some("thorough deep dive with tradeoffs"),
                );
                harness
                    .retrieve(
                        turn,
                        "final rich retrieve (goals+patterns+facts)",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            27 => {
                // second correction on SLA fact (no new contradiction row required)
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.sla_relaxed,
                    PathwayOutcome::RetrievedCorrected,
                    Some(InsertSuccessorHint {
                        content: format!(
                            "Clarified: relaxed SLA applies only to dev stacks; prod stays strict. {ctx_token}"
                        ),
                        summary: Some("sla nuance".into()),
                    }),
                    None,
                    harness.session_id,
                )
                .await?;
                println!("Turn {turn} [pathway RetrievedCorrected · sla_relaxed]");
            }
            28 => {
                let q = harness.mk_query(
                    "SLA dev versus prod porque stacks",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a, ids.goal_b],
                    None,
                );
                let mut o = harness.base_opts();
                o.include_non_stable_memories = true;
                harness
                    .retrieve(
                        turn,
                        "after SLA correction · non-stable on",
                        q,
                        o,
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            29 => {
                // Planning envelope: differs from ubiquitous execution-mode turns above.
                let q = harness.mk_query(
                    "phased rollout risks dependencies porque adoption roadmap quarterly",
                    Some("planning"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    Some("bullet risks only"),
                );
                harness
                    .retrieve(
                        turn,
                        "planning mode envelope",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            _ => unreachable!("script index out of range"),
        }
        Ok(())
    }

    pub(super) async fn run_breadth_turn(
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
            30 => {
                let mut o = harness.base_opts();
                o.similarity_candidate_limit = 96;
                o.fallback_candidate_limit = 144;
                o.max_budget_items = 16;
                let q = harness.mk_query(
                    "porque memory indexing similarity breadth postgres vectors",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a, ids.goal_b],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "wide similarity + fallback ceilings",
                        q,
                        o,
                        harness.redis_url.is_some().then_some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            31 => {
                // Temporal: expired tombstone row should stay filtered unless non-stable/expired paths change.
                let q = harness.mk_query(
                    "expired tombstone drill valid_until filtering porque infra",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "lexical tombstone drill (mostly post-filter)",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            32 => {
                let q = harness.mk_query(
                    "future-effective fact rollout anchor valid_from ahead porque",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "future-effective temporal probe",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            33 => {
                harness
                    .store
                    .upsert_goal(
                        &harness.scope,
                        UpsertGoal {
                            id: Some(ids.goal_a),
                            statement:
                                "[scenario v2] Ship Porque retrieval in prod with strict superglue QA gates."
                                    .into(),
                            goal_type: "milestone".into(),
                            status: "active".into(),
                            confidence: 0.93,
                            derived_from: vec![],
                        },
                    )
                    .await?;
                let q = harness.mk_query(
                    "superglue qa gates porque rollout milestone production",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    Some("one paragraph"),
                );
                harness
                    .retrieve(
                        turn,
                        "mid-run upsert_goal · post-goal-edit retrieve (warm goals cache)",
                        q,
                        harness.base_opts(),
                        None,
                        cfg.verbose,
                    )
                    .await?;
            }
            34 => {
                harness
                    .store
                    .upsert_memory_edge(
                        &harness.scope,
                        UpsertMemoryEdge {
                            from_id: ids.vector_fact,
                            to_id: ids.stack_fact,
                            edge_type: MemoryEdgeType::Supports,
                            weight: 0.92,
                        },
                    )
                    .await?;
                let q = harness.mk_query(
                    "embedding row supports Postgres-first stack layering porque retrieval",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_b],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "Supports edge vector_fact→stack_fact · retrieve",
                        q,
                        harness.base_opts(),
                        Some(&[ids.vector_fact, ids.stack_fact][..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            _ => unreachable!("script index out of range"),
        }
        Ok(())
    }
}
