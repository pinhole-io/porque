use super::*;

/// Shared inputs for the scripted and stress turns of one scenario run.
#[derive(Clone, Copy)]
pub(super) struct ScenarioTurns<'a> {
    pub(super) harness: &'a Harness,
    pub(super) ids: &'a SeedIds,
    pub(super) cfg: &'a RunConfig,
    pub(super) hint_default: [Uuid; 3],
}

impl ScenarioTurns<'_> {
    pub(super) async fn run_scripted_turn(
        &self,
        spec: usize,
        turn: u32,
    ) -> Result<(), PorqueMemoryError> {
        match spec {
            0..=5 => self.run_baseline_turn(spec, turn).await,
            6..=11 => self.run_pathway_turn(spec, turn).await,
            12..=18 => self.run_budget_turn(spec, turn).await,
            19..=23 => self.run_midrun_turn(spec, turn).await,
            24..=29 => self.run_followup_turn(spec, turn).await,
            30..=34 => self.run_breadth_turn(spec, turn).await,
            _ => unreachable!("script index out of range"),
        }
    }

    pub(super) async fn run_stress_tail(&self, mut turn: u32) -> Result<u32, PorqueMemoryError> {
        let Self {
            harness,
            ids,
            cfg,
            hint_default,
        } = *self;
        let ctx_token = &harness.ctx_token;

        let mut stress_mem_ids: Vec<Uuid> = Vec::new();

        // --- Stress tail: fill remaining turns up to cfg.turns ---
        let mut k = SCRIPTED_TURNS;
        while (turn as usize) < cfg.turns {
            turn += 1;
            k += 1;

            // Push-mode: churn DB + Qdrant periodically
            if cfg.push_limits && k.is_multiple_of(9) {
                spam_indexed_batch(
                    harness,
                    &mut stress_mem_ids,
                    k,
                    if k.is_multiple_of(18) { 12 } else { 4 },
                )
                .await?;
            }

            // Triple retrieve (same outer turn counter) — hammers retrieval_log + caches
            if cfg.push_limits && k.is_multiple_of(17) {
                for sub in 1u32..=3u32 {
                    let stress_seed =
                        format!("extreme_burst{sub}_{k} porque memory saturation {ctx_token}");
                    let q = harness.mk_query(
                        &stress_seed,
                        Some("execution"),
                        Some("infra"),
                        &["porque"],
                        &[ids.goal_a, ids.goal_b],
                        if sub % 2 == 0 {
                            Some("be concise")
                        } else {
                            Some("be detailed and thorough")
                        },
                    );
                    let mut o = harness.base_opts();
                    stress_opts_mix(k + sub as usize, cfg.push_limits, &mut o);
                    let hint_refs = stress_hint_selection(
                        &hint_default[..],
                        &stress_mem_ids,
                        k + sub as usize,
                        cfg.push_limits,
                    );
                    harness
                        .retrieve(
                            turn,
                            &format!("extreme burst {sub}/3"),
                            q,
                            o,
                            (cfg.push_limits && !(k / 17 + sub as usize).is_multiple_of(2))
                                .then_some(hint_refs.as_slice()),
                            cfg.verbose,
                        )
                        .await?;
                }
                continue;
            }

            let stress_seed = format!("stress_rot_{k} porque memory retrieval {ctx_token}");
            let q = harness.mk_query(
                &stress_seed,
                Some("execution"),
                Some("infra"),
                &["porque"],
                &[ids.goal_a],
                if k.is_multiple_of(2) {
                    Some("concise")
                } else {
                    Some("detailed explanation")
                },
            );
            let mut o = harness.base_opts();
            stress_opts_mix(k, cfg.push_limits, &mut o);

            let hint_refs =
                stress_hint_selection(&hint_default[..], &stress_mem_ids, k, cfg.push_limits);

            let (out, _) = harness
                .retrieve(
                    turn,
                    if cfg.push_limits {
                        "stress rotation · heavy knobs"
                    } else {
                        "stress rotation"
                    },
                    q,
                    o,
                    (if cfg.push_limits {
                        !k.is_multiple_of(4)
                    } else {
                        !k.is_multiple_of(5)
                    })
                    .then_some(hint_refs.as_slice()),
                    cfg.verbose,
                )
                .await?;

            if cfg.push_limits {
                stress_reinforce_push(
                    k,
                    &out,
                    ids,
                    &harness.store,
                    &harness.scope,
                    harness.session_id,
                )
                .await?;
            } else if k.is_multiple_of(2) {
                if let Some(first) = out.items.first() {
                    reinforce_pathway(
                        harness.store.as_ref(),
                        &harness.scope,
                        first.memory.id,
                        PathwayOutcome::Retrieved,
                        None,
                        None,
                        harness.session_id,
                    )
                    .await?;
                    println!(
                        "    → stress reinforce Retrieved id={}",
                        short_id(first.memory.id)
                    );
                }
            }
        }
        Ok(turn)
    }
}
