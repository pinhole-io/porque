use super::turns::ScenarioTurns;
use super::*;

impl ScenarioTurns<'_> {
    pub(super) async fn run_baseline_turn(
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
            0 => {
                // Baseline: execution + infra + both goals + Redis hints
                let q = harness.mk_query(
                    "execution mode porque Postgres Redis Qdrant wiring",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a, ids.goal_b],
                    Some("stay concise bullets"),
                );
                harness
                    .retrieve(
                        turn,
                        "baseline retrieve",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            1 => {
                let q = harness.mk_query(
                    "execution mode porque Postgres Redis Qdrant wiring",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a, ids.goal_b],
                    Some("stay concise bullets"),
                );
                let (out, _) = harness
                    .retrieve(
                        turn,
                        "reinforce prep (same query)",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        false,
                    )
                    .await?;
                for sm in out.items.iter().take(3) {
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
                println!("    → Reinforced top-3 as Retrieved");
            }
            2 => {
                // Explicit Detailed: pattern-cluster conflict resolution path
                let q = harness.mk_query(
                    "porque infra design rationale deep dive thorough analysis",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    Some("give a long detailed explanation"),
                );
                harness
                    .retrieve(
                        turn,
                        "explicit Detailed (pattern cluster)",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            3 => {
                let q = harness.mk_query(
                    "porque infra quick status",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    Some("keep it concise and terse"),
                );
                harness
                    .retrieve(
                        turn,
                        "explicit Concise (pattern cluster)",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            4 => {
                // Domain gate: infra facts should drop when asking security-only
                let q = harness.mk_query(
                    "oauth hardening SAML compliance security review",
                    Some("execution"),
                    Some("security"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                harness
                    .retrieve(
                        turn,
                        "domain mismatch (security query)",
                        q,
                        harness.base_opts(),
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            5 => {
                // Goal slice: only goal B in the query envelope
                let q = harness.mk_query(
                    "milestone tracking production readiness porque",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_b],
                    Some("short update"),
                );
                harness
                    .retrieve(
                        turn,
                        "active_goal_ids = goal B only",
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

    pub(super) async fn run_pathway_turn(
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
            6 => {
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.exec_pattern,
                    PathwayOutcome::Ignored,
                    None,
                    None,
                    harness.session_id,
                )
                .await?;
                println!(
                    "Turn {turn} [pathway Ignored · exec_pattern] id={}",
                    short_id(ids.exec_pattern)
                );
            }
            7 => {
                let corr = Uuid::new_v4();
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.vector_fact,
                    PathwayOutcome::MissedButNeeded,
                    None,
                    Some(corr),
                    harness.session_id,
                )
                .await?;
                println!("Turn {turn} [pathway MissedButNeeded · vector_fact] correlation={corr}");
            }
            8 => {
                reinforce_pathway(
                    harness.store.as_ref(),
                    &harness.scope,
                    ids.stack_fact,
                    PathwayOutcome::RetrievedCorrected,
                    Some(InsertSuccessorHint {
                        content: format!(
                            "Updated: timelines use Temporal clusters; Postgres remains authoritative for Porque rows. {ctx_token}",
                        ),
                        summary: Some("user correction mid-session".into()),
                    }),
                    None,
                    harness.session_id,
                )
                .await?;
                println!(
                    "Turn {turn} [pathway RetrievedCorrected · stack_fact] successor tagged with lexical hook",
                );
            }
            9 => {
                let q = harness.mk_query(
                    "Temporal clusters porque Postgres memory correctness",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a, ids.goal_b],
                    Some("short answer"),
                );
                let mut o = harness.base_opts();
                o.include_non_stable_memories = true;
                harness
                    .retrieve(
                        turn,
                        "post-correction · include_non_stable",
                        q,
                        o,
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            10 => {
                let q = harness.mk_query(
                    "Temporal clusters porque Postgres memory correctness",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                let mut o = harness.base_opts();
                o.include_non_stable_memories = false;
                harness
                    .retrieve(
                        turn,
                        "same query · exclude non-stable",
                        q,
                        o,
                        Some(&hint_default[..]),
                        cfg.verbose,
                    )
                    .await?;
            }
            11 => {
                let q = harness.mk_query(
                    "internals restructuring migration notes porque memory",
                    Some("execution"),
                    Some("infra"),
                    &["porque"],
                    &[ids.goal_a],
                    None,
                );
                let mut o = harness.base_opts();
                o.include_non_stable_memories = true;
                harness
                    .retrieve(
                        turn,
                        "surface restructuring row",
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
