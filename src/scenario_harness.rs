//! Long-running **assistant / agent** exercise over the Porque memory layer — many scripted turns cover
//! retrieval, reinforcement pathways, lexical + vector fusion, Redis hints + warm caches, contradiction
//! resolution, non-stable lifecycle states, temporal filters, profile/goal hydration, pattern conflict
//! clustering, and bounded ranking.
//!
//! ```text
//! export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
//! cargo run --example agent_scenario_demo --features scenario-harness
//! ```
//!
//! Optional:
//!
//! ```text
//! export AGENT_SCENARIO_TURNS=200    # clamp: 24..=250 normal · 24..=500 when PUSH_LIMITS=1 (default 40 / 200)
//! export AGENT_SCENARIO_PUSH_LIMITS=1 # max stress: higher default turns, larger caps, heavier tail
//! export AGENT_SCENARIO_VERBOSE=1
//! export AGENT_SCENARIO_PRINT_MARKDOWN=1 # after each retrieve, print full markdown bundle (`format_retrieval_output_markdown`: goals · profile · ranked · degraded)
//! export REDIS_URL=redis://127.0.0.1/
//! export QDRANT_URL=http://127.0.0.1:6334
//! export QDRANT_COLLECTION=porque_mem_demo   # optional; omit for a fresh per-run collection
//! export QDRANT_DIMS=4
//! ```
//!
//! Each run uses a lexical hook (`agent_ctx_<uuid>`); when `QDRANT_COLLECTION` is unset, Qdrant uses a
//! dedicated **`porque_agent_demo_<hex>`** collection for that run only.
//!
//! The [`run`] entrypoint powers `cargo run --example agent_scenario_demo`
//! (feature `scenario-harness`). Callers can reuse [`ScenarioRunSummary::ctx_token`]
//! for a matching `MemoryRetriever` + superglue turn against the same seeded rows.

use std::env;
use std::sync::Arc;

use chrono::{Duration, Utc};
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;

use crate::memory::reinforcement::reinforce_pathway;
use crate::memory::{
    format_retrieval_output_markdown, MemoryEdgeType, MemoryRetriever, MemoryType, PathwayOutcome,
    RetrievalMarkdownConfig, RetrievalOutput, RetrievalQuery, RetrieveOpts, ScoredMemory,
};
use crate::run_memory_migrations;
use crate::scope::AgentScope;
use crate::storage::traits::{
    ContradictionResolve, HotContextCache, PorqueMemoryStore, UpsertContradictionEntry, UpsertGoal,
    UpsertMemory, UpsertMemoryEdge, WarmPathBlobCache,
};
#[cfg(feature = "qdrant")]
use crate::storage::QdrantMemoryIndex;
use crate::storage::{
    drain_memory_outbox, InsertProfileVersion, InsertSuccessorHint, LocalHotCache,
    LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex, PostgresMemoryStore, RedisHotCache,
    RedisWarmBlobCache,
};
use crate::PorqueMemoryError;

const TURNS_CLAMP_MIN: usize = 24;
const TURNS_CAP_NORMAL: usize = 250;
const TURNS_CAP_PUSH_LIMITS: usize = 500;
const TURNS_DEFAULT_NORMAL: usize = 40;
const TURNS_DEFAULT_PUSH: usize = 200;

/// Lexical hook and session correlation returned after [`run`] so callers can run a matching
/// `MemoryRetriever` + superglue turn against the same seeded rows.
#[derive(Clone, Debug)]
pub struct ScenarioRunSummary {
    pub ctx_token: String,
    pub session_id: Option<Uuid>,
    /// Passed to [`build_vector_index`]: when `QDRANT_COLLECTION` is unset, resolves to the same
    /// ephemeral collection (`porque_agent_demo_{:x}(vector_run_scope)`) as this harness run.
    pub vector_run_scope: Uuid,
    /// Milestone **`goal_a`** id from Turn -1 [`seed_world`]; typical use: [`crate::memory::RetrievalQuery::active_goal_ids`].
    pub seeded_goal_a: Uuid,
    /// Milestone **`goal_b`** id from Turn -1 [`seed_world`].
    pub seeded_goal_b: Uuid,
}

/// [`RetrieveOpts`] matching scripted turns (`agent_scenario/…` warm-cache prefixes).
#[must_use]
pub fn scenario_retrieve_opts(ctx_token: &str) -> RetrieveOpts {
    retrieval_opts_defaults(ctx_token)
}

#[derive(Clone, Debug)]
struct RunConfig {
    turns: usize,
    verbose: bool,
    push_limits: bool,
    /// After each retrieve, emit markdown from [`format_retrieval_output_markdown`].
    print_retrieval_markdown: bool,
}

impl RunConfig {
    fn from_env() -> Self {
        let push_limits = env::var("AGENT_SCENARIO_PUSH_LIMITS")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on" | "extreme"))
            .unwrap_or(false);
        let cap = if push_limits {
            TURNS_CAP_PUSH_LIMITS
        } else {
            TURNS_CAP_NORMAL
        };
        let default_turns = if push_limits {
            TURNS_DEFAULT_PUSH
        } else {
            TURNS_DEFAULT_NORMAL
        };
        let turns = env::var("AGENT_SCENARIO_TURNS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_turns)
            .clamp(TURNS_CLAMP_MIN, cap);
        let verbose = env::var("AGENT_SCENARIO_VERBOSE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let print_retrieval_markdown = env::var("AGENT_SCENARIO_PRINT_MARKDOWN")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
            .unwrap_or(false);
        Self {
            turns,
            verbose,
            push_limits,
            print_retrieval_markdown,
        }
    }
}

/// Stable ids produced during seeding (Turn -1).
#[derive(Clone, Debug)]
struct SeedIds {
    goal_a: Uuid,
    goal_b: Uuid,
    stack_fact: Uuid,
    prior_interaction: Uuid,
    exec_pattern: Uuid,
    alt_pattern: Uuid,
    vector_fact: Uuid,
    artifact: Uuid,
    sla_strict: Uuid,
    sla_relaxed: Uuid,
    restructuring: Uuid,
    expired_fact: Uuid,
    future_fact: Uuid,
    contradiction_id: Uuid,
}

#[derive(Clone)]
struct Harness {
    scope: AgentScope,
    store: Arc<PostgresMemoryStore>,
    vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
    hints: Arc<dyn HotContextCache + Send + Sync>,
    warm: Arc<dyn WarmPathBlobCache + Send + Sync>,
    ctx_token: String,
    redis_url: Option<String>,
    dims: usize,
    session_id: Option<Uuid>,
    redis_hint_key: String,
    print_retrieval_markdown: bool,
}

impl Harness {
    fn retriever(&self) -> MemoryRetriever {
        MemoryRetriever::with_warm(
            self.store.clone(),
            self.vector.clone(),
            self.hints.clone(),
            self.warm.clone(),
        )
    }

    fn base_opts(&self) -> RetrieveOpts {
        retrieval_opts_defaults(&self.ctx_token)
    }

    async fn set_redis_hints(&self, ids: &[Uuid], ttl: u64) -> Result<(), PorqueMemoryError> {
        if self.redis_url.is_some() {
            self.hints
                .set_hint_ids(&self.redis_hint_key, ids, ttl)
                .await?;
        }
        Ok(())
    }

    fn mk_query(
        &self,
        embed_seed: &str,
        mode: Option<&str>,
        domain: Option<&str>,
        projects: &[&str],
        goal_ids: &[Uuid],
        instruction: Option<&str>,
    ) -> RetrievalQuery {
        let ps: Vec<String> = projects.iter().map(|s| (*s).to_string()).collect();
        RetrievalQuery {
            query_vector: fake_embedding(embed_seed, self.dims),
            embedding_source_text: format!("{embed_seed} {}", self.ctx_token),
            temporal_anchor: Utc::now(),
            mode: mode.map(String::from),
            topic_domain: domain.map(String::from),
            active_projects: ps,
            active_goal_ids: goal_ids.to_vec(),
            explicit_instruction: instruction.map(String::from),
            pattern_conflict_delta_threshold: 0.08,
        }
    }

    async fn retrieve(
        &self,
        turn_no: u32,
        label: &str,
        q: RetrievalQuery,
        mut opts: RetrieveOpts,
        hint_ids: Option<&[Uuid]>,
        verbose: bool,
    ) -> Result<(RetrievalOutput, usize), PorqueMemoryError> {
        if let Some(ids) = hint_ids.filter(|_| self.redis_url.is_some()) {
            self.set_redis_hints(ids, opts.warm_cache_ttl_secs).await?;
            opts.redis_hint_key = Some(self.redis_hint_key.clone());
        } else {
            opts.redis_hint_key = None;
        }

        let retriever = self.retriever();
        let (out, logs) = retriever
            .retrieve(&self.scope, &q, Uuid::new_v4(), self.session_id, opts)
            .await?;

        println!(
            "Turn {turn_no:>2} [{label}] bundle={} · log_rows={} · degraded={:?}",
            out.items.len(),
            logs.len(),
            out.degraded
        );

        if self.print_retrieval_markdown {
            let md_cfg = RetrievalMarkdownConfig {
                section_heading: "### Porque memory (retrieved · scenario harness)",
                ..RetrievalMarkdownConfig::default()
            };
            println!(
                "──────── Turn {turn_no} [{}] retrieval markdown bundle ────────",
                label
            );
            print!("{}", format_retrieval_output_markdown(&out, &md_cfg));
            println!("──────── end turn {turn_no} retrieval markdown ────────\n",);
        }

        if verbose {
            print_turn_summary(&format!("Turn {turn_no} detail"), &out.items, logs.len());
        }
        Ok((out, logs.len()))
    }
}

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
        store: store.clone(),
        vector,
        hints,
        warm,
        ctx_token: ctx_token.clone(),
        redis_url: redis_url.clone(),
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
    let hint_default = [ids.prior_interaction, ids.stack_fact, ids.vector_fact];

    // --- Fixed script (comprehensive conditions) ---
    for spec in 0..cfg.turns.min(SCRIPTED_TURNS) {
        turn += 1;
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
    }

    let mut stress_mem_ids: Vec<Uuid> = Vec::new();

    // --- Stress tail: fill remaining turns up to cfg.turns ---
    let mut k = SCRIPTED_TURNS;
    while (turn as usize) < cfg.turns {
        turn += 1;
        k += 1;

        // Push-mode: churn DB + Qdrant periodically
        if cfg.push_limits && k.is_multiple_of(9) {
            spam_indexed_batch(
                &harness,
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
                &ids,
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

fn stress_hint_selection(base: &[Uuid], stress_pool: &[Uuid], k: usize, push: bool) -> Vec<Uuid> {
    let mut v = base.to_vec();
    if push && !stress_pool.is_empty() && k.is_multiple_of(6) {
        for id in stress_pool.iter().take(40).copied() {
            v.push(id);
        }
        v.sort();
        v.dedup();
        if v.len() > 64 {
            v.truncate(64);
        }
    }
    v
}

fn stress_opts_mix(k: usize, push: bool, o: &mut RetrieveOpts) {
    if push {
        o.similarity_candidate_limit = match k % 5 {
            0 | 4 => 128,
            _ => 16,
        };
        o.fallback_candidate_limit = if k % 5 == 2 { 512 } else { 96 };
        o.max_budget_items = (2 + (k % 23)).clamp(1, 32);
        o.minimum_loaded_before_fallback = match k % 11 {
            0 | 1 => 2,
            2 | 3 => 32,
            _ => 14,
        };
        if k.is_multiple_of(8) {
            o.max_goal_items = 0;
            o.include_latest_profile = false;
        } else if k % 8 == 1 {
            o.max_goal_items = 8;
            o.include_latest_profile = true;
        }
        o.include_non_stable_memories = k.is_multiple_of(2);
        return;
    }
    if k.is_multiple_of(3) {
        o.include_non_stable_memories = true;
    }
    if k.is_multiple_of(4) {
        o.max_budget_items = 6;
    }
}

async fn spam_indexed_batch(
    harness: &Harness,
    stress_ids: &mut Vec<Uuid>,
    batch_tag: usize,
    count: usize,
) -> Result<(), PorqueMemoryError> {
    for i in 0..count {
        let seed = format!(
            "spam_{batch_tag}_{i}_porque_throughput_noise {}",
            harness.ctx_token
        );
        let emb = fake_embedding(&seed, harness.dims);
        let emb64: Vec<f64> = emb.iter().map(|x| f64::from(*x)).collect();
        let id = harness
            .store
            .upsert_memory(
                &harness.scope,
                UpsertMemory {
                    id: None,
                    content: format!(
                        "Stress noise fact {} throughput batch snapshot {seed}.",
                        harness.ctx_token
                    ),
                    summary: Some("spam".into()),
                    memory_type: MemoryType::Fact,
                    valid_from: Some(Utc::now()),
                    valid_until: None,
                    confidence: 0.82,
                    importance: (0.4_f32 + ((i % 7) as f32) * 0.06).clamp(0.0, 1.0),
                    applies_when: None,
                    projects: vec!["porque".into()],
                    domain: Some("infra".into()),
                    supersedes_id: None,
                    source_turn_id: None,
                    state: if i % 11 == 0 {
                        "restructuring".into()
                    } else {
                        "stable".into()
                    },
                    qdrant_payload: json!({ "embedding": emb64 }),
                    enqueue_index: true,
                },
            )
            .await?;
        stress_ids.push(id);
        const POOL_CAP: usize = 384;
        if stress_ids.len() > POOL_CAP {
            let drop_n = stress_ids.len() - POOL_CAP;
            stress_ids.drain(0..drop_n);
        }
    }
    drain_memory_outbox(harness.store.as_ref(), harness.vector.as_ref(), 256).await?;
    println!(
        "    ⊗ spam indexed batch tag={batch_tag} +{} rows · pool≈{}",
        count,
        stress_ids.len(),
    );
    Ok(())
}

async fn stress_reinforce_push(
    k: usize,
    out: &RetrievalOutput,
    ids: &SeedIds,
    store: &PostgresMemoryStore,
    scope: &AgentScope,
    sid: Option<Uuid>,
) -> Result<(), PorqueMemoryError> {
    match k % 11 {
        0 | 2 | 5 => {
            let n = out.items.len().max(1);
            if let Some(sm) = out.items.get(k % n) {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Retrieved,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Retrieved id={} (rank_ix {})",
                    short_id(sm.memory.id),
                    k % n,
                );
            }
        }
        3 | 7 => {
            let target = if k.is_multiple_of(2) {
                ids.alt_pattern
            } else {
                ids.exec_pattern
            };
            reinforce_pathway(
                store,
                scope,
                target,
                PathwayOutcome::Ignored,
                None,
                None,
                sid,
            )
            .await?;
            println!("    → push stress Ignored pattern id={}", short_id(target));
        }
        4 => {
            reinforce_pathway(
                store,
                scope,
                ids.artifact,
                PathwayOutcome::MissedButNeeded,
                None,
                Some(Uuid::new_v4()),
                sid,
            )
            .await?;
            println!(
                "    → push stress Missed artifact id={}",
                short_id(ids.artifact)
            );
        }
        10 => {
            if let Some(sm) = out.items.first() {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Ignored,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Ignored top-ranked id={}",
                    short_id(sm.memory.id)
                );
            }
        }
        _ => {
            let n = out.items.len().max(1);
            if let Some(sm) = out.items.get((k / 2) % n) {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Retrieved,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Retrieved fallback id={}",
                    short_id(sm.memory.id)
                );
            }
        }
    }
    Ok(())
}

const SCRIPTED_TURNS: usize = 35;

async fn seed_world(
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

fn retrieval_opts_defaults(lexical_scope: &str) -> RetrieveOpts {
    RetrieveOpts {
        redis_hint_key: None,
        redis_hints_degraded_ok: true,
        lexical_fallback_snippet: Some(lexical_scope.into()),
        similarity_candidate_limit: 32,
        fallback_candidate_limit: 48,
        minimum_loaded_before_fallback: 6,
        max_budget_items: 12,
        include_latest_profile: true,
        max_goal_items: 4,
        include_non_stable_memories: false,
        profile_cache_key: Some(format!("agent_scenario/profile:{lexical_scope}")),
        goals_cache_key: Some(format!("agent_scenario/goals:{lexical_scope}")),
        warm_cache_ttl_secs: 180,
    }
}

fn print_turn_summary(title: &str, items: &[ScoredMemory], log_count: usize) {
    println!(
        "{title}: {} item(s) in ranked bundle · {} retrieval_log row(s) for this retrieve()",
        items.len(),
        log_count,
    );

    const CLIP_CHARS: usize = 180;
    println!(
        "Detail · prompt-shaped lines (trimmed ~{CLIP_CHARS} chars; run hook kept when present):"
    );
    for (i, sm) in items.iter().enumerate().take(8) {
        let body = format!(
            "{} {}",
            sm.memory.summary.clone().unwrap_or_default(),
            sm.memory.content,
        )
        .replace('\n', " ");
        let clip = clip_prompt_line(&body, CLIP_CHARS);
        println!(
            "  {:>2}. [{}] relevance={:.2} id={} {}",
            i + 1,
            variant_label(&sm.memory.memory_type),
            sm.relevance,
            short_id(sm.memory.id),
            clip
        );
    }
}

fn variant_label(mt: &MemoryType) -> &'static str {
    match mt {
        MemoryType::Fact => "Fact",
        MemoryType::Interaction => "Interaction",
        MemoryType::Pattern => "Pattern",
        MemoryType::Artifact => "Artifact",
    }
}

fn short_id(u: Uuid) -> String {
    let s = u.to_string();
    s.chars().take(8).collect()
}

fn clip_prompt_line(s: &str, max_len: usize) -> String {
    let n = s.chars().count();
    if n <= max_len {
        return s.to_string();
    }

    const HOOK_NEEDLE: &str = "agent_ctx_";
    if let Some(ix) = s.find(HOOK_NEEDLE) {
        let hook_start = ix;
        let tail: String = s[hook_start..].chars().take(96).collect();
        let tail_n = tail.chars().count();
        let sep = 1usize;
        let head_budget = max_len.saturating_sub(tail_n).saturating_sub(sep);
        if head_budget >= 24 {
            let head = truncate_head_word_aware(&s[..hook_start], head_budget);
            return format!("{head}…{tail}");
        }
    }

    let budget = max_len.saturating_sub(1);
    if budget == 0 {
        return "…".into();
    }
    let mut prefix: Vec<char> = s.chars().take(budget).collect();
    if let Some(sp) = prefix.iter().rposition(|c| c.is_whitespace()) {
        let min_kept = (budget * 2).saturating_div(3);
        if sp >= min_kept {
            prefix.truncate(sp);
        }
    }
    format!("{}…", prefix.into_iter().collect::<String>())
}

fn truncate_head_word_aware(s: &str, max_len: usize) -> String {
    let cs: Vec<char> = s.chars().collect();
    if cs.len() <= max_len {
        return cs.into_iter().collect();
    }
    let mut prefix: Vec<char> = cs.iter().take(max_len).copied().collect();
    if let Some(sp) = prefix.iter().rposition(|c| c.is_whitespace()) {
        let min_kept = (max_len * 2).saturating_div(3);
        if sp >= min_kept {
            prefix.truncate(sp);
        }
    }
    prefix.into_iter().collect()
}

fn fake_embedding(seed: &str, dims: usize) -> Vec<f32> {
    let b = seed.as_bytes();
    (0..dims)
        .map(|i| {
            let v = if b.is_empty() { 0_u8 } else { b[i % b.len()] };
            (v as f32 / 260.0) + ((i % 7) as f32 * 0.02)
        })
        .collect()
}

async fn build_vector_index(
    run_scope: Uuid,
) -> Result<Arc<dyn MemoryVectorIndex + Send + Sync>, PorqueMemoryError> {
    #[cfg(feature = "qdrant")]
    {
        if let Ok(url) = std::env::var("QDRANT_URL").map(|s| s.trim().to_owned()) {
            if !url.is_empty() {
                let collection = std::env::var("QDRANT_COLLECTION")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("porque_agent_demo_{:x}", run_scope.as_u128()));
                let dims: usize = std::env::var("QDRANT_DIMS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4);

                println!(
                    "Connecting QDRANT_URL={} QDRANT_COLLECTION={}",
                    url.trim(),
                    collection
                );
                let api_key = std::env::var("QDRANT_API_KEY")
                    .ok()
                    .filter(|k| !k.is_empty());

                let idx =
                    QdrantMemoryIndex::connect(url.trim(), api_key.as_deref(), collection, dims)
                        .await?;
                idx.ensure_collection().await?;
                return Ok(Arc::new(idx));
            }
        }
    }

    let _ = run_scope;

    Ok(Arc::new(NoopVectorIndex::new(
        std::env::var("QDRANT_DIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4),
    )))
}
