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

mod scenario;
mod scripted_closing;
mod scripted_middle;
mod scripted_opening;
mod spam;
mod stress;
mod turns;
mod vector;
mod world;

pub use scenario::run;
use spam::spam_indexed_batch;
use stress::{
    fake_embedding, print_turn_summary, retrieval_opts_defaults, short_id, stress_hint_selection,
    stress_opts_mix, stress_reinforce_push, SCRIPTED_TURNS,
};
use vector::build_vector_index;
use world::seed_world;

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
