//! Context-aware retrieval, pattern conflict narrowing, deterministic budget ranking.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::memory::{
    bucket_priority, sort_goals_by_query_order, ContradictionRecord, GoalRecord, MemoryRecord,
    MemoryState, MemoryType, RetrievalLogEntry, RetrievalQuery, ScoredMemory, UserProfileVersion,
};
use crate::storage::{
    HotContextCache, MemoryVectorIndex, PorqueMemoryStore, PostgresMemoryStore, WarmPathBlobCache,
};
use crate::PorqueMemoryError;

/// Serialized shape for `[RetrieveOpts::goals_cache_key]` warm-cache entries (`goals` only).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct GoalsCacheEnvelope {
    pub goals: Vec<GoalRecord>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RetrievalDegraded {
    None,
    VectorError { detail: String },
}

#[derive(Debug, Clone)]
pub struct RetrievalOutput {
    pub items: Vec<ScoredMemory>,
    /// Consolidated snapshot for prompt shaping; absent when disabled or unset in DB.
    pub profile_snapshot: Option<UserProfileVersion>,
    /// Active goals in `RetrievalQuery::active_goal_ids` order (capped).
    pub active_goals: Vec<GoalRecord>,
    pub degraded: RetrievalDegraded,
}

#[derive(Clone, Debug)]
pub struct RetrieveOpts {
    pub redis_hint_key: Option<String>,
    /// When true, Redis hint errors are treated as no hints (retrieval continues).
    pub redis_hints_degraded_ok: bool,
    pub lexical_fallback_snippet: Option<String>,
    pub similarity_candidate_limit: usize,
    pub fallback_candidate_limit: i64,
    pub minimum_loaded_before_fallback: usize,
    pub max_budget_items: usize,
    pub include_latest_profile: bool,
    /// Max active goals returned (after filter + sort). Use 0 to omit goals.
    pub max_goal_items: usize,
    /// Include `contested` / `restructuring` memories in the ranking path. Defaults to excluding them.
    pub include_non_stable_memories: bool,
    /// Optional warm-cache key (`WarmPathBlobCache`) for serialized [`UserProfileVersion`] JSON blobs.
    pub profile_cache_key: Option<String>,
    /// Optional warm-cache key for `[GoalsCacheEnvelope]` JSON blobs (goals retained + sorted server-side).
    pub goals_cache_key: Option<String>,
    /// TTL (seconds) for warm-cache writes; Redis honors it; [`crate::storage::LocalWarmBlobCache`] ignores TTL.
    pub warm_cache_ttl_secs: u64,
}

impl Default for RetrieveOpts {
    fn default() -> Self {
        Self {
            redis_hint_key: None,
            redis_hints_degraded_ok: false,
            lexical_fallback_snippet: None,
            similarity_candidate_limit: 64,
            fallback_candidate_limit: 256,
            minimum_loaded_before_fallback: 8,
            max_budget_items: 16,
            include_latest_profile: true,
            max_goal_items: 8,
            include_non_stable_memories: false,
            profile_cache_key: None,
            goals_cache_key: None,
            warm_cache_ttl_secs: 300,
        }
    }
}

/// Voice hint resolved from explicit user instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplicitVoice {
    Concise,
    Detailed,
}

#[derive(Clone)]
pub struct MemoryRetriever {
    pub store: Arc<PostgresMemoryStore>,
    pub vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
    pub hints: Arc<dyn HotContextCache + Send + Sync>,
    pub warm: Option<Arc<dyn WarmPathBlobCache + Send + Sync>>,
    #[cfg(feature = "server")]
    pub system_one: Option<crate::llm::SystemOneClient>,
}

impl MemoryRetriever {
    pub fn new(
        store: Arc<PostgresMemoryStore>,
        vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
        hints: Arc<dyn HotContextCache + Send + Sync>,
    ) -> Self {
        Self {
            store,
            vector,
            hints,
            warm: None,
            #[cfg(feature = "server")]
            system_one: None,
        }
    }

    #[cfg(feature = "server")]
    #[must_use]
    pub fn with_system_one(mut self, system_one: Option<crate::llm::SystemOneClient>) -> Self {
        self.system_one = system_one;
        self
    }

    pub fn with_warm(
        store: Arc<PostgresMemoryStore>,
        vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
        hints: Arc<dyn HotContextCache + Send + Sync>,
        warm: Arc<dyn WarmPathBlobCache + Send + Sync>,
    ) -> Self {
        Self {
            store,
            vector,
            hints,
            warm: Some(warm),
            #[cfg(feature = "server")]
            system_one: None,
        }
    }

    pub async fn retrieve(
        &self,
        query: &RetrievalQuery,
        retrieval_query_id: Uuid,
        session_id: Option<Uuid>,
        opts: RetrieveOpts,
    ) -> Result<(RetrievalOutput, Vec<RetrievalLogEntry>), PorqueMemoryError> {
        let profile_snapshot = if opts.include_latest_profile {
            Self::resolve_profile_snapshot(self.store.clone(), self.warm.clone(), &opts).await?
        } else {
            None
        };

        let active_goals =
            Self::resolve_active_goals_cached(self.store.clone(), self.warm.clone(), query, &opts)
                .await?;

        let mut degraded = RetrievalDegraded::None;
        let mut sim = HashMap::<Uuid, f32>::new();
        let mut ordered = Vec::<Uuid>::new();

        if self.vector.is_real_index() {
            match self
                .vector
                .search_similar(&query.query_vector, opts.similarity_candidate_limit)
                .await
            {
                Ok(ids) => {
                    for (rank, id) in ids.into_iter().enumerate() {
                        sim.insert(id, decay_from_rank(rank));
                        ordered.push(id);
                    }
                }
                Err(e) => {
                    degraded = RetrievalDegraded::VectorError {
                        detail: format!("{e:?}"),
                    };
                }
            }
        }

        if let Some(k) = &opts.redis_hint_key {
            let hinted: Vec<Uuid> = if opts.redis_hints_degraded_ok {
                match self.hints.get_hint_ids(k).await {
                    Ok(v) => v.unwrap_or_default(),
                    Err(_) => vec![],
                }
            } else {
                self.hints.get_hint_ids(k).await?.unwrap_or_default()
            };
            for h in hinted.into_iter() {
                if !ordered.contains(&h) {
                    ordered.push(h);
                }
                sim.entry(h).or_insert(0.55_f32);
            }
        }

        let mut uniq = Vec::<Uuid>::new();
        let mut seen = HashSet::new();
        for id in ordered.iter().copied() {
            if seen.insert(id) {
                uniq.push(id);
            }
        }

        let mut memories = self.store.fetch_memories(&uniq).await?;

        if memories.len() < opts.minimum_loaded_before_fallback {
            if let Some(s) = &opts.lexical_fallback_snippet {
                if s.trim().len() >= 3 {
                    let fb = self
                        .store
                        .fallback_candidates(
                            query.temporal_anchor,
                            Some(s.trim()),
                            opts.fallback_candidate_limit,
                        )
                        .await?;
                    for m in fb {
                        let mid = m.id;
                        if seen.insert(mid) {
                            uniq.push(mid);
                            memories.push(m);
                            sim.entry(mid).or_insert(0.4_f32);
                        }
                    }
                }
            }
        }

        memories.sort_by_key(|m| m.id);

        let mem_ids: Vec<Uuid> = memories.iter().map(|m| m.id).collect();
        let superseded: HashSet<Uuid> = if mem_ids.is_empty() {
            HashSet::new()
        } else {
            self.store
                .superseded_targets_among_ids(&mem_ids)
                .await?
                .into_iter()
                .collect()
        };

        let vocal = self.explicit_voice(query).await;

        let applies_overrides = self.pattern_applies_overrides(query, &memories).await;

        let (filtered_scored, mut logs) = filter_and_precursor_logs(
            query,
            &memories,
            &sim,
            vocal,
            retrieval_query_id,
            session_id,
            &superseded,
            !opts.include_non_stable_memories,
            &applies_overrides,
        )?;

        let cluster_winners = self
            .pattern_cluster_system_one_winners(query, &filtered_scored, &applies_overrides)
            .await;

        let merged = reconcile_pattern_preferences_inner(
            query,
            vocal,
            filtered_scored,
            retrieval_query_id,
            session_id,
            &mut logs,
            &applies_overrides,
            &cluster_winners,
        )?;

        let contradiction_ids: Vec<Uuid> = merged.iter().map(|s| s.memory.id).collect();
        let active_contradictions = self
            .store
            .fetch_active_contradictions_touching_any(&contradiction_ids)
            .await?;

        let system_one_winners = self
            .contradiction_system_one_winners(query, &merged, &active_contradictions)
            .await;

        let merged = apply_contradiction_resolution(
            merged,
            &active_contradictions,
            retrieval_query_id,
            session_id,
            &mut logs,
            &system_one_winners,
        );

        let merged = self.rerank_with_system_one(query, merged).await;
        let budgeted = prioritize_within_budget(&merged, opts.max_budget_items);

        for sel in budgeted.iter() {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(sel.memory.id),
                action: "selected".into(),
                scores_json: serde_json::json!({
                     "similarity": sel.similarity,
                     "relevance": sel.relevance,
                }),
            });
        }

        self.store.append_retrieval_logs(&logs).await?;

        Ok((
            RetrievalOutput {
                items: budgeted.clone(),
                profile_snapshot,
                active_goals,
                degraded,
            },
            logs.clone(),
        ))
    }

    async fn pattern_applies_overrides(
        &self,
        query: &RetrievalQuery,
        memories: &[MemoryRecord],
    ) -> HashMap<Uuid, f32> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_pattern_applies(system_one, query, memories).await;
        }
        let _ = (query, memories);
        HashMap::new()
    }

    async fn explicit_voice(&self, query: &RetrievalQuery) -> Option<ExplicitVoice> {
        let heuristic = derive_explicit_voice(query);
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            if let Some(voice) = judge_explicit_voice(system_one, query).await {
                return Some(voice);
            }
        }
        heuristic
    }

    async fn pattern_cluster_system_one_winners(
        &self,
        query: &RetrievalQuery,
        ranked: &[ScoredMemory],
        applies_overrides: &HashMap<Uuid, f32>,
    ) -> HashMap<String, Uuid> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_pattern_clusters(system_one, query, ranked, applies_overrides).await;
        }
        let _ = (query, ranked, applies_overrides);
        HashMap::new()
    }

    async fn rerank_with_system_one(
        &self,
        query: &RetrievalQuery,
        items: Vec<ScoredMemory>,
    ) -> Vec<ScoredMemory> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return rerank_memories_system_one(system_one, query, items).await;
        }
        let _ = query;
        items
    }

    async fn contradiction_system_one_winners(
        &self,
        query: &RetrievalQuery,
        scored: &[ScoredMemory],
        contradictions: &[ContradictionRecord],
    ) -> HashMap<Uuid, Uuid> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_contradiction_winners(system_one, query, scored, contradictions).await;
        }
        let _ = (query, scored, contradictions);
        HashMap::new()
    }

    async fn resolve_profile_snapshot(
        store: Arc<PostgresMemoryStore>,
        warm: Option<Arc<dyn WarmPathBlobCache + Send + Sync>>,
        opts: &RetrieveOpts,
    ) -> Result<Option<UserProfileVersion>, PorqueMemoryError> {
        match (&warm, &opts.profile_cache_key) {
            (Some(cache), Some(key)) => {
                if let Some(v) = cache.get_json(key).await? {
                    if let Ok(p) = serde_json::from_value::<UserProfileVersion>(v.clone()) {
                        return Ok(Some(p));
                    }
                }
                let db = store.fetch_latest_profile().await?;
                if let Some(ref profile) = db {
                    let json = serde_json::to_value(profile).map_err(|e| {
                        PorqueMemoryError::InvalidState(format!("profile serde: {e}"))
                    })?;
                    cache
                        .set_json(key.as_str(), json, opts.warm_cache_ttl_secs)
                        .await?;
                }
                Ok(db)
            }
            _ => store.fetch_latest_profile().await,
        }
    }

    async fn resolve_active_goals_cached(
        store: Arc<PostgresMemoryStore>,
        warm: Option<Arc<dyn WarmPathBlobCache + Send + Sync>>,
        query: &RetrievalQuery,
        opts: &RetrieveOpts,
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if query.active_goal_ids.is_empty() || opts.max_goal_items == 0 {
            return Ok(Vec::new());
        }
        match (&warm, &opts.goals_cache_key) {
            (Some(cache), Some(key)) => {
                if let Some(raw) = cache.get_json(key).await? {
                    if let Ok(env) = serde_json::from_value::<GoalsCacheEnvelope>(raw.clone()) {
                        let g = finalize_cached_goals(env.goals, query, opts.max_goal_items);
                        return Ok(g);
                    }
                }
                let mut g = store
                    .fetch_active_goals_by_ids(&query.active_goal_ids)
                    .await?;
                g = sort_goals_by_query_order(g, &query.active_goal_ids);
                g.truncate(opts.max_goal_items);
                let env =
                    serde_json::to_value(GoalsCacheEnvelope { goals: g.clone() }).map_err(|e| {
                        PorqueMemoryError::InvalidState(format!("goals cache serde: {e}"))
                    })?;
                cache
                    .set_json(key.as_str(), env, opts.warm_cache_ttl_secs)
                    .await?;
                Ok(g)
            }
            _ => {
                let mut g = store
                    .fetch_active_goals_by_ids(&query.active_goal_ids)
                    .await?;
                g = sort_goals_by_query_order(g, &query.active_goal_ids);
                g.truncate(opts.max_goal_items);
                Ok(g)
            }
        }
    }
}

fn finalize_cached_goals(
    mut goals: Vec<GoalRecord>,
    query: &RetrievalQuery,
    max_items: usize,
) -> Vec<GoalRecord> {
    goals.retain(|g| query.active_goal_ids.contains(&g.id));
    goals = sort_goals_by_query_order(goals, &query.active_goal_ids);
    goals.truncate(max_items);
    goals
}

fn contradiction_total_cmp_f32(x: f32, y: f32) -> std::cmp::Ordering {
    x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
}

fn memory_state_contradiction_rank(s: MemoryState) -> u8 {
    match s {
        MemoryState::Stable => 2,
        MemoryState::Contested => 1,
        MemoryState::Restructuring => 0,
    }
}

/// Deterministic winner between two scored candidates for an active contradiction pair.
pub fn pick_contradiction_winner_pair<'a>(
    a: &'a ScoredMemory,
    b: &'a ScoredMemory,
) -> (&'a ScoredMemory, &'a ScoredMemory) {
    use std::cmp::Ordering;
    match contradiction_total_cmp_f32(a.relevance, b.relevance) {
        Ordering::Greater => (a, b),
        Ordering::Less => (b, a),
        Ordering::Equal => match contradiction_total_cmp_f32(a.similarity, b.similarity) {
            Ordering::Greater => (a, b),
            Ordering::Less => (b, a),
            Ordering::Equal => {
                match memory_state_contradiction_rank(a.memory.state)
                    .cmp(&memory_state_contradiction_rank(b.memory.state))
                {
                    Ordering::Greater => (a, b),
                    Ordering::Less => (b, a),
                    Ordering::Equal => match a.memory.updated_at.cmp(&b.memory.updated_at) {
                        Ordering::Greater => (a, b),
                        Ordering::Less => (b, a),
                        Ordering::Equal => {
                            if a.memory.id >= b.memory.id {
                                (a, b)
                            } else {
                                (b, a)
                            }
                        }
                    },
                }
            }
        },
    }
}

/// Drop the losing side for each active contradiction when both memories are still present;
/// log single-sided tension when only one side remains.
pub fn apply_active_contradiction_resolution(
    scored: Vec<ScoredMemory>,
    contradictions: &[ContradictionRecord],
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
) -> Vec<ScoredMemory> {
    apply_contradiction_resolution(
        scored,
        contradictions,
        retrieval_query_id,
        session_id,
        logs,
        &HashMap::new(),
    )
}

/// `system_one_winners` maps contradiction id → winning memory id. Missing keys use
/// [`pick_contradiction_winner_pair`].
#[allow(clippy::too_many_arguments)]
fn apply_contradiction_resolution(
    mut scored: Vec<ScoredMemory>,
    contradictions: &[ContradictionRecord],
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
    system_one_winners: &HashMap<Uuid, Uuid>,
) -> Vec<ScoredMemory> {
    let mut c_sorted = contradictions.to_vec();
    c_sorted.sort_by_key(|c| c.id);

    for c in c_sorted {
        let has_a = scored.iter().any(|s| s.memory.id == c.memory_a_id);
        let has_b = scored.iter().any(|s| s.memory.id == c.memory_b_id);
        match (has_a, has_b) {
            (true, true) => {
                let a = scored
                    .iter()
                    .find(|s| s.memory.id == c.memory_a_id)
                    .expect("memory_a in list");
                let b = scored
                    .iter()
                    .find(|s| s.memory.id == c.memory_b_id)
                    .expect("memory_b in list");
                let (winner_id, loser_id, source) = match system_one_winners.get(&c.id).copied() {
                    Some(id) if id == a.memory.id => (a.memory.id, b.memory.id, "system_one"),
                    Some(id) if id == b.memory.id => (b.memory.id, a.memory.id, "system_one"),
                    _ => {
                        let (winner, loser) = pick_contradiction_winner_pair(a, b);
                        (winner.memory.id, loser.memory.id, "relevance")
                    }
                };
                scored.retain(|s| s.memory.id != loser_id);
                logs.push(RetrievalLogEntry {
                    retrieval_query_id,
                    session_id,
                    memory_id: Some(loser_id),
                    action: "filtered_active_contradiction".into(),
                    scores_json: serde_json::json!({
                        "contradiction_id": c.id,
                        "winner_memory_id": winner_id,
                        "loser_memory_id": loser_id,
                        "domain": c.domain,
                        "source": source,
                    }),
                });
            }
            (true, false) | (false, true) => {
                let present_id = if has_a { c.memory_a_id } else { c.memory_b_id };
                let absent_id = if has_a { c.memory_b_id } else { c.memory_a_id };
                logs.push(RetrievalLogEntry {
                    retrieval_query_id,
                    session_id,
                    memory_id: Some(present_id),
                    action: "contradiction_tension_single_side".into(),
                    scores_json: serde_json::json!({
                        "contradiction_id": c.id,
                        "present_memory_id": present_id,
                        "absent_partner_id": absent_id,
                        "domain": c.domain,
                    }),
                });
            }
            (false, false) => {}
        }
    }
    scored.sort_by(|a, b| a.memory.id.cmp(&b.memory.id));
    scored
}

fn memory_line(memory: &MemoryRecord) -> String {
    let summary = memory
        .summary
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(memory.content.as_str());
    #[cfg(feature = "server")]
    {
        crate::llm::clip_state(summary, 160)
    }
    #[cfg(not(feature = "server"))]
    {
        summary.chars().take(160).collect()
    }
}

#[cfg(feature = "server")]
async fn judge_pattern_applies(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    memories: &[MemoryRecord],
) -> HashMap<Uuid, f32> {
    use superglue::systemone::{Noul, Questions, SystemOneRequest};

    let patterns: Vec<&MemoryRecord> = memories
        .iter()
        .filter(|m| matches!(m.memory_type, MemoryType::Pattern) && m.applies_when.is_some())
        .collect();
    if patterns.is_empty() {
        return HashMap::new();
    }

    let mut questions = Questions::new();
    let mut pattern_json = Vec::new();
    for memory in &patterns {
        let key = format!("pattern:{}", memory.id);
        questions.insert(
            key,
            Noul::new("Does this stored pattern apply to the current turn?").criteria(
                "The turn matches the pattern's modes, topics, projects, or domain.",
                "The turn is outside the pattern's applies_when context.",
            ),
        );
        pattern_json.push(serde_json::json!({
            "id": memory.id,
            "summary": memory_line(memory),
            "applies_when": memory.applies_when,
        }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "projects": query.active_projects,
        "explicit_instruction": query.explicit_instruction.as_deref().map(|s| crate::llm::clip_state(s, 160)),
        "patterns": pattern_json,
    });
    tracing::info!(
        model = %system_one.model(),
        patterns = patterns.len(),
        "retrieval: pattern applies started"
    );
    let request = SystemOneRequest::new(state, questions).with_model(system_one.model());
    let Some(response) = system_one.evaluate(request).await else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for memory in patterns {
        let key = format!("pattern:{}", memory.id);
        if let Some(noul) = response.answer(&key).and_then(|a| a.noul()) {
            out.insert(memory.id, noul as f32);
        }
    }
    tracing::info!(scored = out.len(), "retrieval: pattern applies finished");
    out
}

#[cfg(feature = "server")]
async fn judge_contradiction_winners(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    scored: &[ScoredMemory],
    contradictions: &[ContradictionRecord],
) -> HashMap<Uuid, Uuid> {
    use superglue::systemone::{choice_if_confident, Choice, Questions, SystemOneRequest};

    let mut pairs = Vec::new();
    for c in contradictions {
        let a = scored.iter().find(|s| s.memory.id == c.memory_a_id);
        let b = scored.iter().find(|s| s.memory.id == c.memory_b_id);
        if let (Some(a), Some(b)) = (a, b) {
            pairs.push((c, a, b));
        }
    }
    if pairs.is_empty() {
        return HashMap::new();
    }

    let mut questions = Questions::new();
    let mut pair_json = Vec::new();
    for (c, a, b) in &pairs {
        let key = format!("contradiction:{}", c.id);
        questions.insert(
            key,
            Choice::new("Which memory should win this contradiction for the current turn?")
                .option(a.memory.id.to_string(), memory_line(&a.memory))
                .option(b.memory.id.to_string(), memory_line(&b.memory)),
        );
        pair_json.push(serde_json::json!({
            "contradiction_id": c.id,
            "domain": c.domain,
            "a": { "id": a.memory.id, "summary": memory_line(&a.memory) },
            "b": { "id": b.memory.id, "summary": memory_line(&b.memory) },
        }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "pairs": pair_json,
    });
    tracing::info!(
        model = %system_one.model(),
        pairs = pairs.len(),
        "retrieval: contradiction started"
    );
    let request = SystemOneRequest::new(state, questions).with_model(system_one.model());
    let Some(response) = system_one.evaluate(request).await else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for (c, a, b) in pairs {
        let key = format!("contradiction:{}", c.id);
        let Some(answer) = response.answer(&key) else {
            continue;
        };
        let Some(choice) = choice_if_confident(answer, crate::llm::CHOICE_MIN_CONFIDENCE) else {
            continue;
        };
        let Ok(winner) = Uuid::parse_str(choice) else {
            continue;
        };
        if winner == a.memory.id || winner == b.memory.id {
            out.insert(c.id, winner);
        }
    }
    tracing::info!(winners = out.len(), "retrieval: contradiction finished");
    out
}

fn decay_from_rank(rank: usize) -> f32 {
    (1.0_f32 - rank as f32 * 0.035_f32).clamp(0.08_f32, 1.0_f32)
}

#[cfg(feature = "server")]
async fn judge_explicit_voice(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
) -> Option<ExplicitVoice> {
    use superglue::systemone::{choice_if_confident, Choice, Questions, SystemOneRequest};

    let mut questions = Questions::new();
    questions.insert(
        "voice",
        Choice::new("Did the user ask for a specific answer length or voice?")
            .option("concise", "Short, terse, or brief answers.")
            .option("detailed", "Long, thorough, or detailed answers.")
            .option("none", "No explicit length preference."),
    );
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "explicit_instruction": query
            .explicit_instruction
            .as_deref()
            .map(|s| crate::llm::clip_state(s, 160)),
    });
    tracing::info!(model = %system_one.model(), "retrieval: voice started");
    let request = SystemOneRequest::new(state, questions).with_model(system_one.model());
    let response = system_one.evaluate(request).await?;
    let choice = choice_if_confident(response.answer("voice")?, crate::llm::CHOICE_MIN_CONFIDENCE)?;
    tracing::info!(choice, "retrieval: voice finished");
    match choice {
        "concise" => Some(ExplicitVoice::Concise),
        "detailed" => Some(ExplicitVoice::Detailed),
        _ => None,
    }
}

#[cfg(feature = "server")]
async fn judge_pattern_clusters(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    ranked: &[ScoredMemory],
    applies_overrides: &HashMap<Uuid, f32>,
) -> HashMap<String, Uuid> {
    use superglue::systemone::{choice_if_confident, Choice, Questions, SystemOneRequest};

    let mut keyed: HashMap<String, Vec<&ScoredMemory>> = HashMap::new();
    for sm in ranked {
        if matches!(sm.memory.memory_type, MemoryType::Pattern) {
            keyed
                .entry(grouping_key_pattern(&sm.memory))
                .or_default()
                .push(sm);
        }
    }
    let mut close = Vec::new();
    for (key, mut cluster) in keyed {
        if cluster.len() < 2 {
            continue;
        }
        cluster.sort_by(|a, b| pattern_rank_cmp(a, b, None, query, applies_overrides));
        let top = applies_score_with_overrides(&cluster[0].memory, query, applies_overrides);
        let next = applies_score_with_overrides(&cluster[1].memory, query, applies_overrides);
        if (top - next).abs() < query.pattern_conflict_delta_threshold {
            close.push((key, cluster));
        }
    }
    if close.is_empty() {
        return HashMap::new();
    }

    let mut questions = Questions::new();
    let mut cluster_json = Vec::new();
    for (key, cluster) in &close {
        let mut choice = Choice::new("Which stored pattern should apply for this turn?");
        let mut members = Vec::new();
        for sm in cluster.iter().take(4) {
            choice = choice.option(sm.memory.id.to_string(), memory_line(&sm.memory));
            members.push(serde_json::json!({
                "id": sm.memory.id,
                "summary": memory_line(&sm.memory),
            }));
        }
        questions.insert(format!("cluster:{key}"), choice);
        cluster_json.push(serde_json::json!({ "key": key, "members": members }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "clusters": cluster_json,
    });
    tracing::info!(
        model = %system_one.model(),
        clusters = close.len(),
        "retrieval: pattern cluster started"
    );
    let request = SystemOneRequest::new(state, questions).with_model(system_one.model());
    let Some(response) = system_one.evaluate(request).await else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for (key, cluster) in close {
        let Some(answer) = response.answer(&format!("cluster:{key}")) else {
            continue;
        };
        let Some(choice) = choice_if_confident(answer, crate::llm::CHOICE_MIN_CONFIDENCE) else {
            continue;
        };
        let Ok(winner) = Uuid::parse_str(choice) else {
            continue;
        };
        if cluster.iter().any(|sm| sm.memory.id == winner) {
            out.insert(key, winner);
        }
    }
    tracing::info!(winners = out.len(), "retrieval: pattern cluster finished");
    out
}

#[cfg(feature = "server")]
async fn rerank_memories_system_one(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    mut items: Vec<ScoredMemory>,
) -> Vec<ScoredMemory> {
    use superglue::systemone::{Questions, Score, SystemOneRequest};

    if items.is_empty() {
        return items;
    }
    items.sort_by(|a, b| {
        b.relevance
            .partial_cmp(&a.relevance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cap = items.len().min(16);
    let mut questions = Questions::new();
    let mut mem_json = Vec::new();
    for sm in items.iter().take(cap) {
        let key = format!("mem:{}", sm.memory.id);
        questions.insert(
            key,
            Score::new("How much does this memory help answer the current turn?").levels([
                "Not useful for this turn",
                "Somewhat useful",
                "Directly useful",
            ]),
        );
        mem_json.push(serde_json::json!({
            "id": sm.memory.id,
            "type": format!("{:?}", sm.memory.memory_type),
            "summary": memory_line(&sm.memory),
        }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "memories": mem_json,
    });
    tracing::info!(
        model = %system_one.model(),
        candidates = cap,
        "retrieval: rerank started"
    );
    let request = SystemOneRequest::new(state, questions).with_model(system_one.model());
    let Some(response) = system_one.evaluate(request).await else {
        return items;
    };
    for sm in items.iter_mut().take(cap) {
        let key = format!("mem:{}", sm.memory.id);
        if let Some(score) = response.answer(&key).and_then(|a| a.score()) {
            sm.relevance = (score / 2.0).clamp(0.0, 1.0) as f32;
        }
    }
    tracing::info!("retrieval: rerank finished");
    items
}

fn derive_explicit_voice(q: &RetrievalQuery) -> Option<ExplicitVoice> {
    let blob = format!(
        "{} {}",
        q.explicit_instruction.clone().unwrap_or_default(),
        q.embedding_source_text
    )
    .to_ascii_lowercase();
    if blob.contains("short") || blob.contains("concise") || blob.contains("terse") {
        Some(ExplicitVoice::Concise)
    } else if blob.contains("long") || blob.contains("detailed") || blob.contains("thorough") {
        Some(ExplicitVoice::Detailed)
    } else {
        None
    }
}

fn aligns_explicit_voice(voice: &ExplicitVoice, sm: &ScoredMemory) -> bool {
    let text = format!(
        "{} {}",
        sm.memory.summary.clone().unwrap_or_default(),
        sm.memory.content
    )
    .to_ascii_lowercase();
    match voice {
        ExplicitVoice::Concise => {
            text.contains("concise")
                || text.contains("terse")
                || text.contains("short")
                || text.contains("brief")
        }
        ExplicitVoice::Detailed => {
            text.contains("detail")
                || text.contains("long")
                || text.contains("thorough")
                || text.contains("deep")
        }
    }
}

const PATTERN_MATCH_CUTOFF: f32 = 0.12;
const PATTERN_NOUL_CUTOFF: f32 = 0.5;

fn applies_score(memory: &MemoryRecord, query: &RetrievalQuery) -> f32 {
    memory
        .applies_when
        .as_ref()
        .map(|c| c.match_score(query))
        .unwrap_or(1.0_f32)
}

fn applies_score_with_overrides(
    memory: &MemoryRecord,
    query: &RetrievalQuery,
    overrides: &HashMap<Uuid, f32>,
) -> f32 {
    overrides
        .get(&memory.id)
        .copied()
        .unwrap_or_else(|| applies_score(memory, query))
}

pub fn lexical_overlap(question: &str, memory_blob: &str) -> f32 {
    let qtokens = normalize_tokens(question);
    if qtokens.is_empty() {
        return 0.0;
    }
    let corpus = normalize_tokens(memory_blob)
        .into_iter()
        .collect::<HashSet<_>>();
    if corpus.is_empty() {
        return 0.0;
    }
    let hits = qtokens.iter().filter(|t| corpus.contains(*t)).count() as f32;
    (hits / (qtokens.len() as f32).sqrt()).clamp(0.0, 1.0)
}

fn normalize_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in raw.to_ascii_lowercase().chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(cur.clone());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn eq_ci(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn active_projects_overlap(query_projects: &HashSet<&str>, memory: &MemoryRecord) -> bool {
    if memory.projects.is_empty() {
        return true;
    }
    if query_projects.is_empty() {
        return true;
    }
    memory
        .projects
        .iter()
        .any(|p| query_projects.contains(p.as_str()))
}

fn relevance_combine(
    memory_type: &MemoryType,
    semantic_like: f32,
    lexical: f32,
    applies: f32,
    importance: f32,
) -> f32 {
    let importance_norm = importance.clamp(0.0, 1.0);
    match memory_type {
        MemoryType::Pattern => {
            semantic_like * 0.35_f32
                + applies * 0.35_f32
                + importance_norm * 0.2_f32
                + lexical * 0.1_f32
        }
        MemoryType::Interaction => {
            semantic_like * 0.55_f32 + lexical * 0.25_f32 + importance_norm * 0.2_f32
        }
        MemoryType::Fact => semantic_like * 0.5_f32 + lexical * 0.2_f32 + importance_norm * 0.3_f32,
        MemoryType::Artifact => {
            semantic_like * 0.45_f32 + lexical * 0.25_f32 + importance_norm * 0.3_f32
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_and_precursor_logs(
    query: &RetrievalQuery,
    memories: &[MemoryRecord],
    sim: &HashMap<Uuid, f32>,
    _explicit_voice: Option<ExplicitVoice>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    superseded: &HashSet<Uuid>,
    hide_non_stable: bool,
    applies_overrides: &HashMap<Uuid, f32>,
) -> Result<(Vec<ScoredMemory>, Vec<RetrievalLogEntry>), PorqueMemoryError> {
    let anchor = query.temporal_anchor;

    let question = format!(
        "{} {}",
        query.embedding_source_text.trim(),
        query.explicit_instruction.clone().unwrap_or_default()
    );

    let qh: HashSet<&str> = query.active_projects.iter().map(|x| x.as_str()).collect();
    let mut logs = Vec::new();
    let mut out = Vec::new();

    for memory in memories {
        if !memory.active_at(anchor) {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_temporal".into(),
                scores_json: serde_json::json!({}),
            });
            continue;
        }

        if superseded.contains(&memory.id) {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_superseded_successor_exists".into(),
                scores_json: serde_json::json!({}),
            });
            continue;
        }

        if hide_non_stable
            && matches!(
                memory.state,
                MemoryState::Contested | MemoryState::Restructuring,
            )
        {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_memory_state".into(),
                scores_json: serde_json::json!({"state": memory.state.as_str()}),
            });
            continue;
        }

        match memory.memory_type {
            MemoryType::Fact | MemoryType::Artifact => {
                if let Some(dm) = &query.topic_domain {
                    let dm_ok = memory
                        .domain
                        .as_deref()
                        .map(|x| eq_ci(dm, x))
                        .unwrap_or(false);
                    let pj = memory
                        .projects
                        .iter()
                        .any(|p| qh.iter().copied().any(|qp| eq_ci(qp, p)));
                    if !dm_ok && !pj {
                        logs.push(RetrievalLogEntry {
                            retrieval_query_id,
                            session_id,
                            memory_id: Some(memory.id),
                            action: "filtered_fact_domain".into(),
                            scores_json: serde_json::json!({"wanted": dm}),
                        });
                        continue;
                    }
                }
                if !active_projects_overlap(&qh, memory) && !memory.projects.is_empty() {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_fact_projects".into(),
                        scores_json: serde_json::json!({}),
                    });
                    continue;
                }
            }
            MemoryType::Interaction => {
                let blob = memory.summary.clone().unwrap_or_default() + " " + &memory.content;
                let lex = lexical_overlap(&question, &blob);
                let proj = active_projects_overlap(&qh, memory);
                if lex < 0.06 && !proj {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_interaction_signal".into(),
                        scores_json: serde_json::json!({"lex": lex}),
                    });
                    continue;
                }
            }
            MemoryType::Pattern => {
                let system_one = applies_overrides.contains_key(&memory.id);
                let ctx = applies_score_with_overrides(memory, query, applies_overrides);
                let cutoff = if system_one {
                    PATTERN_NOUL_CUTOFF
                } else {
                    PATTERN_MATCH_CUTOFF
                };
                if ctx < cutoff && (system_one || memory.applies_when.is_some()) {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_pattern_context".into(),
                        scores_json: serde_json::json!({
                            "match": ctx,
                            "source": if system_one { "system_one" } else { "match_score" },
                        }),
                    });
                    continue;
                }
            }
        }

        let blob = memory.summary.clone().unwrap_or_default() + " " + &memory.content;
        let lex = lexical_overlap(&question, &blob);
        let mut semantic = sim
            .get(&memory.id)
            .copied()
            .unwrap_or_else(|| lex * 0.55_f32);
        semantic = semantic.clamp(0.0, 1.0);

        let applies = applies_score_with_overrides(memory, query, applies_overrides);
        let rel = relevance_combine(
            &memory.memory_type,
            semantic,
            lex,
            applies,
            memory.importance,
        );

        out.push(ScoredMemory {
            similarity: semantic,
            relevance: rel,
            memory: memory.clone(),
        });
    }

    Ok((out, logs))
}

fn grouping_key_pattern(m: &MemoryRecord) -> String {
    let dom = m.domain.clone().unwrap_or_default();
    let pref = m
        .applies_when
        .as_ref()
        .and_then(|x| x.preference_group.clone())
        .unwrap_or_default();
    format!("{dom}:{pref}")
}

fn recency_stamp(sm: &ScoredMemory) -> i64 {
    sm.memory
        .last_reinforced
        .map(|d| d.timestamp())
        .unwrap_or_else(|| sm.memory.updated_at.timestamp())
}

fn pattern_rank_cmp(
    a: &ScoredMemory,
    b: &ScoredMemory,
    explicit: Option<&ExplicitVoice>,
    query: &RetrievalQuery,
    applies_overrides: &HashMap<Uuid, f32>,
) -> std::cmp::Ordering {
    let boost = |sm: &ScoredMemory| {
        explicit
            .map(|v| aligns_explicit_voice(v, sm))
            .unwrap_or(false)
    };
    boost(b)
        .cmp(&boost(a))
        .then_with(|| {
            applies_score_with_overrides(&b.memory, query, applies_overrides)
                .partial_cmp(&applies_score_with_overrides(
                    &a.memory,
                    query,
                    applies_overrides,
                ))
                .unwrap()
        })
        .then_with(|| b.relevance.partial_cmp(&a.relevance).unwrap())
        .then_with(|| recency_stamp(b).cmp(&recency_stamp(a)))
        .then_with(|| b.memory.id.cmp(&a.memory.id))
}

pub fn reconcile_pattern_preferences(
    query: &RetrievalQuery,
    prior_explicit_voice: Option<ExplicitVoice>,
    ranked: Vec<ScoredMemory>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
) -> Result<Vec<ScoredMemory>, PorqueMemoryError> {
    reconcile_pattern_preferences_inner(
        query,
        prior_explicit_voice,
        ranked,
        retrieval_query_id,
        session_id,
        logs,
        &HashMap::new(),
        &HashMap::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn reconcile_pattern_preferences_inner(
    query: &RetrievalQuery,
    prior_explicit_voice: Option<ExplicitVoice>,
    ranked: Vec<ScoredMemory>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
    applies_overrides: &HashMap<Uuid, f32>,
    cluster_winners: &HashMap<String, Uuid>,
) -> Result<Vec<ScoredMemory>, PorqueMemoryError> {
    let explicit = derive_explicit_voice(query).or(prior_explicit_voice);

    let mut patterns = Vec::<ScoredMemory>::new();
    let mut remainder = Vec::<ScoredMemory>::new();
    for sm in ranked {
        if matches!(sm.memory.memory_type, MemoryType::Pattern) {
            patterns.push(sm);
        } else {
            remainder.push(sm);
        }
    }

    let mut keyed: HashMap<String, Vec<ScoredMemory>> = HashMap::new();
    for sm in patterns {
        keyed
            .entry(grouping_key_pattern(&sm.memory))
            .or_default()
            .push(sm);
    }

    let mut winners = Vec::<ScoredMemory>::new();
    for (key, mut cluster) in keyed {
        cluster.sort_by(|a, b| pattern_rank_cmp(a, b, explicit.as_ref(), query, applies_overrides));

        let best = cluster_winners
            .get(&key)
            .and_then(|id| cluster.iter().find(|sm| sm.memory.id == *id).cloned())
            .or_else(|| cluster.first().cloned())
            .unwrap();

        winners.push(best.clone());

        for loser in cluster
            .into_iter()
            .filter(|sm| sm.memory.id != best.memory.id)
        {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(loser.memory.id),
                action: format!("filtered_pattern_conflict:{key}"),
                scores_json: serde_json::json!({"winner": best.memory.id.to_string()}),
            });
        }
    }

    remainder.extend(winners);

    remainder.sort_by(|a, b| {
        let pa = bucket_priority(&a.memory.memory_type);
        let pb = bucket_priority(&b.memory.memory_type);
        pa.cmp(&pb)
            .then_with(|| {
                b.relevance
                    .partial_cmp(&a.relevance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.similarity
                    .partial_cmp(&a.similarity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.memory.id.cmp(&a.memory.id))
    });

    Ok(remainder)
}

pub fn prioritize_within_budget(
    candidates: &[ScoredMemory],
    max_items: usize,
) -> Vec<ScoredMemory> {
    let mut v = candidates.to_vec();
    v.sort_by(|a, b| {
        let pa = bucket_priority(&a.memory.memory_type);
        let pb = bucket_priority(&b.memory.memory_type);
        pa.cmp(&pb)
            .then_with(|| {
                b.relevance
                    .partial_cmp(&a.relevance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.similarity
                    .partial_cmp(&a.similarity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.memory.updated_at.cmp(&a.memory.updated_at))
            .then_with(|| a.memory.id.cmp(&b.memory.id))
    });
    v.truncate(max_items);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    #[test]
    fn lexical_overlap_scoring() {
        let s = lexical_overlap(
            "rust porque memory architecture",
            "we discussed porque memory rust",
        );
        assert!(s > 0.35);
    }

    #[test]
    fn pattern_conflict_prefers_explicit_alignment() {
        let qid = Uuid::new_v4();

        let p1 = MemoryRecord {
            id: Uuid::new_v4(),
            content: "User prefers terse answers in execution mode".into(),
            summary: None,
            memory_type: MemoryType::Pattern,
            valid_from: Utc::now(),
            valid_until: None,
            confidence: 0.9,
            importance: 0.7,
            applies_when: None,
            projects: vec![],
            domain: Some("style".into()),
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: crate::memory::MemoryState::Stable,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };

        let p2 = MemoryRecord {
            id: Uuid::new_v4(),
            content: "User prefers long detailed explorations".into(),
            summary: None,
            memory_type: MemoryType::Pattern,
            valid_from: Utc::now(),
            valid_until: None,
            confidence: 0.88,
            importance: 0.72,
            applies_when: None,
            projects: vec![],
            domain: Some("style".into()),
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: crate::memory::MemoryState::Stable,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };

        let sm1 = ScoredMemory {
            memory: p1.clone(),
            similarity: 0.9,
            relevance: 0.8,
        };
        let sm2 = ScoredMemory {
            memory: p2,
            similarity: 0.9,
            relevance: 0.8,
        };

        let qr = RetrievalQuery {
            query_vector: vec![],
            embedding_source_text: "porque".into(),
            temporal_anchor: Utc::now(),
            mode: None,
            topic_domain: None,
            active_projects: vec![],
            active_goal_ids: vec![],
            explicit_instruction: Some("give me something concise".into()),
            pattern_conflict_delta_threshold: 0.08,
        };

        let mut logs = vec![];
        let merged =
            reconcile_pattern_preferences(&qr, None, vec![sm1, sm2], qid, None, &mut logs).unwrap();
        assert_eq!(merged.len(), 1);
        assert!(merged[0].memory.content.contains("terse"));

        assert!(logs
            .iter()
            .any(|l| l.action.starts_with("filtered_pattern_conflict")));
    }

    #[test]
    fn budget_orders_pattern_before_fact() {
        use chrono::Utc;

        let fact = MemoryRecord {
            id: Uuid::new_v4(),
            content: "Postgres stores memories".into(),
            summary: None,
            memory_type: MemoryType::Fact,
            valid_from: Utc::now(),
            valid_until: None,
            confidence: 1.0,
            importance: 0.9,
            applies_when: None,
            projects: vec![],
            domain: Some("infra".into()),
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: crate::memory::MemoryState::Stable,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };

        let pat = MemoryRecord {
            id: Uuid::new_v4(),
            content: "Prefer concise summaries".into(),
            summary: None,
            memory_type: MemoryType::Pattern,
            valid_from: Utc::now(),
            valid_until: None,
            confidence: 0.85,
            importance: 0.65,
            applies_when: None,
            projects: vec![],
            domain: Some("style".into()),
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: crate::memory::MemoryState::Stable,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };

        let sm_fact = ScoredMemory {
            memory: fact,
            similarity: 0.9,
            relevance: 0.95,
        };
        let sm_pat = ScoredMemory {
            memory: pat,
            similarity: 0.8,
            relevance: 0.5,
        };

        let out = prioritize_within_budget(&[sm_fact, sm_pat], 16);
        assert_eq!(out[0].memory.memory_type, MemoryType::Pattern);
    }

    #[test]
    fn sorts_goals_to_match_query_order() {
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        let c = Uuid::new_v4();
        let now = Utc::now();
        let mk = |id: Uuid| GoalRecord {
            id,
            statement: String::new(),
            goal_type: "task".into(),
            status: "active".into(),
            confidence: 1.0,
            derived_from: vec![],
            created_at: now,
            updated_at: now,
        };
        let shuffled = vec![mk(b), mk(a), mk(c)];
        let order = &[a, c, b];
        let sorted = sort_goals_by_query_order(shuffled, order);
        assert_eq!(sorted[0].id, a);
        assert_eq!(sorted[1].id, c);
        assert_eq!(sorted[2].id, b);
    }

    #[test]
    fn filter_drops_superseded_candidate() {
        let old_id = Uuid::new_v4();
        let rec = stub_memory(old_id, MemoryType::Fact, MemoryState::Stable);
        let mut superseded = HashSet::new();
        superseded.insert(old_id);
        let qr = stub_retrieval_query();
        let (_out, logs) = filter_and_precursor_logs(
            &qr,
            &[rec],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &superseded,
            false,
            &HashMap::new(),
        )
        .unwrap();
        assert!(_out.is_empty());
        assert!(logs
            .iter()
            .any(|l| l.action == "filtered_superseded_successor_exists"),);
    }

    #[test]
    fn filter_drops_non_stable_when_hiding_enabled() {
        let mid = Uuid::new_v4();
        let contested = stub_memory(mid, MemoryType::Fact, MemoryState::Contested);
        let qr = stub_retrieval_query();
        let (out_hide, _) = filter_and_precursor_logs(
            &qr,
            &[contested.clone()],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &HashSet::new(),
            true,
            &HashMap::new(),
        )
        .unwrap();
        assert!(out_hide.is_empty());

        let (out_show, _) = filter_and_precursor_logs(
            &qr,
            &[contested],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &HashSet::new(),
            false,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(out_show.len(), 1);
    }

    #[test]
    fn goals_cache_envelope_roundtrip() {
        let now = Utc::now();
        let gid = Uuid::new_v4();
        let g = GoalRecord {
            id: gid,
            statement: "x".into(),
            goal_type: "task".into(),
            status: "active".into(),
            confidence: 1.0,
            derived_from: vec![],
            created_at: now,
            updated_at: now,
        };
        let env = GoalsCacheEnvelope {
            goals: vec![g.clone()],
        };
        let v = serde_json::to_value(&env).unwrap();
        let back: GoalsCacheEnvelope = serde_json::from_value(v).unwrap();
        assert_eq!(back.goals[0].id, g.id);
    }

    #[test]
    fn pick_contradiction_winner_prefers_higher_relevance() {
        let now = Utc::now();
        let ma = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let mut mb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        mb.updated_at = now;
        let sm_high = ScoredMemory {
            memory: ma.clone(),
            similarity: 0.5,
            relevance: 0.9,
        };
        let sm_low = ScoredMemory {
            memory: mb.clone(),
            similarity: 0.95,
            relevance: 0.2,
        };
        let (w, _) = pick_contradiction_winner_pair(&sm_high, &sm_low);
        assert_eq!(w.memory.id, ma.id);
    }

    #[test]
    fn apply_contradiction_pair_drops_inferior_candidate() {
        let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm_a = ScoredMemory {
            memory: qa.clone(),
            similarity: 0.5,
            relevance: 0.99,
        };
        let sm_b = ScoredMemory {
            memory: qb.clone(),
            similarity: 0.5,
            relevance: 0.1,
        };

        let c = ContradictionRecord {
            id: Uuid::new_v4(),
            memory_a_id: qa.id,
            memory_b_id: qb.id,
            domain: "test".into(),
            state: "active".into(),
            resolution: None,
            detected_at: Utc::now(),
            resolved_at: None,
        };
        let mut logs = vec![];
        let merged = apply_active_contradiction_resolution(
            vec![sm_a.clone(), sm_b],
            &[c.clone()],
            Uuid::new_v4(),
            None,
            &mut logs,
        );
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].memory.id, qa.id);
        assert!(logs
            .iter()
            .any(|l| l.action == "filtered_active_contradiction" && l.memory_id == Some(qb.id)),);

        let mut logs_partial = vec![];
        apply_active_contradiction_resolution(
            vec![sm_a],
            &[c],
            Uuid::new_v4(),
            None,
            &mut logs_partial,
        );
        assert!(logs_partial
            .iter()
            .any(|l| l.action == "contradiction_tension_single_side"),);
    }

    fn stub_retrieval_query() -> RetrievalQuery {
        RetrievalQuery {
            query_vector: vec![],
            embedding_source_text: String::new(),
            temporal_anchor: Utc::now(),
            mode: None,
            topic_domain: None,
            active_projects: vec![],
            active_goal_ids: vec![],
            explicit_instruction: None,
            pattern_conflict_delta_threshold: 0.08,
        }
    }

    #[test]
    fn filter_drops_pattern_when_system_one_noul_low() {
        let id = Uuid::new_v4();
        let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
        memory.applies_when = Some(crate::memory::ContextCondition {
            modes: vec!["execution".into()],
            topic_keywords: vec!["deploy".into()],
            ..crate::memory::ContextCondition::default()
        });
        let qr = stub_retrieval_query();
        let mut overrides = HashMap::new();
        overrides.insert(id, 0.2);
        let (out, logs) = filter_and_precursor_logs(
            &qr,
            &[memory],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &HashSet::new(),
            false,
            &overrides,
        )
        .unwrap();
        assert!(out.is_empty());
        assert!(logs.iter().any(|l| l.action == "filtered_pattern_context"));
    }

    #[test]
    fn apply_uses_system_one_winner_over_relevance() {
        let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm_a = ScoredMemory {
            memory: qa.clone(),
            similarity: 0.5,
            relevance: 0.99,
        };
        let sm_b = ScoredMemory {
            memory: qb.clone(),
            similarity: 0.5,
            relevance: 0.1,
        };
        let c = ContradictionRecord {
            id: Uuid::new_v4(),
            memory_a_id: qa.id,
            memory_b_id: qb.id,
            domain: "test".into(),
            state: "active".into(),
            resolution: None,
            detected_at: Utc::now(),
            resolved_at: None,
        };
        let mut winners = HashMap::new();
        winners.insert(c.id, qb.id);
        let mut logs = vec![];
        let merged = apply_contradiction_resolution(
            vec![sm_a, sm_b],
            &[c],
            Uuid::new_v4(),
            None,
            &mut logs,
            &winners,
        );
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].memory.id, qb.id);
        assert_eq!(logs[0].scores_json["source"], "system_one");
    }

    fn stub_memory(id: Uuid, memory_type: MemoryType, state: MemoryState) -> MemoryRecord {
        MemoryRecord {
            id,
            content: "body".into(),
            summary: None,
            memory_type,
            valid_from: Utc::now(),
            valid_until: None,
            confidence: 0.9,
            importance: 0.8,
            applies_when: None,
            projects: vec![],
            domain: None,
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        }
    }

    #[cfg(feature = "server")]
    mod system_one {
        use super::*;
        use crate::llm::system_one::test_client_for;
        use serde_json::json;
        use std::time::Duration;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        fn noul_answers(pairs: &[(&str, f64)]) -> serde_json::Value {
            let mut answers = serde_json::Map::new();
            for (key, noul) in pairs {
                answers.insert((*key).to_string(), json!({ "type": "noul", "noul": noul }));
            }
            json!({
                "model": "jev-latest",
                "answers": answers,
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })
        }

        fn choice_answers(pairs: &[(&str, &str, f64)]) -> serde_json::Value {
            let mut answers = serde_json::Map::new();
            for (key, choice, confidence) in pairs {
                answers.insert(
                    (*key).to_string(),
                    json!({
                        "type": "choice",
                        "choice": choice,
                        "probabilities": {},
                        "confidence": confidence
                    }),
                );
            }
            json!({
                "model": "jev-latest",
                "answers": answers,
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })
        }

        #[tokio::test]
        async fn pattern_noul_below_cutoff_drops() {
            let id = Uuid::new_v4();
            let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
            memory.applies_when = Some(crate::memory::ContextCondition {
                modes: vec!["execution".into()],
                ..crate::memory::ContextCondition::default()
            });
            let server = MockServer::start().await;
            let key = format!("pattern:{id}");
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(noul_answers(&[(&key, 0.1)])),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let scores =
                judge_pattern_applies(&system_one, &stub_retrieval_query(), &[memory.clone()])
                    .await;
            assert_eq!(scores.get(&id).copied().unwrap(), 0.1);
            let (out, _) = filter_and_precursor_logs(
                &stub_retrieval_query(),
                &[memory],
                &HashMap::new(),
                None,
                Uuid::new_v4(),
                None,
                &HashSet::new(),
                false,
                &scores,
            )
            .unwrap();
            assert!(out.is_empty());
        }

        #[tokio::test]
        async fn pattern_judge_failure_keeps_match_score() {
            let id = Uuid::new_v4();
            let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
            memory.applies_when = Some(crate::memory::ContextCondition {
                modes: vec!["execution".into()],
                topic_keywords: vec!["deploy".into()],
                ..crate::memory::ContextCondition::default()
            });
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                    "error": { "message": "upstream exploded" }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let mut query = stub_retrieval_query();
            query.mode = Some("execution".into());
            query.embedding_source_text = "deploy the fix".into();
            let scores = judge_pattern_applies(&system_one, &query, &[memory.clone()]).await;
            assert!(scores.is_empty());
            let (out, _) = filter_and_precursor_logs(
                &query,
                &[memory],
                &HashMap::new(),
                None,
                Uuid::new_v4(),
                None,
                &HashSet::new(),
                false,
                &scores,
            )
            .unwrap();
            assert_eq!(out.len(), 1);
        }

        #[tokio::test]
        async fn contradiction_choice_selects_id() {
            let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let sm_a = ScoredMemory {
                memory: qa.clone(),
                similarity: 0.5,
                relevance: 0.99,
            };
            let sm_b = ScoredMemory {
                memory: qb.clone(),
                similarity: 0.5,
                relevance: 0.1,
            };
            let c = ContradictionRecord {
                id: Uuid::new_v4(),
                memory_a_id: qa.id,
                memory_b_id: qb.id,
                domain: "test".into(),
                state: "active".into(),
                resolution: None,
                detected_at: Utc::now(),
                resolved_at: None,
            };
            let server = MockServer::start().await;
            let key = format!("contradiction:{}", c.id);
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                    &key,
                    &qb.id.to_string(),
                    0.9,
                )])))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let winners = judge_contradiction_winners(
                &system_one,
                &stub_retrieval_query(),
                &[sm_a, sm_b],
                &[c],
            )
            .await;
            assert_eq!(winners.values().next().copied(), Some(qb.id));
        }

        #[tokio::test]
        async fn contradiction_low_confidence_uses_relevance() {
            let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let sm_a = ScoredMemory {
                memory: qa.clone(),
                similarity: 0.5,
                relevance: 0.99,
            };
            let sm_b = ScoredMemory {
                memory: qb.clone(),
                similarity: 0.5,
                relevance: 0.1,
            };
            let c = ContradictionRecord {
                id: Uuid::new_v4(),
                memory_a_id: qa.id,
                memory_b_id: qb.id,
                domain: "test".into(),
                state: "active".into(),
                resolution: None,
                detected_at: Utc::now(),
                resolved_at: None,
            };
            let server = MockServer::start().await;
            let key = format!("contradiction:{}", c.id);
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                    &key,
                    &qb.id.to_string(),
                    0.2,
                )])))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let winners = judge_contradiction_winners(
                &system_one,
                &stub_retrieval_query(),
                &[sm_a.clone(), sm_b.clone()],
                &[c.clone()],
            )
            .await;
            assert!(winners.is_empty());
            let mut logs = vec![];
            let merged = apply_contradiction_resolution(
                vec![sm_a, sm_b],
                &[c],
                Uuid::new_v4(),
                None,
                &mut logs,
                &winners,
            );
            assert_eq!(merged[0].memory.id, qa.id);
            assert_eq!(logs[0].scores_json["source"], "relevance");
        }

        #[tokio::test]
        async fn contradiction_timeout_uses_relevance() {
            let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let sm_a = ScoredMemory {
                memory: qa.clone(),
                similarity: 0.5,
                relevance: 0.99,
            };
            let sm_b = ScoredMemory {
                memory: qb.clone(),
                similarity: 0.5,
                relevance: 0.1,
            };
            let c = ContradictionRecord {
                id: Uuid::new_v4(),
                memory_a_id: qa.id,
                memory_b_id: qb.id,
                domain: "test".into(),
                state: "active".into(),
                resolution: None,
                detected_at: Utc::now(),
                resolved_at: None,
            };
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(choice_answers(&[(
                            "contradiction:x",
                            &qb.id.to_string(),
                            0.9,
                        )]))
                        .set_delay(Duration::from_secs(2)),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
            let winners = judge_contradiction_winners(
                &system_one,
                &stub_retrieval_query(),
                &[sm_a, sm_b],
                &[c],
            )
            .await;
            assert!(winners.is_empty());
        }

        #[tokio::test]
        async fn voice_choice_selects_concise() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(choice_answers(&[("voice", "concise", 0.9)])),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let voice = judge_explicit_voice(&system_one, &stub_retrieval_query()).await;
            assert_eq!(voice, Some(ExplicitVoice::Concise));
        }

        #[tokio::test]
        async fn pattern_cluster_choice_picks_second() {
            let first = stub_memory(Uuid::new_v4(), MemoryType::Pattern, MemoryState::Stable);
            let mut second = stub_memory(Uuid::new_v4(), MemoryType::Pattern, MemoryState::Stable);
            second.content = "other pattern".into();
            let sm1 = ScoredMemory {
                memory: first.clone(),
                similarity: 0.9,
                relevance: 0.8,
            };
            let sm2 = ScoredMemory {
                memory: second.clone(),
                similarity: 0.9,
                relevance: 0.8,
            };
            let mut query = stub_retrieval_query();
            query.pattern_conflict_delta_threshold = 0.5;
            let server = MockServer::start().await;
            let key = grouping_key_pattern(&first);
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                    &format!("cluster:{key}"),
                    &second.id.to_string(),
                    0.9,
                )])))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let winners = judge_pattern_clusters(
                &system_one,
                &query,
                &[sm1.clone(), sm2.clone()],
                &HashMap::new(),
            )
            .await;
            assert_eq!(winners.get(&key).copied(), Some(second.id));
            let mut logs = vec![];
            let merged = reconcile_pattern_preferences_inner(
                &query,
                None,
                vec![sm1, sm2],
                Uuid::new_v4(),
                None,
                &mut logs,
                &HashMap::new(),
                &winners,
            )
            .unwrap();
            assert_eq!(merged[0].memory.id, second.id);
            assert!(logs
                .iter()
                .any(|l| l.action.starts_with("filtered_pattern_conflict")));
        }

        #[tokio::test]
        async fn rerank_updates_relevance_from_score() {
            let mem = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
            let sm = ScoredMemory {
                memory: mem.clone(),
                similarity: 0.4,
                relevance: 0.2,
            };
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "model": "jev-latest",
                    "answers": {
                        format!("mem:{}", mem.id): {
                            "type": "score",
                            "score": 2.0,
                            "legend": {},
                            "probabilities": {},
                            "confidence": 0.8
                        }
                    },
                    "usage": { "input_tokens": 4, "output_tokens": 1 }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let out =
                rerank_memories_system_one(&system_one, &stub_retrieval_query(), vec![sm]).await;
            assert!((out[0].relevance - 1.0).abs() < f32::EPSILON);
        }
    }
}
