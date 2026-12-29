//! Context-aware retrieval, pattern conflict narrowing, deterministic budget ranking.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::memory::{
    bucket_priority, sort_goals_by_query_order, ContradictionRecord, GoalRecord, MemoryRecord,
    MemoryState, MemoryType, RetrievalLogEntry, RetrievalQuery, ScoredMemory, UserProfileVersion,
};
use crate::scope::AgentScope;
use crate::storage::{
    HotContextCache, MemoryVectorIndex, PorqueMemoryStore, PostgresMemoryStore, WarmPathBlobCache,
};
use crate::PorqueMemoryError;

mod logs;
mod pattern;
mod system_explicit;

#[cfg(test)]
use logs::filter_and_precursor_logs;
pub use logs::prioritize_within_budget;
#[cfg(feature = "server")]
#[cfg(test)]
use pattern::judge_pattern_clusters;
#[cfg(test)]
#[cfg(feature = "server")]
use pattern::{grouping_key_pattern, reconcile_pattern_preferences_inner};
pub use pattern::{lexical_overlap, reconcile_pattern_preferences};
#[cfg(feature = "server")]
#[cfg(test)]
use system_explicit::{
    judge_contradiction_winners, judge_explicit_voice, rerank_memories_system_one,
};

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
    scored.sort_by_key(|a| a.memory.id);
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
fn retrieval_judge(name: &str) -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    static SET: OnceLock<std::collections::BTreeMap<String, superglue::judge::JudgeConfig>> =
        OnceLock::new();
    let set = SET.get_or_init(|| {
        superglue::judge::configs_from_json(include_str!("../../../judges/retrieval.json"))
            .expect("retrieval judge config")
    });
    set.get(name)
        .unwrap_or_else(|| panic!("missing retrieval judge {name}"))
}

#[cfg(feature = "server")]
async fn judge_pattern_applies(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    memories: &[MemoryRecord],
) -> HashMap<Uuid, f32> {
    use superglue::judge::{JudgeInput, JudgeItem};

    let patterns: Vec<&MemoryRecord> = memories
        .iter()
        .filter(|m| matches!(m.memory_type, MemoryType::Pattern) && m.applies_when.is_some())
        .collect();
    if patterns.is_empty() {
        return HashMap::new();
    }

    let mut pattern_json = Vec::new();
    let mut items = Vec::new();
    for memory in &patterns {
        items.push(JudgeItem::new(memory.id.to_string()));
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
    let Ok(verdict) = system_one
        .judge(
            retrieval_judge("pattern_applies"),
            JudgeInput::json(state).with_items(items),
        )
        .await
    else {
        return HashMap::new();
    };
    let Some(mapped) = verdict.map("applies") else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for (id, value) in mapped {
        let Ok(uuid) = Uuid::parse_str(id) else {
            continue;
        };
        let Some(noul) = value.as_number() else {
            continue;
        };
        out.insert(uuid, noul as f32);
    }
    tracing::info!(scored = out.len(), "retrieval: pattern applies finished");
    out
}

#[cfg(test)]
mod tests;
