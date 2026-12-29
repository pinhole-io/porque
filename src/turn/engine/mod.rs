//! Turn orchestration: mode detection, retrieval, prompt assembly, LLM, persistence.

use std::sync::Arc;

use chrono::Utc;
use superglue::openai::ChatMessage;
use uuid::Uuid;

use crate::config::PorqueConfig;
use crate::consolidation::restructuring::active_restructuring_domains;
use crate::embedder::PorqueEmbedder;
use crate::graphiti::{
    format_graph_context_markdown, maybe_spawn_ingest, messages_for_turn, GraphContextSource,
};
use crate::ideas::{fact_matches_unproven_idea, IdeaStore, PostgresIdeaStore};
use crate::llm::{LlmClient, SystemOneClient};
use crate::memory::{
    distill_should_persist, distill_turn_with_fallback, fact_is_near_duplicate,
    facts_should_persist, lexical_overlap, DistilledFact, DistilledPattern, MemoryRetriever,
    MemoryType, RetrievalOutput, RetrievalQuery, RetrieveOpts, TurnDistillation,
};
use crate::personality::{
    assemble, assemble_dynamic, detect_mode_with_system_one, restructuring_supplement_md,
    PromptHarnessInput,
};
use crate::scope::AgentScope;
use crate::storage::{
    drain_memory_outbox_with_embedder, HotContextCache, InsertTurn, MemoryVectorIndex,
    PorqueMemoryStore, PostgresMemoryStore, TurnStore, UpsertMemory, WarmPathBlobCache,
};
use crate::training::outbox::enqueue_training_row;
use crate::{PorqueError, PorqueMemoryError};

use super::feedback::FeedbackHandler;
use super::signals::{classify_interaction, ImplicitSignal};
use super::types::{ConversationMode, CreateTurnRequest, SessionRecord, TurnRecord, TurnResponse};

mod implicit;
mod process;
mod session_persist;
mod turn;

const RECENT_TURN_LIMIT: i64 = 6;

/// Retrieval + prompt context prepared for an external agent loop (e.g. Harn, Mancer, Coven).
#[derive(Debug, Clone)]
pub struct TurnContextPacket {
    pub mode: ConversationMode,
    pub mode_confidence: f64,
    pub mode_features: Vec<String>,
    pub retrieval: RetrievalOutput,
    pub retrieval_query_id: Uuid,
    pub dynamic_prompt_md: String,
    pub dynamic_prompt_hash: String,
    pub restructuring_domains: Vec<String>,
    pub graph_fact_ids: Vec<String>,
    pub graphiti_degraded: Option<String>,
}

pub struct TurnEngine {
    config: PorqueConfig,
    turn_store: Arc<dyn TurnStore>,
    memory_store: Arc<PostgresMemoryStore>,
    vector_index: Arc<dyn MemoryVectorIndex>,
    hot_cache: Arc<dyn HotContextCache>,
    warm_cache: Option<Arc<dyn WarmPathBlobCache>>,
    embedder: Arc<dyn PorqueEmbedder>,
    llm: Option<LlmClient>,
    system_one: Option<SystemOneClient>,
    graph_context: Arc<dyn GraphContextSource>,
    feedback: Arc<FeedbackHandler>,
    idea_store: Arc<dyn IdeaStore>,
}

pub(crate) fn tag_interaction(snapshot: &mut serde_json::Value, implicit: Option<&ImplicitSignal>) {
    if let Some(found) = implicit {
        snapshot["interaction_signal"] = found.snapshot_value();
    }
}

fn session_hint_cache_key(scope: &AgentScope, session_id: Uuid) -> String {
    format!("{}:session:{session_id}", scope.as_db_key())
}

pub(crate) fn session_profile_cache_key(scope: &AgentScope, session_id: Uuid) -> String {
    format!("{}:session:{session_id}:profile", scope.as_db_key())
}

pub(crate) fn session_goals_cache_key(scope: &AgentScope, session_id: Uuid) -> String {
    format!("{}:session:{session_id}:goals", scope.as_db_key())
}

pub(crate) async fn fact_matches_any_unproven_idea(
    idea_store: &dyn IdeaStore,
    embedder: &dyn PorqueEmbedder,
    system_one: Option<&SystemOneClient>,
    scope: &AgentScope,
    fact: &DistilledFact,
) -> bool {
    let mut scopes_to_check = vec![scope.clone()];
    match scope {
        AgentScope::Owner => scopes_to_check.push(AgentScope::Chief),
        AgentScope::Chief => scopes_to_check.push(AgentScope::Owner),
        AgentScope::Bot(_) => {}
    }

    let mut unproven = Vec::new();
    for check_scope in &scopes_to_check {
        if let Ok(rows) = idea_store.list_unproven_ideas(check_scope, 64).await {
            unproven.extend(rows);
        }
    }
    if unproven.is_empty() {
        return false;
    }

    let fact_vec = match embedder.embed(&fact.content).await {
        Ok(v) if !v.is_empty() && v.iter().any(|&x| x != 0.0) => Some(v),
        _ => None,
    };

    if fact_matches_unproven_idea(&fact.content, fact_vec.as_deref(), &unproven).is_some() {
        return true;
    }

    for idea in &unproven {
        let idea_text = format!("{} {}", idea.claim, idea.mechanism);
        if lexical_overlap(&fact.content, &idea_text) >= 0.25
            && fact_is_near_duplicate(system_one, fact, &idea_text).await
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests;
