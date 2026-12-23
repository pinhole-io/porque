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

impl TurnEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: PorqueConfig,
        turn_store: Arc<dyn TurnStore>,
        memory_store: Arc<PostgresMemoryStore>,
        vector_index: Arc<dyn MemoryVectorIndex>,
        hot_cache: Arc<dyn HotContextCache>,
        warm_cache: Option<Arc<dyn WarmPathBlobCache>>,
        embedder: Arc<dyn PorqueEmbedder>,
        llm: Option<LlmClient>,
        graph_context: Arc<dyn GraphContextSource>,
        feedback: Arc<FeedbackHandler>,
    ) -> Self {
        let system_one = SystemOneClient::from_config(&config);
        let idea_store: Arc<dyn IdeaStore> =
            Arc::new(PostgresIdeaStore::new(memory_store.pool().clone()));
        Self {
            config,
            turn_store,
            memory_store,
            vector_index,
            hot_cache,
            warm_cache,
            embedder,
            llm,
            system_one,
            graph_context,
            feedback,
            idea_store,
        }
    }

    /// Override the idea store (primarily for unit tests).
    #[must_use]
    pub fn with_idea_store(mut self, idea_store: Arc<dyn IdeaStore>) -> Self {
        self.idea_store = idea_store;
        self
    }

    pub async fn create_session(
        &self,
        scope: &AgentScope,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, PorqueError> {
        Ok(self
            .turn_store
            .create_session(scope, None, metadata)
            .await?)
    }

    /// Create a session with a fixed id when missing (idempotent for reconnects within `scope`).
    /// Rejects cross-scope access if `session_id` already belongs to another `AgentScope`.
    pub async fn ensure_session(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, PorqueError> {
        match self.turn_store.get_session(scope, session_id).await {
            Ok(session) => Ok(session),
            Err(PorqueMemoryError::SessionNotFound(_)) => {
                match self
                    .turn_store
                    .create_session(scope, Some(session_id), metadata)
                    .await
                {
                    Ok(created) => Ok(created),
                    Err(PorqueMemoryError::Database(_)) => {
                        Ok(self.turn_store.get_session(scope, session_id).await?)
                    }
                    Err(err) => Err(err.into()),
                }
            }
            Err(err) => Err(err.into()),
        }
    }

    #[must_use]
    pub fn memory_store(&self) -> &PostgresMemoryStore {
        &self.memory_store
    }

    #[must_use]
    pub fn vector_index(&self) -> &dyn MemoryVectorIndex {
        self.vector_index.as_ref()
    }

    pub async fn list_turns(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<Vec<TurnRecord>, PorqueError> {
        self.turn_store.get_session(scope, session_id).await?;
        let mut turns = self
            .turn_store
            .list_recent_turns(scope, session_id, RECENT_TURN_LIMIT)
            .await?;
        turns.reverse();
        Ok(turns)
    }

    /// Prepare retrieval context and dynamic prompt markdown for an external agent loop.
    #[allow(clippy::too_many_arguments)]
    pub async fn prepare_turn_context(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        input: &str,
        modality: &str,
        explicit_instruction: Option<&str>,
        active_goal_ids: &[Uuid],
        active_projects: &[String],
    ) -> Result<TurnContextPacket, PorqueError> {
        self.turn_store.get_session(scope, session_id).await?;

        let retrieval_query_id = Uuid::new_v4();
        let (mode_result, query_vector) = tokio::join!(
            detect_mode_with_system_one(input, modality, self.system_one.as_ref()),
            self.embedder.embed(input)
        );
        let query_vector = query_vector?;
        let mode_result = mode_result?;
        let query = RetrievalQuery {
            query_vector,
            embedding_source_text: input.to_string(),
            temporal_anchor: Utc::now(),
            mode: Some(mode_result.mode.as_str().to_string()),
            topic_domain: None,
            active_projects: active_projects.to_vec(),
            active_goal_ids: active_goal_ids.to_vec(),
            explicit_instruction: explicit_instruction.map(str::to_string),
            pattern_conflict_delta_threshold: 0.08,
        };

        let retriever = self.build_retriever();
        let recent = self.fetch_recent_turns(scope, session_id).await?;
        let retrieve_opts = self.retrieve_opts_for_session(scope, session_id, Some(input));

        let graph_messages = messages_for_turn(&recent, input);
        let group_id = scope.graphiti_group_id().into_owned();
        let max_facts = self.config.graphiti_max_facts;
        let graph_client = self.graph_context.clone();

        let retrieve_fut = retriever.retrieve(
            scope,
            &query,
            retrieval_query_id,
            Some(session_id),
            retrieve_opts,
        );
        let graph_fut = graph_client.fetch_context(&group_id, &graph_messages, max_facts);

        let (retrieve_result, graph_snapshot) = tokio::join!(retrieve_fut, graph_fut);
        let (retrieval, _logs) = retrieve_result?;
        let graph_context_md = format_graph_context_markdown(&graph_snapshot);
        let graph_fact_ids: Vec<String> = graph_snapshot
            .facts
            .iter()
            .map(|f| f.uuid.clone())
            .collect();
        let graphiti_degraded = match &graph_snapshot.degraded {
            crate::graphiti::GraphContextDegraded::None => None,
            crate::graphiti::GraphContextDegraded::Error { detail } => Some(detail.clone()),
        };

        let restructuring_domains =
            active_restructuring_domains(self.memory_store.pool(), scope).await?;
        let restructuring_md = restructuring_supplement_md(&retrieval, &restructuring_domains);

        let harness_md = self.build_harness_prompt_section(scope).await?;

        let assembled = assemble_dynamic(PromptHarnessInput {
            mode: mode_result.mode,
            retrieval: &retrieval,
            recent_turns: &recent,
            user_input: input,
            explicit_instruction,
            graph_context_md: Some(graph_context_md.as_str()).filter(|s| !s.is_empty()),
            restructuring_md: restructuring_md.as_deref(),
            harness_md: Some(harness_md.as_str()).filter(|s| !s.is_empty()),
        });

        Ok(TurnContextPacket {
            mode: mode_result.mode,
            mode_confidence: mode_result.confidence,
            mode_features: mode_result.features,
            retrieval,
            retrieval_query_id,
            dynamic_prompt_md: assembled.system_prompt,
            dynamic_prompt_hash: assembled.system_prompt_hash,
            restructuring_domains,
            graph_fact_ids,
            graphiti_degraded,
        })
    }

    /// Persist a turn completed by an external agent loop (no LLM call inside Porque).
    #[allow(clippy::too_many_arguments)]
    pub async fn persist_external_turn(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        external_agent: &str,
        input: &str,
        response: &str,
        modality: &str,
        ctx: &TurnContextPacket,
    ) -> Result<TurnRecord, PorqueError> {
        self.turn_store.get_session(scope, session_id).await?;
        let agent_key = scope.as_db_key();

        let profile_version = ctx.retrieval.profile_snapshot.as_ref().map(|p| p.version);
        let restructuring_state = serde_json::json!({
            "domains": ctx.restructuring_domains,
            "mode_features": ctx.mode_features,
        });
        let graphiti_ingest =
            if self.config.graphiti_url.is_some() && self.config.graphiti_ingest_enabled {
                "queued"
            } else if self.config.graphiti_url.is_some() {
                "skipped"
            } else {
                "disabled"
            };
        let recent = self.fetch_recent_turns(scope, session_id).await?;
        let implicit = self.implicit_signal(&recent, input).await;
        let mut context_snapshot = serde_json::json!({
            "agent_id": agent_key,
            "retrieval_item_ids": ctx.retrieval.items.iter().map(|i| i.memory.id).collect::<Vec<_>>(),
            "goal_ids": ctx.retrieval.active_goals.iter().map(|g| g.id).collect::<Vec<_>>(),
            "graph_fact_ids": ctx.graph_fact_ids,
            "graphiti_ingest": graphiti_ingest,
            "graphiti_degraded": ctx.graphiti_degraded,
            "external_agent": external_agent,
        });
        tag_interaction(&mut context_snapshot, implicit.as_ref());

        let turn_number = self.turn_store.next_turn_number(scope, session_id).await?;
        let turn = self
            .turn_store
            .insert_turn(
                scope,
                InsertTurn {
                    id: None,
                    session_id,
                    turn_number,
                    input: input.to_string(),
                    modality: modality.to_string(),
                    mode: ctx.mode.as_str().to_string(),
                    mode_confidence: ctx.mode_confidence,
                    system_prompt_hash: ctx.dynamic_prompt_hash.clone(),
                    retrieval_query_id: ctx.retrieval_query_id,
                    restructuring_state: restructuring_state.clone(),
                    profile_version,
                    context_snapshot: context_snapshot.clone(),
                },
            )
            .await?;

        self.turn_store
            .update_turn_response(scope, turn.id, response)
            .await?;

        self.distill_and_persist(scope, &turn, response).await?;
        self.record_implicit(scope, session_id, turn.id, implicit)
            .await;

        if self.config.graphiti_url.is_some() && self.config.graphiti_ingest_enabled {
            maybe_spawn_ingest(
                self.graph_context.clone(),
                scope.graphiti_group_id().into_owned(),
                turn.id,
                input.to_string(),
                response.to_string(),
                turn.created_at,
                self.system_one.clone(),
            );
        }

        let _ = enqueue_training_row(
            self.memory_store.pool(),
            turn.id,
            serde_json::json!({
                "agent_id": agent_key,
                "input": input,
                "mode": ctx.mode.as_str(),
                "profile_version": profile_version,
                "response": response,
                "retrieval_query_id": ctx.retrieval_query_id,
                "system_prompt_hash": ctx.dynamic_prompt_hash,
                "external_agent": external_agent,
            }),
        )
        .await;

        Ok(turn)
    }

    fn build_retriever(&self) -> MemoryRetriever {
        let retriever = if let Some(warm) = &self.warm_cache {
            MemoryRetriever::with_warm(
                self.memory_store.clone(),
                self.vector_index.clone(),
                self.hot_cache.clone(),
                warm.clone(),
            )
        } else {
            MemoryRetriever::new(
                self.memory_store.clone(),
                self.vector_index.clone(),
                self.hot_cache.clone(),
            )
        };
        retriever.with_system_one(self.system_one.clone())
    }

    async fn fetch_recent_turns(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<Vec<TurnRecord>, PorqueError> {
        let mut recent = self
            .turn_store
            .list_recent_turns(scope, session_id, RECENT_TURN_LIMIT)
            .await?;
        recent.reverse();
        Ok(recent)
    }

    fn retrieve_opts_for_session(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        lexical_snippet: Option<&str>,
    ) -> RetrieveOpts {
        RetrieveOpts {
            redis_hint_key: Some(session_hint_cache_key(scope, session_id)),
            profile_cache_key: self
                .warm_cache
                .as_ref()
                .map(|_| session_profile_cache_key(scope, session_id)),
            goals_cache_key: self
                .warm_cache
                .as_ref()
                .map(|_| session_goals_cache_key(scope, session_id)),
            lexical_fallback_snippet: lexical_snippet.map(str::to_string),
            include_non_stable_memories: true,
            redis_hints_degraded_ok: true,
            ..RetrieveOpts::default()
        }
    }

    pub async fn process_turn(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        req: CreateTurnRequest,
    ) -> Result<TurnResponse, PorqueError> {
        if !self.config.turns_enabled {
            return Err(PorqueError::TurnsDisabled);
        }
        let llm = self.llm.as_ref().ok_or(PorqueError::TurnsDisabled)?;

        self.turn_store.get_session(scope, session_id).await?;
        let agent_key = scope.as_db_key();

        let retrieval_query_id = Uuid::new_v4();
        let (mode_result, query_vector) = tokio::join!(
            detect_mode_with_system_one(&req.input, &req.modality, self.system_one.as_ref()),
            self.embedder.embed(&req.input)
        );
        let query_vector = query_vector?;
        let mode_result = mode_result?;
        let query = RetrievalQuery {
            query_vector,
            embedding_source_text: req.input.clone(),
            temporal_anchor: Utc::now(),
            mode: Some(mode_result.mode.as_str().to_string()),
            topic_domain: None,
            active_projects: req.active_projects.clone(),
            active_goal_ids: req.active_goal_ids.clone(),
            explicit_instruction: req.explicit_instruction.clone(),
            pattern_conflict_delta_threshold: 0.08,
        };

        let retrieve_opts = self.retrieve_opts_for_session(scope, session_id, None);
        let retriever = self.build_retriever();

        let mut recent = self
            .turn_store
            .list_recent_turns(scope, session_id, RECENT_TURN_LIMIT)
            .await?;
        recent.reverse();

        let graph_messages = messages_for_turn(&recent, &req.input);
        let group_id = scope.graphiti_group_id().into_owned();
        let max_facts = self.config.graphiti_max_facts;
        let graph_client = self.graph_context.clone();

        let retrieve_fut = retriever.retrieve(
            scope,
            &query,
            retrieval_query_id,
            Some(session_id),
            retrieve_opts,
        );
        let graph_fut = graph_client.fetch_context(&group_id, &graph_messages, max_facts);

        let (retrieve_result, graph_snapshot) = tokio::join!(retrieve_fut, graph_fut);
        let (retrieval, _logs) = retrieve_result?;
        let graph_context_md = format_graph_context_markdown(&graph_snapshot);
        let graph_fact_ids: Vec<String> = graph_snapshot
            .facts
            .iter()
            .map(|f| f.uuid.clone())
            .collect();
        let graphiti_degraded = match &graph_snapshot.degraded {
            crate::graphiti::GraphContextDegraded::None => None,
            crate::graphiti::GraphContextDegraded::Error { detail } => Some(detail.clone()),
        };

        let restructuring_domains =
            active_restructuring_domains(self.memory_store.pool(), scope).await?;
        let restructuring_md = restructuring_supplement_md(&retrieval, &restructuring_domains);

        let harness_md = self.build_harness_prompt_section(scope).await?;

        let assembled = assemble(PromptHarnessInput {
            mode: mode_result.mode,
            retrieval: &retrieval,
            recent_turns: &recent,
            user_input: &req.input,
            explicit_instruction: req.explicit_instruction.as_deref(),
            graph_context_md: Some(graph_context_md.as_str()).filter(|s| !s.is_empty()),
            restructuring_md: restructuring_md.as_deref(),
            harness_md: Some(harness_md.as_str()).filter(|s| !s.is_empty()),
        });

        let history: Vec<ChatMessage> = recent
            .iter()
            .flat_map(|t| {
                let mut msgs = vec![ChatMessage::text("user", t.input.clone())];
                if let Some(resp) = &t.response {
                    msgs.push(ChatMessage::text("assistant", resp.clone()));
                }
                msgs
            })
            .collect();

        let outcome = llm
            .complete_turn(&assembled.system_prompt, &history, &req.input)
            .await?;
        let response = outcome.content.unwrap_or_default();

        let turn_number = self.turn_store.next_turn_number(scope, session_id).await?;
        let profile_version = retrieval.profile_snapshot.as_ref().map(|p| p.version);
        let restructuring_state = serde_json::json!({
            "domains": restructuring_domains,
            "mode_features": mode_result.features,
        });
        let graphiti_ingest =
            if self.config.graphiti_url.is_some() && self.config.graphiti_ingest_enabled {
                "queued"
            } else if self.config.graphiti_url.is_some() {
                "skipped"
            } else {
                "disabled"
            };
        let implicit = self.implicit_signal(&recent, &req.input).await;
        let mut context_snapshot = serde_json::json!({
            "agent_id": agent_key,
            "retrieval_item_ids": retrieval.items.iter().map(|i| i.memory.id).collect::<Vec<_>>(),
            "goal_ids": retrieval.active_goals.iter().map(|g| g.id).collect::<Vec<_>>(),
            "graph_fact_ids": graph_fact_ids,
            "graphiti_ingest": graphiti_ingest,
            "graphiti_degraded": graphiti_degraded,
        });
        tag_interaction(&mut context_snapshot, implicit.as_ref());

        let turn = self
            .turn_store
            .insert_turn(
                scope,
                InsertTurn {
                    id: None,
                    session_id,
                    turn_number,
                    input: req.input.clone(),
                    modality: req.modality.clone(),
                    mode: mode_result.mode.as_str().to_string(),
                    mode_confidence: mode_result.confidence,
                    system_prompt_hash: assembled.system_prompt_hash.clone(),
                    retrieval_query_id,
                    restructuring_state: restructuring_state.clone(),
                    profile_version,
                    context_snapshot: context_snapshot.clone(),
                },
            )
            .await?;

        self.turn_store
            .update_turn_response(scope, turn.id, &response)
            .await?;

        self.distill_and_persist(scope, &turn, &response).await?;
        self.record_implicit(scope, session_id, turn.id, implicit)
            .await;

        if self.config.graphiti_url.is_some() && self.config.graphiti_ingest_enabled {
            maybe_spawn_ingest(
                self.graph_context.clone(),
                group_id,
                turn.id,
                req.input.clone(),
                response.clone(),
                turn.created_at,
                self.system_one.clone(),
            );
        }

        let _ = enqueue_training_row(
            self.memory_store.pool(),
            turn.id,
            serde_json::json!({
                "agent_id": agent_key,
                "input": req.input,
                "mode": mode_result.mode.as_str(),
                "profile_version": profile_version,
                "response": response,
                "retrieval_query_id": retrieval_query_id,
                "system_prompt_hash": assembled.system_prompt_hash,
            }),
        )
        .await;

        Ok(TurnResponse {
            turn_id: turn.id,
            session_id,
            turn_number,
            mode: mode_result.mode,
            mode_confidence: mode_result.confidence,
            response,
            retrieval_query_id,
            profile_version,
        })
    }

    async fn implicit_signal(&self, recent: &[TurnRecord], input: &str) -> Option<ImplicitSignal> {
        let previous = recent
            .iter()
            .rev()
            .find_map(|turn| turn.response.as_deref());
        classify_interaction(self.system_one.as_ref(), previous.unwrap_or(""), input).await
    }

    async fn record_implicit(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        turn_id: Uuid,
        implicit: Option<ImplicitSignal>,
    ) {
        let Some(found) = implicit else {
            return;
        };
        if let Err(error) = self
            .feedback
            .record_signal(scope, found.into_request(session_id, turn_id))
            .await
        {
            tracing::warn!(%error, "interaction signal skipped");
        }
    }

    async fn distill_and_persist(
        &self,
        scope: &AgentScope,
        turn: &TurnRecord,
        response: &str,
    ) -> Result<(), PorqueError> {
        if !distill_should_persist(self.system_one.as_ref(), &turn.input, response).await {
            tracing::info!(turn_id = %turn.id, "distill: skipped persist");
            return Ok(());
        }
        let distilled = distill_turn_with_fallback(self.llm.as_ref(), &turn.input, response).await;
        self.persist_distilled_turn(scope, turn, distilled).await
    }

    async fn persist_distilled_turn(
        &self,
        scope: &AgentScope,
        turn: &TurnRecord,
        distilled: TurnDistillation,
    ) -> Result<(), PorqueError> {
        let label = format!("Turn {} summary", turn.turn_number);
        let (interaction_payload, enqueue_index) =
            self.embedding_payload_or_skip(&distilled.summary).await;

        PorqueMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            scope,
            UpsertMemory {
                id: None,
                content: distilled.summary.clone(),
                summary: Some(label),
                memory_type: MemoryType::Interaction,
                valid_from: Some(turn.created_at),
                valid_until: None,
                confidence: distilled.confidence,
                importance: distilled.importance,
                applies_when: None,
                projects: vec![],
                domain: distilled.domain.clone(),
                supersedes_id: None,
                source_turn_id: Some(turn.id),
                state: "stable".into(),
                qdrant_payload: interaction_payload,
                enqueue_index,
            },
        )
        .await?;

        let keep = facts_should_persist(self.system_one.as_ref(), &distilled.facts).await;
        for (i, fact) in distilled.facts.iter().enumerate() {
            if keep
                .as_ref()
                .is_some_and(|flags| flags.get(i) == Some(&false))
            {
                tracing::info!(turn_id = %turn.id, "distill: skipped fact");
                continue;
            }
            self.persist_distilled_fact(scope, turn, fact).await?;
        }

        for pattern in &distilled.patterns {
            self.persist_distilled_pattern(scope, turn, pattern).await?;
        }

        if drain_memory_outbox_with_embedder(
            self.memory_store.as_ref(),
            self.vector_index.as_ref(),
            self.embedder.as_ref(),
            64,
        )
        .await
        .is_err()
        {
            tracing::warn!("memory index drain degraded; pending rows will retry");
        }

        Ok(())
    }

    async fn persist_distilled_fact(
        &self,
        scope: &AgentScope,
        turn: &TurnRecord,
        fact: &DistilledFact,
    ) -> Result<(), PorqueError> {
        if fact_matches_any_unproven_idea(
            self.idea_store.as_ref(),
            self.embedder.as_ref(),
            self.system_one.as_ref(),
            scope,
            fact,
        )
        .await
        {
            tracing::info!(
                turn_id = %turn.id,
                scope = %scope.as_db_key(),
                "distill: skipped fact closely matching an unproven idea"
            );
            return Ok(());
        }

        let domain = fact.domain.clone().unwrap_or_else(|| "general".to_string());

        if let Some(existing) = self
            .memory_store
            .find_matching_active_fact(scope, &domain, &fact.content)
            .await?
        {
            let _ = existing;
            return Ok(());
        }

        if let Ok(recent) = self
            .memory_store
            .recent_active_facts(scope, &domain, 8)
            .await
        {
            if let Some((_, content)) = recent.iter().max_by(|a, b| {
                lexical_overlap(&fact.content, &a.1)
                    .partial_cmp(&lexical_overlap(&fact.content, &b.1))
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                if lexical_overlap(&fact.content, content) >= 0.25
                    && fact_is_near_duplicate(self.system_one.as_ref(), fact, content).await
                {
                    tracing::info!(turn_id = %turn.id, "distill: skipped near-duplicate fact");
                    return Ok(());
                }
            }
        }

        let (payload, enqueue_index) = self.embedding_payload_or_skip(&fact.content).await;

        PorqueMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            scope,
            UpsertMemory {
                id: None,
                content: fact.content.clone(),
                summary: fact.summary.clone(),
                memory_type: MemoryType::Fact,
                valid_from: Some(turn.created_at),
                valid_until: None,
                confidence: fact.confidence,
                importance: fact.importance,
                applies_when: None,
                projects: vec![],
                domain: Some(domain),
                supersedes_id: None,
                source_turn_id: Some(turn.id),
                state: "stable".into(),
                qdrant_payload: payload,
                enqueue_index,
            },
        )
        .await?;
        Ok(())
    }

    async fn persist_distilled_pattern(
        &self,
        scope: &AgentScope,
        turn: &TurnRecord,
        pattern: &DistilledPattern,
    ) -> Result<(), PorqueError> {
        let (payload, enqueue_index) = self.embedding_payload_or_skip(&pattern.content).await;

        PorqueMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            scope,
            UpsertMemory {
                id: None,
                content: pattern.content.clone(),
                summary: pattern.summary.clone(),
                memory_type: MemoryType::Pattern,
                valid_from: Some(turn.created_at),
                valid_until: None,
                confidence: pattern.confidence,
                importance: pattern.importance,
                applies_when: Some(
                    serde_json::to_value(&pattern.applies_when)
                        .map_err(|e| PorqueError::Memory(PorqueMemoryError::SerdeJson(e)))?,
                ),
                projects: vec![],
                domain: pattern.domain.clone(),
                supersedes_id: None,
                source_turn_id: Some(turn.id),
                state: "stable".into(),
                qdrant_payload: payload,
                enqueue_index,
            },
        )
        .await?;
        Ok(())
    }

    async fn embedding_payload_or_skip(&self, text: &str) -> (serde_json::Value, bool) {
        match self.embedding_payload(text).await {
            Ok(payload) => (payload, true),
            Err(_) => (serde_json::json!({}), false),
        }
    }

    async fn embedding_payload(&self, text: &str) -> Result<serde_json::Value, PorqueError> {
        let embedding = self
            .embedder
            .embed(text)
            .await
            .map_err(|e| PorqueError::Memory(PorqueMemoryError::InvalidState(e.to_string())))?;
        Ok(serde_json::json!({
            "embedding": embedding.iter().map(|v| *v as f64).collect::<Vec<_>>()
        }))
    }

    async fn build_harness_prompt_section(
        &self,
        scope: &AgentScope,
    ) -> Result<String, PorqueError> {
        let pool = self.memory_store.pool();
        let lessons = crate::consolidation::refine::list_active_lessons(pool, scope, 12).await?;
        let playbooks = crate::consolidation::refine::list_active_playbooks(pool, scope).await?;
        Ok(crate::consolidation::refine::format_harness_prompt_section(
            &lessons, &playbooks, 3_000,
        ))
    }

    /// Propose harness refinements from recent session turns (does not apply).
    pub async fn refine_propose(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        window: Option<i64>,
    ) -> Result<crate::consolidation::RefineProposal, PorqueError> {
        let llm = self.refine_llm()?;
        crate::consolidation::refine::propose(
            self.memory_store.pool(),
            self.turn_store.clone(),
            &llm,
            scope,
            session_id,
            window,
        )
        .await
    }

    /// Apply a pending refine proposal (or the latest pending if `proposal_id` is None).
    pub async fn refine_apply(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        proposal_id: Option<Uuid>,
    ) -> Result<crate::consolidation::RefineApplyResult, PorqueError> {
        crate::consolidation::refine::apply_pending(
            self.memory_store.as_ref(),
            self.memory_store.pool(),
            scope,
            session_id,
            proposal_id,
            Some(self.embedder.as_ref()),
        )
        .await
    }

    pub async fn refine_undo(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<Option<Uuid>, PorqueError> {
        crate::consolidation::refine::undo(self.memory_store.pool(), scope, session_id).await
    }

    pub async fn refine_status(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<crate::consolidation::RefineStatus, PorqueError> {
        crate::consolidation::refine::status(self.memory_store.pool(), scope, session_id).await
    }

    fn refine_llm(&self) -> Result<LlmClient, PorqueError> {
        LlmClient::from_config(&self.config)
    }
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
mod tests {
    use uuid::Uuid;

    use super::{
        fact_matches_any_unproven_idea, session_goals_cache_key, session_hint_cache_key,
        session_profile_cache_key,
    };
    use crate::embedder::LexicalNoopEmbedder;
    use crate::ideas::{
        IdeaStatus, IdeaStore, IdeaTestStatus, IdeaUserOutcome, InMemoryIdeaStore, NewIdeaRecord,
    };
    use crate::memory::DistilledFact;
    use crate::scope::{AgentId, AgentScope};

    #[tokio::test]
    async fn persist_fact_wall_skips_unproven_ideas_across_owner_and_chief_until_confirmed() {
        let store = InMemoryIdeaStore::new();
        let run = store
            .create_run(&AgentScope::Owner, "caching")
            .await
            .unwrap();
        let idea = store
            .insert_idea(
                &AgentScope::Owner,
                NewIdeaRecord {
                    run_id: run.id,
                    claim: "Count-min sketch pruning reduces redundant search rounds".into(),
                    mechanism: "Maintain a count-min sketch of visited concepts".into(),
                    is_wild: false,
                    is_code: false,
                    novelty_rationale: "novel".into(),
                    sources: vec![],
                    closest_match: None,
                    status: IdeaStatus::Selected,
                    rejection_reason: None,
                    test_status: IdeaTestStatus::UserTestProvided,
                    evidence: "run benchmark".into(),
                    embedding: vec![1.0, 0.0, 0.0, 0.0],
                },
            )
            .await
            .unwrap();

        let embedder = LexicalNoopEmbedder::new(4);
        let chief_fact = DistilledFact {
            content: "Count-min sketch pruning reduces redundant search rounds".into(),
            summary: None,
            domain: Some("search".into()),
            confidence: 0.7,
            importance: 0.6,
        };

        // Chief reply echoing an unproven Owner idea must be blocked from memory facts.
        assert!(
            fact_matches_any_unproven_idea(
                &store,
                &embedder,
                None,
                &AgentScope::Chief,
                &chief_fact
            )
            .await
        );

        // Bots do not read Owner ideas.
        let bot = AgentScope::Bot(AgentId::new("scout-1").unwrap());
        assert!(!fact_matches_any_unproven_idea(&store, &embedder, None, &bot, &chief_fact).await);

        // Once the user confirms the idea, it is no longer unproven.
        store
            .record_outcome(
                &AgentScope::Owner,
                idea.id,
                IdeaUserOutcome::Confirmed,
                None,
            )
            .await
            .unwrap();
        assert!(
            !fact_matches_any_unproven_idea(
                &store,
                &embedder,
                None,
                &AgentScope::Chief,
                &chief_fact
            )
            .await
        );
    }

    #[test]
    fn redis_cache_keys_are_scoped_disjoint_and_lack_double_porque_prefix() {
        let sid = Uuid::nil();
        let owner = AgentScope::Owner;
        let chief = AgentScope::Chief;
        let bot = AgentScope::Bot(AgentId::new("scout-1").unwrap());

        for scope in [&owner, &chief, &bot] {
            let hint = session_hint_cache_key(scope, sid);
            let profile = session_profile_cache_key(scope, sid);
            let goals = session_goals_cache_key(scope, sid);

            assert!(!hint.starts_with("porque:"));
            assert!(!profile.starts_with("porque:"));
            assert!(!goals.starts_with("porque:"));
            assert!(hint.starts_with(scope.as_db_key().as_ref()));
            assert!(profile.starts_with(scope.as_db_key().as_ref()));
            assert!(goals.starts_with(scope.as_db_key().as_ref()));
        }

        assert_ne!(
            session_hint_cache_key(&owner, sid),
            session_hint_cache_key(&chief, sid)
        );
        assert_ne!(
            session_hint_cache_key(&owner, sid),
            session_hint_cache_key(&bot, sid)
        );
        assert_ne!(
            session_profile_cache_key(&chief, sid),
            session_profile_cache_key(&bot, sid)
        );
    }
}
