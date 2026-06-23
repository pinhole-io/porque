//! Turn orchestration: mode detection, retrieval, prompt assembly, LLM, persistence.

use std::sync::Arc;

use chrono::Utc;
use superglue::openai::ChatMessage;
use uuid::Uuid;

use crate::config::JarvisConfig;
use crate::consolidation::restructuring::active_restructuring_domains;
use crate::embedder::JarvisEmbedder;
use crate::graphiti::{
    format_graph_context_markdown, messages_for_turn, spawn_ingest, GraphContextSource,
};
use crate::llm::LlmClient;
use crate::memory::{MemoryRetriever, MemoryType, RetrievalQuery, RetrieveOpts};
use crate::personality::{assemble, detect_mode, restructuring_supplement_md, PromptHarnessInput};
use crate::storage::{
    HotContextCache, InsertTurn, JarvisMemoryStore, MemoryVectorIndex, PostgresMemoryStore,
    TurnStore, UpsertMemory, WarmPathBlobCache,
};
use crate::training::outbox::enqueue_training_row;
use crate::JarvisError;

use super::types::{CreateTurnRequest, SessionRecord, TurnRecord, TurnResponse};

const RECENT_TURN_LIMIT: i64 = 6;

pub struct TurnEngine {
    config: JarvisConfig,
    turn_store: Arc<dyn TurnStore>,
    memory_store: Arc<PostgresMemoryStore>,
    vector_index: Arc<dyn MemoryVectorIndex>,
    hot_cache: Arc<dyn HotContextCache>,
    warm_cache: Option<Arc<dyn WarmPathBlobCache>>,
    embedder: Arc<dyn JarvisEmbedder>,
    llm: Option<LlmClient>,
    graph_context: Arc<dyn GraphContextSource>,
}

impl TurnEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: JarvisConfig,
        turn_store: Arc<dyn TurnStore>,
        memory_store: Arc<PostgresMemoryStore>,
        vector_index: Arc<dyn MemoryVectorIndex>,
        hot_cache: Arc<dyn HotContextCache>,
        warm_cache: Option<Arc<dyn WarmPathBlobCache>>,
        embedder: Arc<dyn JarvisEmbedder>,
        llm: Option<LlmClient>,
        graph_context: Arc<dyn GraphContextSource>,
    ) -> Self {
        Self {
            config,
            turn_store,
            memory_store,
            vector_index,
            hot_cache,
            warm_cache,
            embedder,
            llm,
            graph_context,
        }
    }

    pub async fn create_session(
        &self,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, JarvisError> {
        Ok(self.turn_store.create_session(None, metadata).await?)
    }

    pub async fn list_turns(&self, session_id: Uuid) -> Result<Vec<TurnRecord>, JarvisError> {
        self.turn_store.get_session(session_id).await?;
        let mut turns = self
            .turn_store
            .list_recent_turns(session_id, RECENT_TURN_LIMIT)
            .await?;
        turns.reverse();
        Ok(turns)
    }

    pub async fn process_turn(
        &self,
        session_id: Uuid,
        req: CreateTurnRequest,
    ) -> Result<TurnResponse, JarvisError> {
        if !self.config.turns_enabled {
            return Err(JarvisError::TurnsDisabled);
        }
        let llm = self.llm.as_ref().ok_or(JarvisError::TurnsDisabled)?;

        self.turn_store.get_session(session_id).await?;

        let mode_result = detect_mode(&req.input, &req.modality);
        let retrieval_query_id = Uuid::new_v4();

        let query_vector = self.embedder.embed(&req.input).await?;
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

        let session_key = session_id.to_string();
        let retrieve_opts = RetrieveOpts {
            redis_hint_key: Some(format!("jarvis:session:{session_key}:hint")),
            profile_cache_key: self
                .warm_cache
                .as_ref()
                .map(|_| format!("jarvis:session:{session_key}:profile")),
            goals_cache_key: self
                .warm_cache
                .as_ref()
                .map(|_| format!("jarvis:session:{session_key}:goals")),
            include_non_stable_memories: true,
            redis_hints_degraded_ok: true,
            ..RetrieveOpts::default()
        };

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

        let mut recent = self
            .turn_store
            .list_recent_turns(session_id, RECENT_TURN_LIMIT)
            .await?;
        recent.reverse();

        let graph_messages = messages_for_turn(&recent, &req.input);
        let group_id = session_id.to_string();
        let max_facts = self.config.graphiti_max_facts;
        let graph_client = self.graph_context.clone();

        let retrieve_fut =
            retriever.retrieve(&query, retrieval_query_id, Some(session_id), retrieve_opts);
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

        let restructuring_domains = active_restructuring_domains(self.memory_store.pool()).await?;
        let restructuring_md = restructuring_supplement_md(&retrieval, &restructuring_domains);

        let assembled = assemble(PromptHarnessInput {
            mode: mode_result.mode,
            retrieval: &retrieval,
            recent_turns: &recent,
            user_input: &req.input,
            explicit_instruction: req.explicit_instruction.as_deref(),
            graph_context_md: Some(graph_context_md.as_str()).filter(|s| !s.is_empty()),
            restructuring_md: restructuring_md.as_deref(),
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

        let turn_number = self.turn_store.next_turn_number(session_id).await?;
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
        let context_snapshot = serde_json::json!({
            "retrieval_item_ids": retrieval.items.iter().map(|i| i.memory.id).collect::<Vec<_>>(),
            "goal_ids": retrieval.active_goals.iter().map(|g| g.id).collect::<Vec<_>>(),
            "graph_fact_ids": graph_fact_ids,
            "graphiti_ingest": graphiti_ingest,
            "graphiti_degraded": graphiti_degraded,
        });

        let turn = self
            .turn_store
            .insert_turn(InsertTurn {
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
            })
            .await?;

        self.turn_store
            .update_turn_response(turn.id, &response)
            .await?;

        self.write_interaction_memory(&turn, &response).await?;

        if self.config.graphiti_url.is_some() && self.config.graphiti_ingest_enabled {
            spawn_ingest(
                self.graph_context.clone(),
                group_id,
                turn.id,
                req.input.clone(),
                response.clone(),
                turn.created_at,
            );
        }

        let _ = enqueue_training_row(
            self.memory_store.pool(),
            turn.id,
            serde_json::json!({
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

    async fn write_interaction_memory(
        &self,
        turn: &TurnRecord,
        response: &str,
    ) -> Result<(), JarvisError> {
        let summary = format!(
            "Turn {}: user asked {:?}; assistant replied (truncated).",
            turn.turn_number,
            turn.input.chars().take(80).collect::<String>()
        );
        JarvisMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            UpsertMemory {
                id: None,
                content: format!("User: {}\n\nAssistant: {}", turn.input, response),
                summary: Some(summary),
                memory_type: MemoryType::Interaction,
                valid_from: Some(turn.created_at),
                valid_until: None,
                confidence: 0.75,
                importance: 0.55,
                applies_when: None,
                projects: vec![],
                domain: None,
                supersedes_id: None,
                state: "stable".into(),
                qdrant_payload: serde_json::json!({}),
                enqueue_index: false,
            },
        )
        .await?;
        Ok(())
    }
}
