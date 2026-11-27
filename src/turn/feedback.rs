//! Feedback handling: reinforce pathways and pattern candidates.

use std::sync::Arc;
use uuid::Uuid;

use crate::memory::reinforcement::reinforce_pathway;
use crate::memory::{MemoryType, PathwayOutcome};
use crate::scope::AgentScope;
use crate::storage::{
    InsertFeedback, InsertSuccessorHint, PorqueMemoryStore, PostgresMemoryStore, TurnStore,
    UpsertMemory,
};
use crate::turn::types::{FeedbackRecord, SubmitFeedbackRequest, TurnRecord};
use crate::PorqueMemoryError;

pub struct FeedbackHandler {
    turn_store: Arc<dyn TurnStore>,
    memory_store: Arc<PostgresMemoryStore>,
}

impl FeedbackHandler {
    pub fn new(turn_store: Arc<dyn TurnStore>, memory_store: Arc<PostgresMemoryStore>) -> Self {
        Self {
            turn_store,
            memory_store,
        }
    }

    pub async fn submit(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        turn_id: Uuid,
        req: SubmitFeedbackRequest,
    ) -> Result<FeedbackRecord, PorqueMemoryError> {
        self.turn_store.get_session(scope, session_id).await?;
        let turn = self.turn_store.get_turn(scope, turn_id).await?;
        if turn.session_id != session_id {
            return Err(PorqueMemoryError::Conflict(
                "turn does not belong to session".into(),
            ));
        }

        let is_correction = req.signal.eq_ignore_ascii_case("correction");
        let record = self
            .turn_store
            .insert_feedback(
                scope,
                InsertFeedback {
                    id: None,
                    turn_id,
                    source: req.source.clone(),
                    target: req.target.clone(),
                    signal: req.signal.clone(),
                    confidence: req.confidence,
                    domain: req.domain.clone(),
                    payload: req.payload.clone(),
                },
            )
            .await?;

        if is_correction {
            self.apply_correction(scope, &turn, &req).await?;
        }

        Ok(record)
    }

    async fn apply_correction(
        &self,
        scope: &AgentScope,
        turn: &TurnRecord,
        req: &SubmitFeedbackRequest,
    ) -> Result<(), PorqueMemoryError> {
        let correction_text = req
            .payload
            .get("correction")
            .and_then(|v| v.as_str())
            .unwrap_or(&turn.input)
            .to_string();

        let memory_id = PorqueMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            scope,
            UpsertMemory {
                id: None,
                content: correction_text.clone(),
                summary: Some(format!("User correction on turn {}", turn.turn_number)),
                memory_type: MemoryType::Interaction,
                valid_from: Some(turn.created_at),
                valid_until: None,
                confidence: 0.9,
                importance: 0.7,
                applies_when: None,
                projects: vec![],
                domain: req.domain.clone(),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: serde_json::json!({}),
                enqueue_index: false,
            },
        )
        .await?;

        reinforce_pathway(
            self.memory_store.as_ref(),
            scope,
            memory_id,
            PathwayOutcome::RetrievedCorrected,
            Some(InsertSuccessorHint {
                content: correction_text,
                summary: Some("successor from explicit correction".into()),
            }),
            Some(turn.retrieval_query_id),
            Some(turn.session_id),
        )
        .await?;

        Ok(())
    }
}
