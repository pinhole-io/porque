//! Feedback handling: store interaction signals and update memory.

use std::sync::Arc;

use uuid::Uuid;

use crate::embedder::PorqueEmbedder;
use crate::memory::reinforcement::reinforce_pathway;
use crate::memory::{ContextCondition, MemoryType, PathwayOutcome};
use crate::scope::AgentScope;
use crate::storage::{
    InsertFeedback, InsertSuccessorHint, PorqueMemoryStore, PostgresMemoryStore, TurnStore,
    UpsertMemory,
};
use crate::turn::signals::{
    denial_is_boundary, CommandScope, InteractionSignalKind, RecordSignalRequest, SignalDetector,
};
use crate::turn::types::{FeedbackRecord, SubmitFeedbackRequest, TurnRecord};
use crate::PorqueMemoryError;

struct MemoryDraft {
    content: String,
    summary: Option<String>,
    memory_type: MemoryType,
    confidence: f32,
    importance: f32,
    applies_when: Option<ContextCondition>,
}

const MAX_REINFORCE_IDS: usize = 32;

pub struct FeedbackHandler {
    turn_store: Arc<dyn TurnStore>,
    memory_store: Arc<PostgresMemoryStore>,
    embedder: Arc<dyn PorqueEmbedder>,
}

impl FeedbackHandler {
    pub fn new(
        turn_store: Arc<dyn TurnStore>,
        memory_store: Arc<PostgresMemoryStore>,
        embedder: Arc<dyn PorqueEmbedder>,
    ) -> Self {
        Self {
            turn_store,
            memory_store,
            embedder,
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

        if let Some(mut request) = RecordSignalRequest::from_legacy(session_id, turn_id, &req) {
            if matches!(request.kind, InteractionSignalKind::Correction { ref text, .. } if text.is_empty())
            {
                if let InteractionSignalKind::Correction { text, .. } = &mut request.kind {
                    *text = crate::turn::clip_field(&turn.input);
                }
            }
            return self.record_signal(scope, request).await;
        }

        self.insert_row(
            scope,
            InsertFeedback {
                id: None,
                session_id,
                turn_id: Some(turn_id),
                source: crate::turn::clip_field(&req.source),
                target: crate::turn::clip_field(&req.target),
                signal: crate::turn::clip_field(&req.signal),
                category: None,
                detected_by: SignalDetector::Explicit.as_str().into(),
                confidence: req.confidence,
                severity: req.confidence.clamp(0.0, 1.0),
                domain: req.domain,
                payload: req.payload,
            },
        )
        .await
    }

    pub async fn record_signal(
        &self,
        scope: &AgentScope,
        request: RecordSignalRequest,
    ) -> Result<FeedbackRecord, PorqueMemoryError> {
        let request = RecordSignalRequest {
            kind: request.kind.normalized(),
            source: crate::turn::clip_field(&request.source),
            target: crate::turn::clip_field(&request.target),
            domain: request
                .domain
                .as_deref()
                .map(crate::turn::clip_field)
                .filter(|d| !d.is_empty()),
            ..request
        };
        request.validate()?;
        let record = self
            .insert_row(
                scope,
                InsertFeedback {
                    id: None,
                    session_id: request.session_id,
                    turn_id: request.turn_id,
                    source: request.source.clone(),
                    target: request.target.clone(),
                    signal: request.kind.signal_name().into(),
                    category: request.kind.category_name().map(str::to_string),
                    detected_by: request.detector.as_str().into(),
                    confidence: request.confidence,
                    severity: request.severity.clamp(0.0, 1.0),
                    domain: request.domain.clone(),
                    payload: request.kind.payload(),
                },
            )
            .await?;
        self.apply_effects(scope, &request).await?;
        Ok(record)
    }

    async fn insert_row(
        &self,
        scope: &AgentScope,
        row: InsertFeedback,
    ) -> Result<FeedbackRecord, PorqueMemoryError> {
        self.turn_store.insert_feedback(scope, row).await
    }

    async fn apply_effects(
        &self,
        scope: &AgentScope,
        request: &RecordSignalRequest,
    ) -> Result<(), PorqueMemoryError> {
        match &request.kind {
            InteractionSignalKind::Correction { category, text } => {
                let memory_id = self
                    .write_memory(
                        scope,
                        request,
                        MemoryDraft {
                            content: text.clone(),
                            summary: Some(format!("User correction ({})", category.as_str())),
                            memory_type: MemoryType::Interaction,
                            confidence: 0.9,
                            importance: 0.8,
                            applies_when: None,
                        },
                    )
                    .await?;
                let turn = self.load_turn(scope, request.turn_id).await?;
                reinforce_pathway(
                    self.memory_store.as_ref(),
                    scope,
                    memory_id,
                    PathwayOutcome::RetrievedCorrected,
                    Some(InsertSuccessorHint {
                        content: text.clone(),
                        summary: Some("successor from explicit correction".into()),
                    }),
                    turn.as_ref().map(|t| t.retrieval_query_id),
                    Some(request.session_id),
                )
                .await?;
                if category.learns_pattern() {
                    self.write_memory(
                        scope,
                        request,
                        MemoryDraft {
                            content: text.clone(),
                            summary: Some("Preference learned from a correction".into()),
                            memory_type: MemoryType::Pattern,
                            confidence: 0.7,
                            importance: 0.65,
                            applies_when: Some(preference_condition(request.domain.as_deref())),
                        },
                    )
                    .await?;
                }
            }
            InteractionSignalKind::CommandDenied {
                tool,
                resource,
                scope: command_scope,
                reason,
            } => {
                let prior = self
                    .turn_store
                    .count_matching_denials(scope, tool, resource.as_deref().unwrap_or(""))
                    .await?;
                let prior = prior.saturating_sub(1);
                let boundary = denial_is_boundary(*command_scope, prior);
                let content =
                    denial_text(tool, resource.as_deref(), *command_scope, reason.as_deref());
                let memory_type = if boundary {
                    MemoryType::Pattern
                } else {
                    MemoryType::Interaction
                };
                let importance = if boundary { 0.75 } else { 0.45 };
                self.write_memory(
                    scope,
                    request,
                    MemoryDraft {
                        content,
                        summary: Some("User denied a command".into()),
                        memory_type,
                        confidence: 0.85,
                        importance,
                        applies_when: boundary
                            .then(|| preference_condition(request.domain.as_deref())),
                    },
                )
                .await?;
            }
            InteractionSignalKind::CommandApproved {
                tool,
                resource,
                scope: command_scope,
            } => {
                if !matches!(command_scope, CommandScope::Once) {
                    let content = format!(
                        "The user approved `{tool}` for {} on {}.",
                        command_scope.as_str(),
                        resource.as_deref().unwrap_or("the default resource")
                    );
                    self.write_memory(
                        scope,
                        request,
                        MemoryDraft {
                            content,
                            summary: Some("Standing command approval".into()),
                            memory_type: MemoryType::Pattern,
                            confidence: 0.8,
                            importance: 0.6,
                            applies_when: Some(preference_condition(request.domain.as_deref())),
                        },
                    )
                    .await?;
                }
            }
            InteractionSignalKind::MessageIgnored { .. }
            | InteractionSignalKind::TurnCancelled { .. } => {
                self.mark_unused(scope, request).await?;
            }
            InteractionSignalKind::ExplicitPositive | InteractionSignalKind::ExplicitNegative => {}
        }
        Ok(())
    }

    async fn mark_unused(
        &self,
        scope: &AgentScope,
        request: &RecordSignalRequest,
    ) -> Result<(), PorqueMemoryError> {
        let Some(turn) = self.load_turn(scope, request.turn_id).await? else {
            return Ok(());
        };
        let mut ids = retrieval_ids(&turn);
        ids.truncate(MAX_REINFORCE_IDS);
        for memory_id in ids {
            if reinforce_pathway(
                self.memory_store.as_ref(),
                scope,
                memory_id,
                PathwayOutcome::RetrievedUnused,
                None,
                Some(turn.retrieval_query_id),
                Some(request.session_id),
            )
            .await
            .is_err()
            {
                tracing::warn!(%memory_id, "unused reinforcement skipped");
            }
        }
        Ok(())
    }

    async fn load_turn(
        &self,
        scope: &AgentScope,
        turn_id: Option<Uuid>,
    ) -> Result<Option<TurnRecord>, PorqueMemoryError> {
        let Some(turn_id) = turn_id else {
            return Ok(None);
        };
        Ok(Some(self.turn_store.get_turn(scope, turn_id).await?))
    }

    async fn write_memory(
        &self,
        scope: &AgentScope,
        request: &RecordSignalRequest,
        draft: MemoryDraft,
    ) -> Result<Uuid, PorqueMemoryError> {
        let (payload, enqueue_index) = self.index_payload(&draft.content).await;
        let applies_when = draft
            .applies_when
            .map(|condition| serde_json::to_value(&condition))
            .transpose()?;
        PorqueMemoryStore::upsert_memory(
            self.memory_store.as_ref(),
            scope,
            UpsertMemory {
                id: None,
                content: draft.content,
                summary: draft.summary,
                memory_type: draft.memory_type,
                valid_from: Some(chrono::Utc::now()),
                valid_until: None,
                confidence: draft.confidence,
                importance: draft.importance,
                applies_when,
                projects: vec![],
                domain: request.domain.clone(),
                supersedes_id: None,
                source_turn_id: request.turn_id,
                state: "stable".into(),
                qdrant_payload: payload,
                enqueue_index,
            },
        )
        .await
    }

    async fn index_payload(&self, text: &str) -> (serde_json::Value, bool) {
        match self.embedder.embed(text).await {
            Ok(embedding) => (
                serde_json::json!({
                    "embedding": embedding.iter().map(|v| *v as f64).collect::<Vec<_>>()
                }),
                true,
            ),
            Err(_) => (serde_json::json!({}), false),
        }
    }
}

fn preference_condition(domain: Option<&str>) -> ContextCondition {
    ContextCondition {
        domains: domain.map(|d| vec![d.to_string()]).unwrap_or_default(),
        preference_group: Some("interaction_signal".into()),
        ..ContextCondition::default()
    }
}

fn denial_text(
    tool: &str,
    resource: Option<&str>,
    scope: CommandScope,
    reason: Option<&str>,
) -> String {
    let resource = resource.unwrap_or("the default resource");
    match reason {
        Some(reason) if !reason.is_empty() => format!(
            "The user denied `{tool}` for {} on {resource}. Reason: {reason}",
            scope.as_str()
        ),
        _ => format!(
            "The user denied `{tool}` for {} on {resource}.",
            scope.as_str()
        ),
    }
}

fn retrieval_ids(turn: &TurnRecord) -> Vec<Uuid> {
    turn.context_snapshot
        .get("retrieval_item_ids")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str())
                .filter_map(|s| Uuid::parse_str(s).ok())
                .collect()
        })
        .unwrap_or_default()
}
