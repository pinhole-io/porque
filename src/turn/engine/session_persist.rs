use super::*;

impl TurnEngine {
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

    pub(super) fn retrieve_opts_for_session(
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

    pub(super) async fn distill_and_persist(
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

    pub(super) async fn persist_distilled_fact(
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

    pub(super) async fn persist_distilled_pattern(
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

    pub(super) async fn embedding_payload_or_skip(&self, text: &str) -> (serde_json::Value, bool) {
        match self.embedding_payload(text).await {
            Ok(payload) => (payload, true),
            Err(_) => (serde_json::json!({}), false),
        }
    }

    pub(super) async fn embedding_payload(
        &self,
        text: &str,
    ) -> Result<serde_json::Value, PorqueError> {
        let embedding = self
            .embedder
            .embed(text)
            .await
            .map_err(|e| PorqueError::Memory(PorqueMemoryError::InvalidState(e.to_string())))?;
        Ok(serde_json::json!({
            "embedding": embedding.iter().map(|v| *v as f64).collect::<Vec<_>>()
        }))
    }

    pub(super) async fn build_harness_prompt_section(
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

    pub(super) fn refine_llm(&self) -> Result<LlmClient, PorqueError> {
        LlmClient::from_config(&self.config)
    }
}
