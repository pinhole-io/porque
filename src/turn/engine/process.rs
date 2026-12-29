use super::*;

impl TurnEngine {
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

    pub(super) async fn persist_distilled_turn(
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
}
