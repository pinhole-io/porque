use super::*;

impl TurnEngine {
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

    pub(super) async fn fetch_recent_turns(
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
}
