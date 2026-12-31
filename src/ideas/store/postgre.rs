use super::*;

#[async_trait]
impl IdeaStore for PostgresIdeaStore {
    async fn create_run(
        &self,
        scope: &AgentScope,
        topic: &str,
        parent_idea_id: Option<Uuid>,
    ) -> Result<IdeaRunRecord, PorqueMemoryError> {
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"INSERT INTO idea_runs (id, agent_id, topic, stage, parent_idea_id)
               VALUES ($1, $2, $3, 'pending', $4)
               RETURNING id, agent_id, topic, stage, rounds_completed, model_calls,
                         drafts_generated, filtered_out, prior_work_rejected, tests_run,
                         obvious_list, search_queries, incomplete_prior_work, decomposition,
                         sparks, parent_idea_id, error_message, created_at, updated_at, completed_at"#,
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(topic.trim())
        .bind(parent_idea_id)
        .fetch_one(&self.pool)
        .await?;
        row.into_record()
    }

    async fn get_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Option<IdeaRunRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"SELECT id, agent_id, topic, stage, rounds_completed, model_calls,
                      drafts_generated, filtered_out, prior_work_rejected, tests_run,
                      obvious_list, search_queries, incomplete_prior_work, decomposition,
                      sparks, parent_idea_id, error_message, created_at, updated_at, completed_at
                 FROM idea_runs
                WHERE id = $1 AND agent_id = $2"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .fetch_optional(&self.pool)
        .await?;
        row.map(IdeaRunSqlRow::into_record).transpose()
    }

    async fn list_runs(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRunRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"SELECT id, agent_id, topic, stage, rounds_completed, model_calls,
                      drafts_generated, filtered_out, prior_work_rejected, tests_run,
                      obvious_list, search_queries, incomplete_prior_work, decomposition,
                      sparks, parent_idea_id, error_message, created_at, updated_at, completed_at
                 FROM idea_runs
                WHERE agent_id = $1
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaRunSqlRow::into_record).collect()
    }

    async fn update_run_progress(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
        progress: UpdateRunProgress,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let obvious_json = serde_json::to_value(&progress.obvious_list)?;
        let queries_json = serde_json::to_value(&progress.search_queries)?;
        let decomposition_json = serde_json::to_value(&progress.decomposition)?;
        let sparks_json = serde_json::to_value(&progress.sparks)?;
        let res = sqlx::query(
            r#"UPDATE idea_runs
                  SET stage = $3,
                      rounds_completed = $4,
                      model_calls = $5,
                      drafts_generated = $6,
                      filtered_out = $7,
                      prior_work_rejected = $8,
                      tests_run = $9,
                      obvious_list = $10,
                      search_queries = $11,
                      incomplete_prior_work = $12,
                      decomposition = $13,
                      sparks = $14,
                      error_message = $15,
                      updated_at = NOW(),
                      completed_at = CASE WHEN $16 THEN COALESCE(completed_at, NOW()) ELSE completed_at END
                WHERE id = $1 AND agent_id = $2"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .bind(progress.stage.as_str())
        .bind(i32::try_from(progress.counts.rounds_completed).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.model_calls).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.drafts_generated).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.filtered_out).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.prior_work_rejected).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.tests_run).unwrap_or(i32::MAX))
        .bind(obvious_json)
        .bind(queries_json)
        .bind(progress.incomplete_prior_work)
        .bind(decomposition_json)
        .bind(sparks_json)
        .bind(progress.error_message)
        .bind(progress.completed)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea_run {run_id} not found in scope {}",
                agent_key
            )));
        }
        Ok(())
    }

    async fn mark_active_runs_interrupted(&self) -> Result<u64, PorqueMemoryError> {
        let res = sqlx::query(
            r#"UPDATE idea_runs
                  SET stage = 'interrupted',
                      error_message = COALESCE(error_message, 'interrupted by process restart'),
                      updated_at = NOW(),
                      completed_at = COALESCE(completed_at, NOW())
                WHERE stage NOT IN ('complete', 'interrupted', 'failed')"#,
        )
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }

    async fn insert_idea(
        &self,
        scope: &AgentScope,
        idea: NewIdeaRecord,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();
        let sources_json = serde_json::to_value(&idea.sources)?;
        let closest_json = idea
            .closest_match
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?;
        let embedding_f64: Vec<f64> = idea.embedding.iter().map(|&x| f64::from(x)).collect();
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"INSERT INTO ideas (
                   id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                   novelty_rationale, sources, closest_match, status, rejection_reason,
                   test_status, evidence, embedding, parent_idea_id
               )
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)
               RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                         novelty_rationale, sources, closest_match, status, rejection_reason,
                         test_status, evidence, embedding, user_outcome, outcome_note,
                         parent_idea_id, created_at, updated_at"#,
        )
        .bind(id)
        .bind(idea.run_id)
        .bind(agent_key.as_ref())
        .bind(idea.claim)
        .bind(idea.mechanism)
        .bind(idea.is_wild)
        .bind(idea.is_code)
        .bind(idea.novelty_rationale)
        .bind(sources_json)
        .bind(closest_json)
        .bind(idea.status.as_str())
        .bind(idea.rejection_reason)
        .bind(idea.test_status.as_str())
        .bind(idea.evidence)
        .bind(embedding_f64.as_slice())
        .bind(idea.parent_idea_id)
        .fetch_one(&self.pool)
        .await?;
        row.into_record()
    }

    async fn list_ideas_for_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      parent_idea_id, created_at, updated_at
                 FROM ideas
                WHERE run_id = $1 AND agent_id = $2
                ORDER BY created_at ASC"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn list_recent_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      parent_idea_id, created_at, updated_at
                 FROM ideas
                WHERE agent_id = $1
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn list_unproven_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      parent_idea_id, created_at, updated_at
                 FROM ideas
                WHERE agent_id = $1
                  AND status <> 'confirmed'
                  AND (user_outcome IS NULL OR user_outcome <> 'confirmed')
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn record_outcome(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        outcome: IdeaUserOutcome,
        note: Option<&str>,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let next_status = outcome_status(outcome);
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"UPDATE ideas
                  SET user_outcome = $3,
                      outcome_note = COALESCE($4, outcome_note),
                      status = $5,
                      updated_at = NOW()
                WHERE id = $1 AND agent_id = $2
                RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                          novelty_rationale, sources, closest_match, status, rejection_reason,
                          test_status, evidence, embedding, user_outcome, outcome_note,
                          parent_idea_id, created_at, updated_at"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .bind(outcome.as_str())
        .bind(note)
        .bind(next_status.as_str())
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| {
            PorqueMemoryError::Conflict(format!("idea {idea_id} not found in scope {agent_key}"))
        })?;
        row.into_record()
    }

    async fn get_idea(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
    ) -> Result<Option<IdeaRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      parent_idea_id, created_at, updated_at
                 FROM ideas
                WHERE id = $1 AND agent_id = $2"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .fetch_optional(&self.pool)
        .await?;
        row.map(IdeaSqlRow::into_record).transpose()
    }

    async fn update_idea_sources(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        sources: &[IdeaSource],
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let current = self.get_idea(scope, idea_id).await?.ok_or_else(|| {
            PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {}",
                scope.as_db_key()
            ))
        })?;
        let merged = merge_idea_sources(&current.sources, sources);
        let sources_json = serde_json::to_value(&merged)?;
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"UPDATE ideas
                  SET sources = $3,
                      updated_at = NOW()
                WHERE id = $1 AND agent_id = $2
                RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                          novelty_rationale, sources, closest_match, status, rejection_reason,
                          test_status, evidence, embedding, user_outcome, outcome_note,
                          parent_idea_id, created_at, updated_at"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .bind(sources_json)
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| {
            PorqueMemoryError::Conflict(format!("idea {idea_id} not found in scope {agent_key}"))
        })?;
        row.into_record()
    }

    async fn update_idea_novelty(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        update: IdeaNoveltyUpdate,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let current = self.get_idea(scope, idea_id).await?.ok_or_else(|| {
            PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {}",
                scope.as_db_key()
            ))
        })?;
        let rationale = if update.novelty_rationale.trim().is_empty() {
            current.novelty_rationale
        } else {
            update.novelty_rationale
        };
        let status = update.status.unwrap_or(current.status);
        let rejection_reason = update.rejection_reason.or(current.rejection_reason);
        let closest_json = update
            .closest_match
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?;
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"UPDATE ideas
                  SET closest_match = $3,
                      novelty_rationale = $4,
                      status = $5,
                      rejection_reason = $6,
                      updated_at = NOW()
                WHERE id = $1 AND agent_id = $2
                RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                          novelty_rationale, sources, closest_match, status, rejection_reason,
                          test_status, evidence, embedding, user_outcome, outcome_note,
                          parent_idea_id, created_at, updated_at"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .bind(closest_json)
        .bind(rationale)
        .bind(status.as_str())
        .bind(rejection_reason)
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| {
            PorqueMemoryError::Conflict(format!("idea {idea_id} not found in scope {agent_key}"))
        })?;
        row.into_record()
    }

    async fn insert_expansion(
        &self,
        scope: &AgentScope,
        expansion: NewIdeaExpansion,
    ) -> Result<IdeaExpansion, PorqueMemoryError> {
        if self.get_idea(scope, expansion.idea_id).await?.is_none() {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {} not found in scope {}",
                expansion.idea_id,
                scope.as_db_key()
            )));
        }
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();
        let sources_json = serde_json::to_value(&expansion.sources)?;
        let row = sqlx::query_as::<_, IdeaExpansionSqlRow>(
            r#"INSERT INTO idea_expansions (id, idea_id, agent_id, report, sources)
               VALUES ($1, $2, $3, $4, $5)
               RETURNING id, idea_id, agent_id, report, sources, created_at"#,
        )
        .bind(id)
        .bind(expansion.idea_id)
        .bind(agent_key.as_ref())
        .bind(expansion.report)
        .bind(sources_json)
        .fetch_one(&self.pool)
        .await?;
        row.into_record()
    }

    async fn list_expansions_for_idea(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
    ) -> Result<Vec<IdeaExpansion>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaExpansionSqlRow>(
            r#"SELECT id, idea_id, agent_id, report, sources, created_at
                 FROM idea_expansions
                WHERE idea_id = $1 AND agent_id = $2
                ORDER BY created_at ASC"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter()
            .map(IdeaExpansionSqlRow::into_record)
            .collect()
    }
}

pub(super) fn outcome_status(outcome: IdeaUserOutcome) -> IdeaStatus {
    match outcome {
        IdeaUserOutcome::Confirmed | IdeaUserOutcome::TestedOk => IdeaStatus::Confirmed,
        IdeaUserOutcome::Dismissed => IdeaStatus::Dismissed,
        IdeaUserOutcome::TestedFailed => IdeaStatus::Failed,
    }
}
