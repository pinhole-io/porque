use super::*;

mod memories;
mod relations;

#[async_trait]
impl PorqueMemoryStore for PostgresMemoryStore {
    async fn upsert_memory(
        &self,
        scope: &AgentScope,
        mem: UpsertMemory,
    ) -> Result<Uuid, PorqueMemoryError> {
        self.upsert_memory_impl(scope, mem).await
    }

    async fn fetch_memories(
        &self,
        scope: &AgentScope,
        ids: &[Uuid],
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, MemorySqlRow>(
            r#"SELECT * FROM memories WHERE agent_id = $1 AND id = ANY($2)"#,
        )
        .bind(agent_key.as_ref())
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(|r| r.into_record()).collect()
    }

    async fn fallback_candidates(
        &self,
        scope: &AgentScope,
        anchor: DateTime<Utc>,
        lexical: Option<&str>,
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        self.fallback_candidates_impl(scope, anchor, lexical, limit)
            .await
    }

    async fn append_retrieval_logs(
        &self,
        scope: &AgentScope,
        rows: &[RetrievalLogEntry],
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        for r in rows {
            sqlx::query(
                r#"INSERT INTO retrieval_log (
                             agent_id, retrieval_query_id, session_id, memory_id, action, scores_json)
                       VALUES ($1,$2,$3,$4,$5,$6)"#,
            )
            .bind(agent_key.as_ref())
            .bind(r.retrieval_query_id)
            .bind(r.session_id)
            .bind(r.memory_id)
            .bind(&r.action)
            .bind(r.scores_json.clone())
            .execute(&self.pool)
            .await?;
        }
        Ok(())
    }

    async fn apply_reinforcement(
        &self,
        scope: &AgentScope,
        memory_id: Uuid,
        outcome: PathwayOutcome,
        correction_hint: Option<InsertSuccessorHint>,
        query_correlation_id: Option<Uuid>,
        session_id: Option<Uuid>,
    ) -> Result<(), PorqueMemoryError> {
        self.apply_reinforcement_impl(
            scope,
            memory_id,
            outcome,
            correction_hint,
            query_correlation_id,
            session_id,
        )
        .await
    }

    async fn peek_index_outbox(
        &self,
        batch: i64,
    ) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError> {
        let rows = sqlx::query_as::<_, IndexOutboxSqlRow>(
            r#"SELECT id, memory_id, op, payload
                     FROM memory_index_outbox
                     WHERE processed_at IS NULL
                     ORDER BY created_at ASC
                     LIMIT $1"#,
        )
        .bind(batch)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| IndexOutboxItem {
                id: r.id,
                memory_id: r.memory_id,
                op: r.op,
                payload: r.payload,
            })
            .collect())
    }

    async fn mark_outbox_processed_ids(
        &self,
        outbox_row_ids: &[i64],
    ) -> Result<(), PorqueMemoryError> {
        if outbox_row_ids.is_empty() {
            return Ok(());
        }
        sqlx::query(
            r#"UPDATE memory_index_outbox SET processed_at = NOW()
               WHERE id = ANY($1)"#,
        )
        .bind(outbox_row_ids)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn fetch_latest_profile(
        &self,
        scope: &AgentScope,
    ) -> Result<Option<UserProfileVersion>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, ProfileSqlRow>(
            r#"SELECT id, version, profile_data, derived_from, created_at, supersedes_id
                     FROM user_profile
                     WHERE agent_id = $1
                     ORDER BY version DESC, created_at DESC
                     LIMIT 1"#,
        )
        .bind(agent_key.as_ref())
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into_version()))
    }

    async fn insert_profile_version(
        &self,
        scope: &AgentScope,
        row: InsertProfileVersion,
    ) -> Result<Uuid, PorqueMemoryError> {
        self.insert_profile_version_impl(scope, row).await
    }

    async fn upsert_goal(
        &self,
        scope: &AgentScope,
        row: UpsertGoal,
    ) -> Result<Uuid, PorqueMemoryError> {
        self.upsert_goal_impl(scope, row).await
    }

    async fn fetch_active_goals_by_ids(
        &self,
        scope: &AgentScope,
        ids: &[Uuid],
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, GoalSqlRow>(
            r#"SELECT id, statement, goal_type, status, confidence, derived_from, created_at, updated_at
                     FROM goals
                     WHERE agent_id = $1
                       AND id = ANY($2)
                       AND LOWER(status) = 'active'"#,
        )
        .bind(agent_key.as_ref())
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn fetch_latest_active_goals(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, GoalSqlRow>(
            r#"SELECT id, statement, goal_type, status, confidence, derived_from, created_at, updated_at
                     FROM goals
                     WHERE agent_id = $1
                       AND LOWER(status) = 'active'
                     ORDER BY updated_at DESC
                     LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn superseded_targets_among_ids(
        &self,
        scope: &AgentScope,
        ids: &[Uuid],
    ) -> Result<Vec<Uuid>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let agent_key = scope.as_db_key();
        Ok(sqlx::query_scalar::<_, Uuid>(
            r#"SELECT DISTINCT supersedes_id
                     FROM memories
                     WHERE agent_id = $1
                       AND supersedes_id IS NOT NULL
                       AND supersedes_id = ANY($2)"#,
        )
        .bind(agent_key.as_ref())
        .bind(ids)
        .fetch_all(&self.pool)
        .await?)
    }

    async fn upsert_memory_edge(
        &self,
        scope: &AgentScope,
        row: UpsertMemoryEdge,
    ) -> Result<(), PorqueMemoryError> {
        self.verify_memory_scope(scope, row.from_id).await?;
        self.verify_memory_scope(scope, row.to_id).await?;
        sqlx::query(
            r#"INSERT INTO memory_edges (from_id, to_id, edge_type, weight)
                     VALUES ($1,$2,$3,$4)
                 ON CONFLICT (from_id, to_id, edge_type)
                 DO UPDATE SET weight = excluded.weight"#,
        )
        .bind(row.from_id)
        .bind(row.to_id)
        .bind(row.edge_type.as_str())
        .bind(row.weight as f64)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn delete_memory_edge(
        &self,
        scope: &AgentScope,
        from_id: Uuid,
        to_id: Uuid,
        edge_type: MemoryEdgeType,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        sqlx::query(
            r#"DELETE FROM memory_edges e
               USING memories m1, memories m2
               WHERE e.from_id = $1
                 AND e.to_id = $2
                 AND e.edge_type = $3
                 AND m1.id = e.from_id
                 AND m2.id = e.to_id
                 AND m1.agent_id = $4
                 AND m2.agent_id = $4"#,
        )
        .bind(from_id)
        .bind(to_id)
        .bind(edge_type.as_str())
        .bind(agent_key.as_ref())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn fetch_memory_edges_touching(
        &self,
        scope: &AgentScope,
        memory_id: Uuid,
    ) -> Result<Vec<MemoryEdge>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, EdgeSqlRow>(
            r#"SELECT e.from_id, e.to_id, e.edge_type, e.weight
                     FROM memory_edges e
                     JOIN memories m1 ON m1.id = e.from_id
                     JOIN memories m2 ON m2.id = e.to_id
                     WHERE (e.from_id = $1 OR e.to_id = $1)
                       AND m1.agent_id = $2
                       AND m2.agent_id = $2"#,
        )
        .bind(memory_id)
        .bind(agent_key.as_ref())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(|r| r.into_edge()).collect()
    }

    async fn insert_contradiction(
        &self,
        scope: &AgentScope,
        row: UpsertContradictionEntry,
    ) -> Result<Uuid, PorqueMemoryError> {
        self.verify_memory_scope(scope, row.memory_a_id).await?;
        self.verify_memory_scope(scope, row.memory_b_id).await?;
        let id = sqlx::query_scalar::<_, Uuid>(
            r#"INSERT INTO contradictions (memory_a_id, memory_b_id, domain, state, detected_at)
                       VALUES ($1,$2,$3,$4,NOW())
                   RETURNING id"#,
        )
        .bind(row.memory_a_id)
        .bind(row.memory_b_id)
        .bind(row.domain)
        .bind(row.state)
        .fetch_one(&self.pool)
        .await?;
        Ok(id)
    }

    async fn fetch_contradictions_for_memory(
        &self,
        scope: &AgentScope,
        memory_id: Uuid,
        include_resolved: bool,
    ) -> Result<Vec<ContradictionRecord>, PorqueMemoryError> {
        self.fetch_contradictions_for_memory_impl(scope, memory_id, include_resolved)
            .await
    }

    async fn fetch_active_contradictions_touching_any(
        &self,
        scope: &AgentScope,
        ids: &[Uuid],
    ) -> Result<Vec<ContradictionRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, ContradictionSqlRow>(
            r#"SELECT c.id, c.memory_a_id, c.memory_b_id, c.domain, c.state, c.resolution,
                      c.detected_at, c.resolved_at
                 FROM contradictions c
                 JOIN memories ma ON ma.id = c.memory_a_id
                 JOIN memories mb ON mb.id = c.memory_b_id
                WHERE lower(trim(c.state)) != 'resolved'
                  AND ma.agent_id = $1
                  AND mb.agent_id = $1
                  AND (c.memory_a_id = ANY($2) OR c.memory_b_id = ANY($2))
                ORDER BY c.id ASC"#,
        )
        .bind(agent_key.as_ref())
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn resolve_contradiction_record(
        &self,
        scope: &AgentScope,
        id: Uuid,
        hint: ContradictionResolve,
    ) -> Result<(), PorqueMemoryError> {
        self.resolve_contradiction_record_impl(scope, id, hint)
            .await
    }
}
