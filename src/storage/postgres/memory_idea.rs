use super::*;

impl PostgresMemoryStore {
    pub fn new(pool: sqlx::PgPool) -> Self {
        Self { pool }
    }

    pub fn pool(&self) -> &sqlx::PgPool {
        &self.pool
    }

    /// Internal outbox-only lookup returning `(id, agent_id, summary, content)` for UUIDs
    /// already queued in `memory_index_outbox`.
    pub(crate) async fn memory_sources_unscoped(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<(Uuid, String, Option<String>, String)>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows: Vec<(Uuid, String, Option<String>, String)> = sqlx::query_as(
            r#"SELECT id, agent_id, summary, content
                 FROM memories
                WHERE id = ANY($1)"#,
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    /// Internal ideas-engine-only list of distinct scopes present in `memories`.
    pub(crate) async fn list_memory_scopes(&self) -> Result<Vec<AgentScope>, PorqueMemoryError> {
        let keys: Vec<String> =
            sqlx::query_scalar(r#"SELECT DISTINCT agent_id FROM memories ORDER BY agent_id"#)
                .fetch_all(&self.pool)
                .await?;
        Ok(keys
            .into_iter()
            .filter_map(|k| AgentScope::from_db_key(&k).ok())
            .collect())
    }

    /// Internal ideas-engine-only read of contested memories within one scope.
    pub(crate) async fn fetch_contested_memories_for_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, MemorySqlRow>(
            r#"SELECT id, agent_id, content, summary, memory_type, valid_from, valid_until,
                      confidence, importance, applies_when, projects, domain, supersedes_id,
                      source_turn_id, retrieval_count, last_reinforced, state, created_at, updated_at
                 FROM memories
                WHERE agent_id = $1
                  AND state = 'contested'
                  AND (valid_until IS NULL OR valid_until > NOW())
                ORDER BY updated_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(MemorySqlRow::into_record).collect()
    }

    /// Internal ideas-engine-only read of distant (rarely retrieved / older) memories within one scope.
    pub(crate) async fn fetch_distant_memories_for_ideas(
        &self,
        scope: &AgentScope,
        exclude_ids: &[Uuid],
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, MemorySqlRow>(
            r#"SELECT id, agent_id, content, summary, memory_type, valid_from, valid_until,
                      confidence, importance, applies_when, projects, domain, supersedes_id,
                      source_turn_id, retrieval_count, last_reinforced, state, created_at, updated_at
                 FROM memories
                WHERE agent_id = $1
                  AND memory_type IN ('fact', 'pattern', 'artifact')
                  AND (valid_until IS NULL OR valid_until > NOW())
                  AND NOT (id = ANY($2))
                ORDER BY retrieval_count ASC, updated_at ASC
                LIMIT $3"#,
        )
        .bind(agent_key.as_ref())
        .bind(exclude_ids)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(MemorySqlRow::into_record).collect()
    }

    pub(super) async fn verify_memory_scope(
        &self,
        scope: &AgentScope,
        id: Uuid,
    ) -> Result<(), PorqueMemoryError> {
        let existing: Option<String> =
            sqlx::query_scalar("SELECT agent_id FROM memories WHERE id = $1")
                .bind(id)
                .fetch_optional(&self.pool)
                .await?;
        match existing {
            Some(agent_id) if agent_id == scope.as_db_key().as_ref() => Ok(()),
            Some(_) => Err(PorqueMemoryError::Conflict(format!(
                "memory {id} belongs to a different agent scope"
            ))),
            None => Err(PorqueMemoryError::MemoryNotFound(id)),
        }
    }
}
