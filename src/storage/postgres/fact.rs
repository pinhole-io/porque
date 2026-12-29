use super::*;

impl PostgresMemoryStore {
    /// Active fact with the same domain and content in `scope` (for dedupe / supersede).
    pub async fn find_matching_active_fact(
        &self,
        scope: &AgentScope,
        domain: &str,
        content: &str,
    ) -> Result<Option<Uuid>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let id: Option<Uuid> = sqlx::query_scalar(
            r#"SELECT id FROM memories
               WHERE agent_id = $1
                 AND memory_type = 'fact'
                 AND domain = $2
                 AND content = $3
                 AND state = 'stable'
                 AND (valid_until IS NULL OR valid_until > NOW())
               ORDER BY updated_at DESC
               LIMIT 1"#,
        )
        .bind(agent_key.as_ref())
        .bind(domain)
        .bind(content)
        .fetch_optional(&self.pool)
        .await?;
        Ok(id)
    }

    /// Recent active facts in a domain within `scope` for near-duplicate checks.
    pub async fn recent_active_facts(
        &self,
        scope: &AgentScope,
        domain: &str,
        limit: i64,
    ) -> Result<Vec<(Uuid, String)>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows: Vec<(Uuid, String)> = sqlx::query_as(
            r#"SELECT id, content FROM memories
               WHERE agent_id = $1
                 AND memory_type = 'fact'
                 AND domain = $2
                 AND state = 'stable'
                 AND (valid_until IS NULL OR valid_until > NOW())
               ORDER BY updated_at DESC
               LIMIT $3"#,
        )
        .bind(agent_key.as_ref())
        .bind(domain)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn ensure_outbox_upsert_in_tx<'e, E>(
        &self,
        e: E,
        mid: Uuid,
        payload: serde_json::Value,
    ) -> Result<(), PorqueMemoryError>
    where
        E: Executor<'e, Database = Postgres>,
    {
        sqlx::query(
            r#"INSERT INTO memory_index_outbox (memory_id, op, payload)
               VALUES ($1, 'upsert', $2)
               ON CONFLICT (memory_id) DO UPDATE SET
                 op = 'upsert',
                 payload = excluded.payload,
                 processed_at = NULL,
                 created_at = NOW()"#,
        )
        .bind(mid)
        .bind(payload)
        .execute(e)
        .await?;
        Ok(())
    }

    pub(super) async fn fetch_one_tx(
        tx: &mut Transaction<'_, Postgres>,
        id: Uuid,
    ) -> Result<Option<MemorySqlRow>, PorqueMemoryError> {
        let row =
            sqlx::query_as::<_, MemorySqlRow>(r#"SELECT * FROM memories WHERE id = $1 FOR UPDATE"#)
                .bind(id)
                .fetch_optional(&mut **tx)
                .await?;
        Ok(row)
    }
}
