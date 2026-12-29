use super::*;

impl PostgresMemoryStore {
    pub(super) async fn insert_profile_version_impl(
        &self,
        scope: &AgentScope,
        row: InsertProfileVersion,
    ) -> Result<Uuid, PorqueMemoryError> {
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let agent_key = scope.as_db_key();

        if let Some(sup_id) = row.supersedes_id {
            let sup_agent: Option<String> =
                sqlx::query_scalar("SELECT agent_id FROM user_profile WHERE id = $1")
                    .bind(sup_id)
                    .fetch_optional(&self.pool)
                    .await?;
            match sup_agent {
                Some(existing) if existing == agent_key.as_ref() => {}
                Some(_) => {
                    return Err(PorqueMemoryError::Conflict(format!(
                        "profile supersedes_id {sup_id} belongs to a different agent scope"
                    )));
                }
                None => {
                    return Err(PorqueMemoryError::NotFound(format!(
                        "profile {sup_id} not found"
                    )));
                }
            }
        }

        let out = sqlx::query_scalar::<_, Uuid>(
            r#"INSERT INTO user_profile (
                     id, agent_id, version, profile_data, derived_from, supersedes_id)
                   VALUES ($1, $2, $3, $4, $5, $6)
                 ON CONFLICT (agent_id, version) DO UPDATE SET
                   profile_data = EXCLUDED.profile_data,
                   derived_from = EXCLUDED.derived_from,
                   supersedes_id = COALESCE(EXCLUDED.supersedes_id, user_profile.supersedes_id)
                 RETURNING id"#,
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(row.version)
        .bind(row.profile_data)
        .bind(row.derived_from.as_slice())
        .bind(row.supersedes_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(out)
    }

    pub(super) async fn upsert_goal_impl(
        &self,
        scope: &AgentScope,
        row: UpsertGoal,
    ) -> Result<Uuid, PorqueMemoryError> {
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let agent_key = scope.as_db_key();
        let out = sqlx::query_scalar::<_, Uuid>(
            r#"INSERT INTO goals (
                     id, agent_id, statement, goal_type, status, confidence, derived_from)
                   VALUES ($1,$2,$3,$4,$5,$6,$7)
                 ON CONFLICT (id) DO UPDATE SET
                   statement = EXCLUDED.statement,
                   goal_type = EXCLUDED.goal_type,
                   status = EXCLUDED.status,
                   confidence = EXCLUDED.confidence,
                   derived_from = EXCLUDED.derived_from,
                   updated_at = NOW()
                 WHERE goals.agent_id = EXCLUDED.agent_id
                 RETURNING id"#,
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(row.statement)
        .bind(row.goal_type)
        .bind(row.status)
        .bind(row.confidence as f64)
        .bind(row.derived_from.as_slice())
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| {
            PorqueMemoryError::Conflict(format!("goal {id} belongs to a different agent scope"))
        })?;
        Ok(out)
    }

    pub(super) async fn fetch_contradictions_for_memory_impl(
        &self,
        scope: &AgentScope,
        memory_id: Uuid,
        include_resolved: bool,
    ) -> Result<Vec<ContradictionRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows = if include_resolved {
            sqlx::query_as::<_, ContradictionSqlRow>(
                r#"SELECT c.id, c.memory_a_id, c.memory_b_id, c.domain, c.state, c.resolution,
                              c.detected_at, c.resolved_at
                       FROM contradictions c
                       JOIN memories ma ON ma.id = c.memory_a_id
                       JOIN memories mb ON mb.id = c.memory_b_id
                       WHERE (c.memory_a_id = $1 OR c.memory_b_id = $1)
                         AND ma.agent_id = $2
                         AND mb.agent_id = $2
                       ORDER BY c.detected_at DESC"#,
            )
            .bind(memory_id)
            .bind(agent_key.as_ref())
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query_as::<_, ContradictionSqlRow>(
                r#"SELECT c.id, c.memory_a_id, c.memory_b_id, c.domain, c.state, c.resolution,
                              c.detected_at, c.resolved_at
                       FROM contradictions c
                       JOIN memories ma ON ma.id = c.memory_a_id
                       JOIN memories mb ON mb.id = c.memory_b_id
                       WHERE (c.memory_a_id = $1 OR c.memory_b_id = $1)
                         AND ma.agent_id = $2
                         AND mb.agent_id = $2
                         AND lower(trim(c.state)) != 'resolved'
                       ORDER BY c.detected_at DESC"#,
            )
            .bind(memory_id)
            .bind(agent_key.as_ref())
            .fetch_all(&self.pool)
            .await?
        };

        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    pub(super) async fn resolve_contradiction_record_impl(
        &self,
        scope: &AgentScope,
        id: Uuid,
        hint: ContradictionResolve,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let existing: Option<String> = sqlx::query_scalar(
            r#"SELECT ma.agent_id
                 FROM contradictions c
                 JOIN memories ma ON ma.id = c.memory_a_id
                WHERE c.id = $1"#,
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?;
        if let Some(owner) = existing {
            if owner != agent_key.as_ref() {
                return Err(PorqueMemoryError::Conflict(format!(
                    "contradiction {id} belongs to a different agent scope"
                )));
            }
        }

        let mark_resolved = hint.state.eq_ignore_ascii_case("resolved");
        sqlx::query(
            r#"UPDATE contradictions c
                   SET resolution = COALESCE($2, c.resolution),
                       state = $3,
                       resolved_at = CASE WHEN $4 THEN NOW() ELSE c.resolved_at END
                 FROM memories ma, memories mb
                WHERE c.id = $1
                  AND ma.id = c.memory_a_id
                  AND mb.id = c.memory_b_id
                  AND ma.agent_id = $5
                  AND mb.agent_id = $5"#,
        )
        .bind(id)
        .bind(hint.resolution.as_deref())
        .bind(&hint.state)
        .bind(mark_resolved)
        .bind(agent_key.as_ref())
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}
