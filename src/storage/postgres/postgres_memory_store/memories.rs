use super::*;

impl PostgresMemoryStore {
    pub(super) async fn upsert_memory_impl(
        &self,
        scope: &AgentScope,
        mem: UpsertMemory,
    ) -> Result<Uuid, PorqueMemoryError> {
        let id = mem.id.unwrap_or_else(Uuid::new_v4);
        let agent_key = scope.as_db_key();
        let valid_from = mem.valid_from.unwrap_or_else(Utc::now);

        let mut tx = self.pool.begin().await?;

        if let Some(sup_id) = mem.supersedes_id {
            let sup_agent: Option<String> =
                sqlx::query_scalar("SELECT agent_id FROM memories WHERE id = $1")
                    .bind(sup_id)
                    .fetch_optional(&mut *tx)
                    .await?;
            match sup_agent {
                Some(existing) if existing == agent_key.as_ref() => {}
                Some(_) => {
                    tx.rollback().await?;
                    return Err(PorqueMemoryError::Conflict(format!(
                        "supersedes_id {sup_id} belongs to a different agent scope"
                    )));
                }
                None => {
                    tx.rollback().await?;
                    return Err(PorqueMemoryError::MemoryNotFound(sup_id));
                }
            }
        }

        let affected = sqlx::query(
            r#"INSERT INTO memories (
                     id, agent_id, content, summary, memory_type, valid_from, valid_until,
                     confidence, importance, applies_when, projects, domain,
                     supersedes_id, source_turn_id, state, retrieval_count, last_reinforced, created_at, updated_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15, 0, NULL, NOW(), NOW())
                 ON CONFLICT (id) DO UPDATE SET
                   content = EXCLUDED.content,
                   summary = EXCLUDED.summary,
                   memory_type = EXCLUDED.memory_type,
                   valid_from = EXCLUDED.valid_from,
                   valid_until = EXCLUDED.valid_until,
                   confidence = EXCLUDED.confidence,
                   importance = EXCLUDED.importance,
                   applies_when = EXCLUDED.applies_when,
                   projects = EXCLUDED.projects,
                   domain = EXCLUDED.domain,
                   supersedes_id = EXCLUDED.supersedes_id,
                   source_turn_id = EXCLUDED.source_turn_id,
                   state = EXCLUDED.state,
                   updated_at = NOW()
                 WHERE memories.agent_id = EXCLUDED.agent_id"#,
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(&mem.content)
        .bind(mem.summary.as_deref())
        .bind(mem.memory_type.as_str())
        .bind(valid_from)
        .bind(mem.valid_until)
        .bind(mem.confidence as f64)
        .bind(mem.importance as f64)
        .bind(mem.applies_when.clone())
        .bind(&mem.projects[..])
        .bind(mem.domain.as_deref())
        .bind(mem.supersedes_id)
        .bind(mem.source_turn_id)
        .bind(&mem.state)
        .execute(&mut *tx)
        .await?
        .rows_affected();

        if affected == 0 {
            tx.rollback().await?;
            return Err(PorqueMemoryError::Conflict(format!(
                "memory {id} belongs to a different agent scope"
            )));
        }

        if mem.enqueue_index {
            let payload = finalize_memory_qdrant_payload(
                scope,
                mem.qdrant_payload.clone(),
                id,
                &mem.memory_type,
            )?;
            self.ensure_outbox_upsert_in_tx(&mut *tx, id, payload)
                .await?;
        }

        tx.commit().await?;
        Ok(id)
    }

    pub(super) async fn fallback_candidates_impl(
        &self,
        scope: &AgentScope,
        anchor: DateTime<Utc>,
        lexical: Option<&str>,
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let lexical = lexical.map(|s| s.trim()).filter(|s| !s.is_empty());
        let rows = match lexical {
            Some(l) => {
                let like = fallback_ilike_pattern(l);
                sqlx::query_as::<_, MemorySqlRow>(
                    r#"WITH cand AS (
                           SELECT *,
                                  to_tsvector(
                                    'simple',
                                    COALESCE(content, '') || ' ' ||
                                    COALESCE(summary, '') || ' ' ||
                                    COALESCE(domain, '') || ' ' ||
                                    COALESCE(applies_when::text, '')
                                  ) AS doc_ts
                             FROM memories
                            WHERE agent_id = $1
                              AND valid_from <= $2
                              AND (valid_until IS NULL OR valid_until > $2)
                         )
                         SELECT id, agent_id, content, summary, memory_type, valid_from, valid_until,
                                confidence, importance, applies_when, projects, domain,
                                supersedes_id, source_turn_id, retrieval_count, last_reinforced, state,
                                created_at, updated_at
                           FROM cand
                          WHERE doc_ts @@ websearch_to_tsquery('simple', $3::text)
                             OR content ILIKE $4 OR COALESCE(summary, '') ILIKE $4 OR
                                COALESCE(domain, '') ILIKE $4 OR
                                CAST(applies_when AS TEXT) ILIKE $4
                          ORDER BY
                            ts_rank_cd(doc_ts, websearch_to_tsquery('simple', $3::text)) DESC,
                            updated_at DESC
                          LIMIT $5"#,
                )
                .bind(agent_key.as_ref())
                .bind(anchor)
                .bind(l)
                .bind(&like)
                .bind(limit)
                .fetch_all(&self.pool)
                .await?
            }
            None => {
                sqlx::query_as::<_, MemorySqlRow>(
                    r#"SELECT *
                       FROM memories
                       WHERE agent_id = $1
                         AND valid_from <= $2
                         AND (valid_until IS NULL OR valid_until > $2)
                       ORDER BY updated_at DESC
                       LIMIT $3"#,
                )
                .bind(agent_key.as_ref())
                .bind(anchor)
                .bind(limit)
                .fetch_all(&self.pool)
                .await?
            }
        };

        rows.into_iter().map(|r| r.into_record()).collect()
    }

    pub(super) async fn apply_reinforcement_impl(
        &self,
        scope: &AgentScope,
        memory_id: Uuid,
        outcome: PathwayOutcome,
        correction_hint: Option<InsertSuccessorHint>,
        query_correlation_id: Option<Uuid>,
        session_id: Option<Uuid>,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        match outcome {
            PathwayOutcome::Retrieved => {
                sqlx::query(
                    r#"UPDATE memories
                         SET retrieval_count = retrieval_count + 1,
                             last_reinforced = NOW(),
                             updated_at = NOW()
                         WHERE id = $1 AND agent_id = $2"#,
                )
                .bind(memory_id)
                .bind(agent_key.as_ref())
                .execute(&self.pool)
                .await?;
            }
            PathwayOutcome::Ignored => {
                sqlx::query(
                    r#"UPDATE memories
                         SET importance = GREATEST(0.05, importance * 0.97), updated_at = NOW()
                         WHERE id = $1 AND agent_id = $2"#,
                )
                .bind(memory_id)
                .bind(agent_key.as_ref())
                .execute(&self.pool)
                .await?;
            }
            PathwayOutcome::RetrievedUnused => {
                sqlx::query(
                    r#"UPDATE memories
                         SET importance = GREATEST(0.05, importance * 0.90), updated_at = NOW()
                         WHERE id = $1 AND agent_id = $2"#,
                )
                .bind(memory_id)
                .bind(agent_key.as_ref())
                .execute(&self.pool)
                .await?;
            }
            PathwayOutcome::MissedButNeeded => {
                if let Some(qid) = query_correlation_id {
                    let entry = RetrievalLogEntry {
                        retrieval_query_id: qid,
                        session_id,
                        memory_id: None,
                        action: "miss".into(),
                        scores_json: json!({"note":"miss_but_needed"}),
                    };
                    self.append_retrieval_logs(scope, &[entry]).await?;
                }
            }
            PathwayOutcome::RetrievedCorrected => {
                let mut tx = self.pool.begin().await?;

                let prev = PostgresMemoryStore::fetch_one_tx(&mut tx, memory_id).await?;
                let Some(prev) = prev else {
                    tx.rollback().await?;
                    return Err(PorqueMemoryError::MemoryNotFound(memory_id));
                };
                if prev.agent_id != agent_key.as_ref() {
                    tx.rollback().await?;
                    return Err(PorqueMemoryError::Conflict(format!(
                        "memory {memory_id} belongs to a different agent scope"
                    )));
                }

                sqlx::query(
                    r#"UPDATE memories
                         SET confidence = confidence * 0.6,
                             importance = GREATEST(0.05, importance * 0.85),
                             state = 'contested',
                             updated_at = NOW()
                         WHERE id = $1 AND agent_id = $2"#,
                )
                .bind(memory_id)
                .bind(agent_key.as_ref())
                .execute(&mut *tx)
                .await?;

                let discounted_confidence = prev.confidence * 0.6;
                let discounted_importance = (prev.importance * 0.85).max(0.05);

                if let Some(h) = correction_hint {
                    let new_id = Uuid::new_v4();
                    let proj = prev.projects.clone();
                    let dom = prev.domain.clone().filter(|s| !s.trim().is_empty());
                    sqlx::query(
                        r#"INSERT INTO memories (
                               id, agent_id, content, summary, memory_type,
                               valid_from, valid_until, confidence, importance,
                               applies_when,
                               projects, domain, supersedes_id,
                               retrieval_count, state, created_at, updated_at)
                           VALUES (
                               $1,$2,$3,$4,'interaction',
                               NOW(), NULL,
                               LEAST(GREATEST(0.0, $5 * 0.5), 1.0),
                               GREATEST(0.05, $6),
                               NULL::jsonb,
                               $7,$8,$9,
                               0,'stable',NOW(),NOW())"#,
                    )
                    .bind(new_id)
                    .bind(agent_key.as_ref())
                    .bind(h.content.clone())
                    .bind(h.summary.as_deref())
                    .bind(discounted_confidence)
                    .bind(discounted_importance)
                    .bind(proj.as_slice())
                    .bind(dom.as_deref())
                    .bind(memory_id)
                    .execute(&mut *tx)
                    .await?;

                    let contradiction_domain = dom.unwrap_or_else(|| "general".to_string());
                    sqlx::query(
                        r#"INSERT INTO contradictions (memory_a_id, memory_b_id, domain, state, detected_at)
                           VALUES ($1,$2,$3,'coherence_tension',NOW())"#,
                    )
                    .bind(memory_id)
                    .bind(new_id)
                    .bind(&contradiction_domain)
                    .execute(&mut *tx)
                    .await?;
                }

                tx.commit().await?;
            }
        }

        Ok(())
    }
}
