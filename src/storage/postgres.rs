//! Postgres-backed memory store (`memories`, `retrieval_log`, `memory_index_outbox`).

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::json;
use sqlx::{Executor, FromRow, Postgres, Transaction};
use uuid::Uuid;

use crate::memory::{
    ContextCondition, ContradictionRecord, GoalRecord, MemoryEdge, MemoryEdgeType, MemoryRecord,
    MemoryState, MemoryType, PathwayOutcome, RetrievalLogEntry, UserProfileVersion,
};
use crate::storage::index_payload::finalize_memory_qdrant_payload;
use crate::storage::traits::{
    ContradictionResolve, IndexOutboxItem, InsertProfileVersion, InsertSuccessorHint,
    PorqueMemoryStore, UpsertContradictionEntry, UpsertGoal, UpsertMemory, UpsertMemoryEdge,
};
use crate::PorqueMemoryError;

#[derive(Debug, Clone, FromRow)]
struct MemorySqlRow {
    pub id: Uuid,
    pub content: String,
    pub summary: Option<String>,
    pub memory_type: String,
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    pub confidence: f64,
    pub importance: f64,
    pub applies_when: Option<serde_json::Value>,
    pub projects: Vec<String>,
    pub domain: Option<String>,
    pub supersedes_id: Option<Uuid>,
    pub source_turn_id: Option<Uuid>,
    pub retrieval_count: i32,
    pub last_reinforced: Option<DateTime<Utc>>,
    pub state: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl MemorySqlRow {
    fn into_record(self) -> Result<MemoryRecord, PorqueMemoryError> {
        let mt = MemoryType::parse(&self.memory_type).ok_or_else(|| {
            PorqueMemoryError::InvalidState(format!("bad memory_type {}", self.memory_type))
        })?;
        let st = MemoryState::parse(&self.state).unwrap_or(MemoryState::Stable);
        let applies = self
            .applies_when
            .clone()
            .map(serde_json::from_value::<ContextCondition>)
            .transpose()?;

        Ok(MemoryRecord {
            id: self.id,
            content: self.content,
            summary: self.summary,
            memory_type: mt,
            valid_from: self.valid_from,
            valid_until: self.valid_until,
            confidence: self.confidence as f32,
            importance: self.importance as f32,
            applies_when: applies,
            projects: self.projects,
            domain: self.domain,
            supersedes_id: self.supersedes_id,
            source_turn_id: self.source_turn_id,
            retrieval_count: self.retrieval_count,
            last_reinforced: self.last_reinforced,
            state: st,
            created_at: self.created_at,
            updated_at: self.updated_at,
        })
    }
}

#[derive(Debug, Clone, FromRow)]
struct GoalSqlRow {
    id: Uuid,
    statement: String,
    goal_type: String,
    status: String,
    confidence: f64,
    derived_from: Vec<Uuid>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, FromRow)]
struct ProfileSqlRow {
    id: Uuid,
    version: i32,
    profile_data: serde_json::Value,
    derived_from: Vec<Uuid>,
    created_at: DateTime<Utc>,
    supersedes_id: Option<Uuid>,
}

impl GoalSqlRow {
    fn into_record(self) -> GoalRecord {
        GoalRecord {
            id: self.id,
            statement: self.statement,
            goal_type: self.goal_type,
            status: self.status,
            confidence: self.confidence as f32,
            derived_from: self.derived_from,
            created_at: self.created_at,
            updated_at: self.updated_at,
        }
    }
}

impl ProfileSqlRow {
    fn into_version(self) -> UserProfileVersion {
        UserProfileVersion {
            id: self.id,
            version: self.version,
            profile_data: self.profile_data,
            derived_from: self.derived_from,
            created_at: self.created_at,
            supersedes_id: self.supersedes_id,
        }
    }
}

#[derive(Debug, Clone, FromRow)]
struct EdgeSqlRow {
    from_id: Uuid,
    to_id: Uuid,
    edge_type: String,
    weight: f64,
}

impl EdgeSqlRow {
    fn into_edge(self) -> Result<MemoryEdge, PorqueMemoryError> {
        let et = MemoryEdgeType::parse(&self.edge_type).ok_or_else(|| {
            PorqueMemoryError::InvalidState(format!("unknown memory edge_type {}", self.edge_type,))
        })?;
        Ok(MemoryEdge {
            from_id: self.from_id,
            to_id: self.to_id,
            edge_type: et,
            weight: self.weight as f32,
        })
    }
}

#[derive(Debug, Clone, FromRow)]
struct ContradictionSqlRow {
    id: Uuid,
    memory_a_id: Uuid,
    memory_b_id: Uuid,
    domain: String,
    state: String,
    resolution: Option<String>,
    detected_at: DateTime<Utc>,
    resolved_at: Option<DateTime<Utc>>,
}

impl ContradictionSqlRow {
    fn into_record(self) -> ContradictionRecord {
        ContradictionRecord {
            id: self.id,
            memory_a_id: self.memory_a_id,
            memory_b_id: self.memory_b_id,
            domain: self.domain,
            state: self.state,
            resolution: self.resolution,
            detected_at: self.detected_at,
            resolved_at: self.resolved_at,
        }
    }
}

#[derive(Debug, Clone, FromRow)]
struct IndexOutboxSqlRow {
    id: i64,
    memory_id: Uuid,
    op: String,
    payload: serde_json::Value,
}

#[derive(Clone)]
pub struct PostgresMemoryStore {
    pool: sqlx::PgPool,
}

/// Escape `%` / `\` in user-provided lexical text for `ILIKE` patterns (`%needle%`).
pub(crate) fn fallback_ilike_pattern(lexical: &str) -> String {
    format!("%{}%", lexical.replace('%', "").replace('\\', ""))
}

impl PostgresMemoryStore {
    pub fn new(pool: sqlx::PgPool) -> Self {
        Self { pool }
    }

    pub fn pool(&self) -> &sqlx::PgPool {
        &self.pool
    }

    /// Active fact with the same domain and content (for dedupe / supersede).
    pub async fn find_matching_active_fact(
        &self,
        domain: &str,
        content: &str,
    ) -> Result<Option<Uuid>, PorqueMemoryError> {
        let id: Option<Uuid> = sqlx::query_scalar(
            r#"SELECT id FROM memories
               WHERE memory_type = 'fact'
                 AND domain = $1
                 AND content = $2
                 AND state = 'stable'
                 AND (valid_until IS NULL OR valid_until > NOW())
               ORDER BY updated_at DESC
               LIMIT 1"#,
        )
        .bind(domain)
        .bind(content)
        .fetch_optional(&self.pool)
        .await?;
        Ok(id)
    }

    /// Recent active facts in a domain for near-duplicate checks.
    pub async fn recent_active_facts(
        &self,
        domain: &str,
        limit: i64,
    ) -> Result<Vec<(Uuid, String)>, PorqueMemoryError> {
        let rows: Vec<(Uuid, String)> = sqlx::query_as(
            r#"SELECT id, content FROM memories
               WHERE memory_type = 'fact'
                 AND domain = $1
                 AND state = 'stable'
                 AND (valid_until IS NULL OR valid_until > NOW())
               ORDER BY updated_at DESC
               LIMIT $2"#,
        )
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

    async fn fetch_one_tx(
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

#[async_trait]
impl PorqueMemoryStore for PostgresMemoryStore {
    async fn upsert_memory(&self, mem: UpsertMemory) -> Result<Uuid, PorqueMemoryError> {
        let id = mem.id.unwrap_or_else(Uuid::new_v4);
        let valid_from = mem.valid_from.unwrap_or_else(Utc::now);

        let mut tx = self.pool.begin().await?;

        sqlx::query(
            r#"INSERT INTO memories (
                     id, content, summary, memory_type, valid_from, valid_until,
                     confidence, importance, applies_when, projects, domain,
                     supersedes_id, source_turn_id, state, retrieval_count, last_reinforced, created_at, updated_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14, 0, NULL, NOW(), NOW())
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
                   updated_at = NOW()"#,
        )
        .bind(id)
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
        .await?;

        if mem.enqueue_index {
            let payload =
                finalize_memory_qdrant_payload(mem.qdrant_payload.clone(), id, &mem.memory_type)?;
            self.ensure_outbox_upsert_in_tx(&mut *tx, id, payload)
                .await?;
        }

        tx.commit().await?;
        Ok(id)
    }

    async fn fetch_memories(&self, ids: &[Uuid]) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let rows =
            sqlx::query_as::<_, MemorySqlRow>(r#"SELECT * FROM memories WHERE id = ANY($1)"#)
                .bind(ids)
                .fetch_all(&self.pool)
                .await?;
        rows.into_iter().map(|r| r.into_record()).collect()
    }

    async fn fallback_candidates(
        &self,
        anchor: DateTime<Utc>,
        lexical: Option<&str>,
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, PorqueMemoryError> {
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
                            WHERE valid_from <= $1
                              AND (valid_until IS NULL OR valid_until > $1)
                         )
                         SELECT id, content, summary, memory_type, valid_from, valid_until,
                                confidence, importance, applies_when, projects, domain,
                                supersedes_id, source_turn_id, retrieval_count, last_reinforced, state,
                                created_at, updated_at
                           FROM cand
                          WHERE doc_ts @@ websearch_to_tsquery('simple', $2::text)
                             OR content ILIKE $3 OR COALESCE(summary, '') ILIKE $3 OR
                                COALESCE(domain, '') ILIKE $3 OR
                                CAST(applies_when AS TEXT) ILIKE $3
                          ORDER BY
                            ts_rank_cd(doc_ts, websearch_to_tsquery('simple', $2::text)) DESC,
                            updated_at DESC
                          LIMIT $4"#,
                )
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
                       WHERE valid_from <= $1
                         AND (valid_until IS NULL OR valid_until > $1)
                       ORDER BY updated_at DESC
                       LIMIT $2"#,
                )
                .bind(anchor)
                .bind(limit)
                .fetch_all(&self.pool)
                .await?
            }
        };

        rows.into_iter().map(|r| r.into_record()).collect()
    }

    async fn append_retrieval_logs(
        &self,
        rows: &[RetrievalLogEntry],
    ) -> Result<(), PorqueMemoryError> {
        for r in rows {
            sqlx::query(
                r#"INSERT INTO retrieval_log (
                             retrieval_query_id, session_id, memory_id, action, scores_json)
                       VALUES ($1,$2,$3,$4,$5)"#,
            )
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
        memory_id: Uuid,
        outcome: PathwayOutcome,
        correction_hint: Option<InsertSuccessorHint>,
        query_correlation_id: Option<Uuid>,
        session_id: Option<Uuid>,
    ) -> Result<(), PorqueMemoryError> {
        match outcome {
            PathwayOutcome::Retrieved => {
                sqlx::query(
                    r#"UPDATE memories
                         SET retrieval_count = retrieval_count + 1,
                             last_reinforced = NOW(),
                             updated_at = NOW()
                         WHERE id = $1"#,
                )
                .bind(memory_id)
                .execute(&self.pool)
                .await?;
            }
            PathwayOutcome::Ignored => {
                sqlx::query(
                    r#"UPDATE memories
                         SET importance = GREATEST(0.05, importance * 0.97), updated_at = NOW()
                         WHERE id = $1"#,
                )
                .bind(memory_id)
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
                    self.append_retrieval_logs(&[entry]).await?;
                }
            }
            PathwayOutcome::RetrievedCorrected => {
                let mut tx = self.pool.begin().await?;

                sqlx::query(
                    r#"UPDATE memories
                         SET confidence = confidence * 0.6,
                             importance = GREATEST(0.05, importance * 0.85),
                             state = 'contested',
                             updated_at = NOW()
                         WHERE id = $1"#,
                )
                .bind(memory_id)
                .execute(&mut *tx)
                .await?;

                let prev = PostgresMemoryStore::fetch_one_tx(&mut tx, memory_id).await?;

                let Some(prev) = prev else {
                    tx.rollback().await?;
                    return Err(PorqueMemoryError::MemoryNotFound(memory_id));
                };

                if let Some(h) = correction_hint {
                    let new_id = Uuid::new_v4();
                    let proj = prev.projects.clone();
                    let dom = prev.domain.clone().filter(|s| !s.trim().is_empty());
                    sqlx::query(
                        r#"INSERT INTO memories (
                               id, content, summary, memory_type,
                               valid_from, valid_until, confidence, importance,
                               applies_when,
                               projects, domain, supersedes_id,
                               retrieval_count, state, created_at, updated_at)
                           VALUES (
                               $1,$2,$3,'interaction',
                               NOW(), NULL,
                               LEAST(GREATEST(0.0, $4 * 0.5), 1.0),
                               GREATEST(0.05, $5),
                               NULL::jsonb,
                               $6,$7,$8,
                               0,'stable',NOW(),NOW())"#,
                    )
                    .bind(new_id)
                    .bind(h.content.clone())
                    .bind(h.summary.as_deref())
                    .bind(prev.confidence)
                    .bind(prev.importance)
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

    async fn fetch_latest_profile(&self) -> Result<Option<UserProfileVersion>, PorqueMemoryError> {
        let row = sqlx::query_as::<_, ProfileSqlRow>(
            r#"SELECT id, version, profile_data, derived_from, created_at, supersedes_id
                     FROM user_profile
                     ORDER BY version DESC, created_at DESC
                     LIMIT 1"#,
        )
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| r.into_version()))
    }

    async fn insert_profile_version(
        &self,
        row: InsertProfileVersion,
    ) -> Result<Uuid, PorqueMemoryError> {
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let out = sqlx::query_scalar::<_, Uuid>(
            r#"INSERT INTO user_profile (
                     id, version, profile_data, derived_from, supersedes_id)
                   VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (version) DO UPDATE SET
                   profile_data = EXCLUDED.profile_data,
                   derived_from = EXCLUDED.derived_from,
                   supersedes_id = COALESCE(EXCLUDED.supersedes_id, user_profile.supersedes_id)
                 RETURNING id"#,
        )
        .bind(id)
        .bind(row.version)
        .bind(row.profile_data)
        .bind(row.derived_from.as_slice())
        .bind(row.supersedes_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(out)
    }

    async fn upsert_goal(&self, row: UpsertGoal) -> Result<Uuid, PorqueMemoryError> {
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let out = sqlx::query_scalar::<_, Uuid>(
            r#"INSERT INTO goals (
                     id, statement, goal_type, status, confidence, derived_from)
                   VALUES ($1,$2,$3,$4,$5,$6)
                 ON CONFLICT (id) DO UPDATE SET
                   statement = EXCLUDED.statement,
                   goal_type = EXCLUDED.goal_type,
                   status = EXCLUDED.status,
                   confidence = EXCLUDED.confidence,
                   derived_from = EXCLUDED.derived_from,
                   updated_at = NOW()
                 RETURNING id"#,
        )
        .bind(id)
        .bind(row.statement)
        .bind(row.goal_type)
        .bind(row.status)
        .bind(row.confidence as f64)
        .bind(row.derived_from.as_slice())
        .fetch_one(&self.pool)
        .await?;
        Ok(out)
    }

    async fn fetch_active_goals_by_ids(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let rows = sqlx::query_as::<_, GoalSqlRow>(
            r#"SELECT id, statement, goal_type, status, confidence, derived_from, created_at, updated_at
                     FROM goals
                     WHERE id = ANY($1)
                       AND LOWER(status) = 'active'"#,
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn fetch_latest_active_goals(
        &self,
        limit: i64,
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let rows = sqlx::query_as::<_, GoalSqlRow>(
            r#"SELECT id, statement, goal_type, status, confidence, derived_from, created_at, updated_at
                     FROM goals
                     WHERE LOWER(status) = 'active'
                     ORDER BY updated_at DESC
                     LIMIT $1"#,
        )
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn superseded_targets_among_ids(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<Uuid>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        Ok(sqlx::query_scalar::<_, Uuid>(
            r#"SELECT DISTINCT supersedes_id
                     FROM memories
                     WHERE supersedes_id IS NOT NULL
                       AND supersedes_id = ANY($1)"#,
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?)
    }

    async fn upsert_memory_edge(&self, row: UpsertMemoryEdge) -> Result<(), PorqueMemoryError> {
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
        from_id: Uuid,
        to_id: Uuid,
        edge_type: MemoryEdgeType,
    ) -> Result<(), PorqueMemoryError> {
        sqlx::query(
            r#"DELETE FROM memory_edges
               WHERE from_id = $1 AND to_id = $2 AND edge_type = $3"#,
        )
        .bind(from_id)
        .bind(to_id)
        .bind(edge_type.as_str())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn fetch_memory_edges_touching(
        &self,
        memory_id: Uuid,
    ) -> Result<Vec<MemoryEdge>, PorqueMemoryError> {
        let rows = sqlx::query_as::<_, EdgeSqlRow>(
            r#"SELECT from_id, to_id, edge_type, weight
                     FROM memory_edges
                     WHERE from_id = $1 OR to_id = $1"#,
        )
        .bind(memory_id)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(|r| r.into_edge()).collect()
    }

    async fn insert_contradiction(
        &self,
        row: UpsertContradictionEntry,
    ) -> Result<Uuid, PorqueMemoryError> {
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
        memory_id: Uuid,
        include_resolved: bool,
    ) -> Result<Vec<ContradictionRecord>, PorqueMemoryError> {
        let rows = if include_resolved {
            sqlx::query_as::<_, ContradictionSqlRow>(
                r#"SELECT id, memory_a_id, memory_b_id, domain, state, resolution,
                              detected_at, resolved_at
                       FROM contradictions
                       WHERE memory_a_id = $1 OR memory_b_id = $1
                       ORDER BY detected_at DESC"#,
            )
            .bind(memory_id)
            .fetch_all(&self.pool)
            .await?
        } else {
            sqlx::query_as::<_, ContradictionSqlRow>(
                r#"SELECT id, memory_a_id, memory_b_id, domain, state, resolution,
                              detected_at, resolved_at
                       FROM contradictions
                       WHERE (memory_a_id = $1 OR memory_b_id = $1)
                         AND lower(trim(state)) != 'resolved'
                       ORDER BY detected_at DESC"#,
            )
            .bind(memory_id)
            .fetch_all(&self.pool)
            .await?
        };

        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn fetch_active_contradictions_touching_any(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<ContradictionRecord>, PorqueMemoryError> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let rows = sqlx::query_as::<_, ContradictionSqlRow>(
            r#"SELECT id, memory_a_id, memory_b_id, domain, state, resolution,
                      detected_at, resolved_at
                 FROM contradictions
                WHERE lower(trim(state)) != 'resolved'
                  AND (memory_a_id = ANY($1) OR memory_b_id = ANY($1))
                ORDER BY id ASC"#,
        )
        .bind(ids)
        .fetch_all(&self.pool)
        .await?;

        Ok(rows.into_iter().map(|r| r.into_record()).collect())
    }

    async fn resolve_contradiction_record(
        &self,
        id: Uuid,
        hint: ContradictionResolve,
    ) -> Result<(), PorqueMemoryError> {
        let mark_resolved = hint.state.eq_ignore_ascii_case("resolved");
        sqlx::query(
            r#"UPDATE contradictions
                   SET resolution = COALESCE($2, resolution),
                       state = $3,
                       resolved_at = CASE WHEN $4 THEN NOW() ELSE resolved_at END
                 WHERE id = $1"#,
        )
        .bind(id)
        .bind(hint.resolution.as_deref())
        .bind(&hint.state)
        .bind(mark_resolved)
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::fallback_ilike_pattern;

    #[test]
    fn fallback_ilike_pattern_wraps_plain_text() {
        assert_eq!(fallback_ilike_pattern("hello"), "%hello%");
    }

    #[test]
    fn fallback_ilike_pattern_strips_like_metachars() {
        assert_eq!(fallback_ilike_pattern(r"50%\x"), "%50x%");
    }
}
