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
use crate::scope::AgentScope;
use crate::storage::index_payload::finalize_memory_qdrant_payload;
use crate::storage::traits::{
    ContradictionResolve, IndexOutboxItem, InsertProfileVersion, InsertSuccessorHint,
    PorqueMemoryStore, UpsertContradictionEntry, UpsertGoal, UpsertMemory, UpsertMemoryEdge,
};
use crate::PorqueMemoryError;

#[derive(Debug, Clone, FromRow)]
struct MemorySqlRow {
    pub id: Uuid,
    pub agent_id: String,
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
            PorqueMemoryError::InvalidState(format!("unknown memory edge_type {}", self.edge_type))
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
    format!("%{}%", lexical.replace(['%', '\\'], ""))
}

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

    async fn verify_memory_scope(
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

#[async_trait]
impl PorqueMemoryStore for PostgresMemoryStore {
    async fn upsert_memory(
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

    async fn upsert_goal(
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
