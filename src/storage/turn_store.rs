//! Postgres persistence for sessions, turns, and feedback.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::scope::AgentScope;
use crate::turn::types::{FeedbackRecord, SessionRecord, TurnRecord};
use crate::PorqueMemoryError;

#[async_trait]
pub trait TurnStore: Send + Sync {
    async fn create_session(
        &self,
        scope: &AgentScope,
        id: Option<Uuid>,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, PorqueMemoryError>;

    async fn get_session(
        &self,
        scope: &AgentScope,
        id: Uuid,
    ) -> Result<SessionRecord, PorqueMemoryError>;

    async fn next_turn_number(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<i32, PorqueMemoryError>;

    async fn insert_turn(
        &self,
        scope: &AgentScope,
        turn: InsertTurn,
    ) -> Result<TurnRecord, PorqueMemoryError>;

    async fn update_turn_response(
        &self,
        scope: &AgentScope,
        turn_id: Uuid,
        response: &str,
    ) -> Result<(), PorqueMemoryError>;

    async fn list_recent_turns(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        limit: i64,
    ) -> Result<Vec<TurnRecord>, PorqueMemoryError>;

    async fn get_turn(
        &self,
        scope: &AgentScope,
        turn_id: Uuid,
    ) -> Result<TurnRecord, PorqueMemoryError>;

    async fn insert_feedback(
        &self,
        scope: &AgentScope,
        row: InsertFeedback,
    ) -> Result<FeedbackRecord, PorqueMemoryError>;

    async fn list_signals_in_range(
        &self,
        scope: &AgentScope,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<FeedbackRecord>, PorqueMemoryError>;

    async fn count_matching_denials(
        &self,
        scope: &AgentScope,
        tool: &str,
        resource: &str,
    ) -> Result<i64, PorqueMemoryError>;

    async fn list_turns_in_range(
        &self,
        scope: &AgentScope,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<TurnRecord>, PorqueMemoryError>;
}

pub struct InsertTurn {
    pub id: Option<Uuid>,
    pub session_id: Uuid,
    pub turn_number: i32,
    pub input: String,
    pub modality: String,
    pub mode: String,
    pub mode_confidence: f64,
    pub system_prompt_hash: String,
    pub retrieval_query_id: Uuid,
    pub restructuring_state: serde_json::Value,
    pub profile_version: Option<i32>,
    pub context_snapshot: serde_json::Value,
}

pub struct InsertFeedback {
    pub id: Option<Uuid>,
    pub session_id: Uuid,
    pub turn_id: Option<Uuid>,
    pub source: String,
    pub target: String,
    pub signal: String,
    pub category: Option<String>,
    pub detected_by: String,
    pub confidence: f64,
    pub severity: f64,
    pub domain: Option<String>,
    pub payload: serde_json::Value,
}

#[derive(Clone)]
pub struct PostgresTurnStore {
    pool: PgPool,
}

impl PostgresTurnStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[derive(FromRow)]
struct SessionRow {
    id: Uuid,
    agent_id: String,
    created_at: DateTime<Utc>,
    metadata: serde_json::Value,
}

#[derive(FromRow)]
struct TurnRow {
    id: Uuid,
    agent_id: String,
    session_id: Uuid,
    turn_number: i32,
    input: String,
    modality: String,
    mode: String,
    mode_confidence: f64,
    system_prompt_hash: String,
    retrieval_query_id: Uuid,
    response: Option<String>,
    restructuring_state: serde_json::Value,
    profile_version: Option<i32>,
    context_snapshot: serde_json::Value,
    created_at: DateTime<Utc>,
}

#[derive(FromRow)]
struct FeedbackRow {
    id: Uuid,
    session_id: Uuid,
    turn_id: Option<Uuid>,
    source: String,
    target: String,
    signal: String,
    category: Option<String>,
    detected_by: String,
    confidence: f64,
    severity: f64,
    domain: Option<String>,
    payload: serde_json::Value,
    created_at: DateTime<Utc>,
}

#[async_trait]
impl TurnStore for PostgresTurnStore {
    async fn create_session(
        &self,
        scope: &AgentScope,
        id: Option<Uuid>,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, PorqueMemoryError> {
        let id = id.unwrap_or_else(Uuid::new_v4);
        let agent_key = scope.as_db_key();
        let row: Option<SessionRow> = sqlx::query_as(
            "INSERT INTO sessions (id, agent_id, metadata) VALUES ($1, $2, $3)
             ON CONFLICT (id) DO NOTHING
             RETURNING id, agent_id, created_at, metadata",
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(metadata)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(row) => Ok(SessionRecord {
                id: row.id,
                agent_id: row.agent_id,
                created_at: row.created_at,
                metadata: row.metadata,
            }),
            None => Err(PorqueMemoryError::Conflict(format!(
                "session {id} already exists"
            ))),
        }
    }

    async fn get_session(
        &self,
        scope: &AgentScope,
        id: Uuid,
    ) -> Result<SessionRecord, PorqueMemoryError> {
        let row: SessionRow =
            sqlx::query_as("SELECT id, agent_id, created_at, metadata FROM sessions WHERE id = $1")
                .bind(id)
                .fetch_optional(&self.pool)
                .await?
                .ok_or(PorqueMemoryError::SessionNotFound(id))?;

        let expected = scope.as_db_key();
        if row.agent_id != expected.as_ref() {
            return Err(PorqueMemoryError::Conflict(format!(
                "session {id} belongs to agent '{}', not '{}'",
                row.agent_id, expected
            )));
        }

        Ok(SessionRecord {
            id: row.id,
            agent_id: row.agent_id,
            created_at: row.created_at,
            metadata: row.metadata,
        })
    }

    async fn next_turn_number(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
    ) -> Result<i32, PorqueMemoryError> {
        self.get_session(scope, session_id).await?;
        let agent_key = scope.as_db_key();
        let n: Option<i32> = sqlx::query_scalar(
            "SELECT MAX(turn_number) FROM turns WHERE agent_id = $1 AND session_id = $2",
        )
        .bind(agent_key.as_ref())
        .bind(session_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(n.unwrap_or(0) + 1)
    }

    async fn insert_turn(
        &self,
        scope: &AgentScope,
        turn: InsertTurn,
    ) -> Result<TurnRecord, PorqueMemoryError> {
        self.get_session(scope, turn.session_id).await?;
        let id = turn.id.unwrap_or_else(Uuid::new_v4);
        let agent_key = scope.as_db_key();
        let row: TurnRow = sqlx::query_as(
            "INSERT INTO turns (
                id, agent_id, session_id, turn_number, input, modality, mode, mode_confidence,
                system_prompt_hash, retrieval_query_id, restructuring_state,
                profile_version, context_snapshot
             ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
             RETURNING id, agent_id, session_id, turn_number, input, modality, mode, mode_confidence,
                       system_prompt_hash, retrieval_query_id, response, restructuring_state,
                       profile_version, context_snapshot, created_at",
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(turn.session_id)
        .bind(turn.turn_number)
        .bind(turn.input)
        .bind(turn.modality)
        .bind(turn.mode)
        .bind(turn.mode_confidence)
        .bind(turn.system_prompt_hash)
        .bind(turn.retrieval_query_id)
        .bind(turn.restructuring_state)
        .bind(turn.profile_version)
        .bind(turn.context_snapshot)
        .fetch_one(&self.pool)
        .await?;
        Ok(row.into())
    }

    async fn update_turn_response(
        &self,
        scope: &AgentScope,
        turn_id: Uuid,
        response: &str,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let n = sqlx::query("UPDATE turns SET response = $3 WHERE id = $1 AND agent_id = $2")
            .bind(turn_id)
            .bind(agent_key.as_ref())
            .bind(response)
            .execute(&self.pool)
            .await?
            .rows_affected();
        if n == 0 {
            return Err(PorqueMemoryError::TurnNotFound(turn_id));
        }
        Ok(())
    }

    async fn list_recent_turns(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        limit: i64,
    ) -> Result<Vec<TurnRecord>, PorqueMemoryError> {
        self.get_session(scope, session_id).await?;
        let agent_key = scope.as_db_key();
        let rows: Vec<TurnRow> = sqlx::query_as(
            "SELECT id, agent_id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE agent_id = $1 AND session_id = $2
             ORDER BY turn_number DESC LIMIT $3",
        )
        .bind(agent_key.as_ref())
        .bind(session_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn get_turn(
        &self,
        scope: &AgentScope,
        turn_id: Uuid,
    ) -> Result<TurnRecord, PorqueMemoryError> {
        let row: TurnRow = sqlx::query_as(
            "SELECT id, agent_id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE id = $1",
        )
        .bind(turn_id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or(PorqueMemoryError::TurnNotFound(turn_id))?;

        let expected = scope.as_db_key();
        if row.agent_id != expected.as_ref() {
            return Err(PorqueMemoryError::Conflict(format!(
                "turn {turn_id} belongs to agent '{}', not '{}'",
                row.agent_id, expected
            )));
        }
        Ok(row.into())
    }

    async fn insert_feedback(
        &self,
        scope: &AgentScope,
        row: InsertFeedback,
    ) -> Result<FeedbackRecord, PorqueMemoryError> {
        self.get_session(scope, row.session_id).await?;
        if let Some(turn_id) = row.turn_id {
            let turn = self.get_turn(scope, turn_id).await?;
            if turn.session_id != row.session_id {
                return Err(PorqueMemoryError::Conflict(
                    "turn does not belong to session".into(),
                ));
            }
        }
        let bytes = serde_json::to_vec(&row.payload)?;
        if bytes.len() > crate::turn::MAX_SIGNAL_PAYLOAD_BYTES {
            return Err(PorqueMemoryError::InvalidSignal(
                "signal payload is too large".into(),
            ));
        }
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let fb: FeedbackRow = sqlx::query_as(
            "INSERT INTO feedback_signals
                (id, session_id, turn_id, source, target, signal, category, detected_by, confidence, severity, domain, payload)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
             RETURNING id, session_id, turn_id, source, target, signal, category, detected_by, confidence, severity, domain, payload, created_at",
        )
            .bind(id)
            .bind(row.session_id)
            .bind(row.turn_id)
            .bind(row.source)
            .bind(row.target)
            .bind(row.signal)
            .bind(row.category)
            .bind(row.detected_by)
            .bind(row.confidence)
            .bind(row.severity)
            .bind(row.domain)
            .bind(row.payload)
            .fetch_one(&self.pool)
            .await?;
        Ok(fb.into())
    }

    async fn list_signals_in_range(
        &self,
        scope: &AgentScope,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<FeedbackRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows: Vec<FeedbackRow> = sqlx::query_as(
            "SELECT id, session_id, turn_id, source, target, signal, category, detected_by, confidence, severity, domain, payload, created_at
             FROM feedback_signals fs
             JOIN sessions s ON s.id = fs.session_id
             WHERE s.agent_id = $1
               AND fs.created_at >= $2
               AND fs.created_at < $3
             ORDER BY fs.created_at ASC",
        )
            .bind(agent_key.as_ref())
            .bind(start)
            .bind(end)
            .fetch_all(&self.pool)
            .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn count_matching_denials(
        &self,
        scope: &AgentScope,
        tool: &str,
        resource: &str,
    ) -> Result<i64, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*)::bigint
             FROM feedback_signals fs
             JOIN sessions s ON s.id = fs.session_id
             WHERE s.agent_id = $1
               AND fs.signal = 'command_denied'
               AND COALESCE(fs.payload->>'tool', '') = $2
               AND COALESCE(fs.payload->>'resource', '') = $3",
        )
        .bind(agent_key.as_ref())
        .bind(tool)
        .bind(resource)
        .fetch_one(&self.pool)
        .await?;
        Ok(count)
    }

    async fn list_turns_in_range(
        &self,
        scope: &AgentScope,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<TurnRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows: Vec<TurnRow> = sqlx::query_as(
            "SELECT id, agent_id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE agent_id = $1 AND created_at >= $2 AND created_at < $3
             ORDER BY created_at ASC",
        )
        .bind(agent_key.as_ref())
        .bind(start)
        .bind(end)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }
}

impl From<TurnRow> for TurnRecord {
    fn from(row: TurnRow) -> Self {
        Self {
            id: row.id,
            agent_id: row.agent_id,
            session_id: row.session_id,
            turn_number: row.turn_number,
            input: row.input,
            modality: row.modality,
            mode: row.mode,
            mode_confidence: row.mode_confidence,
            system_prompt_hash: row.system_prompt_hash,
            retrieval_query_id: row.retrieval_query_id,
            response: row.response,
            restructuring_state: row.restructuring_state,
            profile_version: row.profile_version,
            context_snapshot: row.context_snapshot,
            created_at: row.created_at,
        }
    }
}

impl From<FeedbackRow> for FeedbackRecord {
    fn from(row: FeedbackRow) -> Self {
        Self {
            id: row.id,
            session_id: row.session_id,
            turn_id: row.turn_id,
            source: row.source,
            target: row.target,
            signal: row.signal,
            category: row.category,
            detected_by: row.detected_by,
            confidence: row.confidence,
            severity: row.severity,
            domain: row.domain,
            payload: row.payload,
            created_at: row.created_at,
        }
    }
}
