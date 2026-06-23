//! Postgres persistence for sessions, turns, and feedback.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::turn::types::{FeedbackRecord, SessionRecord, TurnRecord};
use crate::JarvisMemoryError;

#[async_trait]
pub trait TurnStore: Send + Sync {
    async fn create_session(
        &self,
        id: Option<Uuid>,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, JarvisMemoryError>;

    async fn get_session(&self, id: Uuid) -> Result<SessionRecord, JarvisMemoryError>;

    async fn next_turn_number(&self, session_id: Uuid) -> Result<i32, JarvisMemoryError>;

    async fn insert_turn(&self, turn: InsertTurn) -> Result<TurnRecord, JarvisMemoryError>;

    async fn update_turn_response(
        &self,
        turn_id: Uuid,
        response: &str,
    ) -> Result<(), JarvisMemoryError>;

    async fn list_recent_turns(
        &self,
        session_id: Uuid,
        limit: i64,
    ) -> Result<Vec<TurnRecord>, JarvisMemoryError>;

    async fn get_turn(&self, turn_id: Uuid) -> Result<TurnRecord, JarvisMemoryError>;

    async fn insert_feedback(
        &self,
        row: InsertFeedback,
    ) -> Result<FeedbackRecord, JarvisMemoryError>;

    async fn list_turns_in_range(
        &self,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<TurnRecord>, JarvisMemoryError>;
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
    pub turn_id: Uuid,
    pub source: String,
    pub target: String,
    pub signal: String,
    pub confidence: f64,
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
    created_at: DateTime<Utc>,
    metadata: serde_json::Value,
}

#[derive(FromRow)]
struct TurnRow {
    id: Uuid,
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
    turn_id: Uuid,
    source: String,
    target: String,
    signal: String,
    confidence: f64,
    domain: Option<String>,
    payload: serde_json::Value,
    created_at: DateTime<Utc>,
}

#[async_trait]
impl TurnStore for PostgresTurnStore {
    async fn create_session(
        &self,
        id: Option<Uuid>,
        metadata: serde_json::Value,
    ) -> Result<SessionRecord, JarvisMemoryError> {
        let id = id.unwrap_or_else(Uuid::new_v4);
        let row: SessionRow = sqlx::query_as(
            "INSERT INTO sessions (id, metadata) VALUES ($1, $2)
             RETURNING id, created_at, metadata",
        )
        .bind(id)
        .bind(metadata)
        .fetch_one(&self.pool)
        .await?;
        Ok(SessionRecord {
            id: row.id,
            created_at: row.created_at,
            metadata: row.metadata,
        })
    }

    async fn get_session(&self, id: Uuid) -> Result<SessionRecord, JarvisMemoryError> {
        let row: SessionRow =
            sqlx::query_as("SELECT id, created_at, metadata FROM sessions WHERE id = $1")
                .bind(id)
                .fetch_optional(&self.pool)
                .await?
                .ok_or(JarvisMemoryError::SessionNotFound(id))?;
        Ok(SessionRecord {
            id: row.id,
            created_at: row.created_at,
            metadata: row.metadata,
        })
    }

    async fn next_turn_number(&self, session_id: Uuid) -> Result<i32, JarvisMemoryError> {
        let n: Option<i32> =
            sqlx::query_scalar("SELECT MAX(turn_number) FROM turns WHERE session_id = $1")
                .bind(session_id)
                .fetch_one(&self.pool)
                .await?;
        Ok(n.unwrap_or(0) + 1)
    }

    async fn insert_turn(&self, turn: InsertTurn) -> Result<TurnRecord, JarvisMemoryError> {
        let id = turn.id.unwrap_or_else(Uuid::new_v4);
        let row: TurnRow = sqlx::query_as(
            "INSERT INTO turns (
                id, session_id, turn_number, input, modality, mode, mode_confidence,
                system_prompt_hash, retrieval_query_id, restructuring_state,
                profile_version, context_snapshot
             ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
             RETURNING id, session_id, turn_number, input, modality, mode, mode_confidence,
                       system_prompt_hash, retrieval_query_id, response, restructuring_state,
                       profile_version, context_snapshot, created_at",
        )
        .bind(id)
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
        turn_id: Uuid,
        response: &str,
    ) -> Result<(), JarvisMemoryError> {
        let n = sqlx::query("UPDATE turns SET response = $2 WHERE id = $1")
            .bind(turn_id)
            .bind(response)
            .execute(&self.pool)
            .await?
            .rows_affected();
        if n == 0 {
            return Err(JarvisMemoryError::TurnNotFound(turn_id));
        }
        Ok(())
    }

    async fn list_recent_turns(
        &self,
        session_id: Uuid,
        limit: i64,
    ) -> Result<Vec<TurnRecord>, JarvisMemoryError> {
        let rows: Vec<TurnRow> = sqlx::query_as(
            "SELECT id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE session_id = $1
             ORDER BY turn_number DESC LIMIT $2",
        )
        .bind(session_id)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    async fn get_turn(&self, turn_id: Uuid) -> Result<TurnRecord, JarvisMemoryError> {
        let row: TurnRow = sqlx::query_as(
            "SELECT id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE id = $1",
        )
        .bind(turn_id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or(JarvisMemoryError::TurnNotFound(turn_id))?;
        Ok(row.into())
    }

    async fn insert_feedback(
        &self,
        row: InsertFeedback,
    ) -> Result<FeedbackRecord, JarvisMemoryError> {
        let id = row.id.unwrap_or_else(Uuid::new_v4);
        let fb: FeedbackRow = sqlx::query_as(
            "INSERT INTO feedback_signals
                (id, turn_id, source, target, signal, confidence, domain, payload)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
             RETURNING id, turn_id, source, target, signal, confidence, domain, payload, created_at",
        )
        .bind(id)
        .bind(row.turn_id)
        .bind(row.source)
        .bind(row.target)
        .bind(row.signal)
        .bind(row.confidence)
        .bind(row.domain)
        .bind(row.payload)
        .fetch_one(&self.pool)
        .await?;
        Ok(fb.into())
    }

    async fn list_turns_in_range(
        &self,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<Vec<TurnRecord>, JarvisMemoryError> {
        let rows: Vec<TurnRow> = sqlx::query_as(
            "SELECT id, session_id, turn_number, input, modality, mode, mode_confidence,
                    system_prompt_hash, retrieval_query_id, response, restructuring_state,
                    profile_version, context_snapshot, created_at
             FROM turns WHERE created_at >= $1 AND created_at < $2
             ORDER BY created_at ASC",
        )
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
            turn_id: row.turn_id,
            source: row.source,
            target: row.target,
            signal: row.signal,
            confidence: row.confidence,
            domain: row.domain,
            payload: row.payload,
            created_at: row.created_at,
        }
    }
}
