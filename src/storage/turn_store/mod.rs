//! Postgres persistence for sessions, turns, and feedback.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::scope::AgentScope;
use crate::turn::types::{FeedbackRecord, SessionRecord, TurnRecord};
use crate::PorqueMemoryError;

mod turn_postgre;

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
