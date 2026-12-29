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

mod fact;
mod memory_idea;
mod postgres_memory_store;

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

#[cfg(test)]
mod tests;
