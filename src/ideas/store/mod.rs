//! Scoped storage for `idea_runs` and `ideas`.
//!
//! Ideas are stored exclusively in Postgres (with their embedding vectors) and
//! are never written to the Qdrant memory collection.

use std::sync::RwLock;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::ideas::types::{
    ClosestMatch, IdeaDecomposition, IdeaRecord, IdeaRunCounts, IdeaRunRecord, IdeaRunStage,
    IdeaSource, IdeaSpark, IdeaStatus, IdeaTestStatus, IdeaUserOutcome, NewIdeaRecord,
    UpdateRunProgress,
};
use crate::scope::AgentScope;
use crate::PorqueMemoryError;

mod in_memory_idea_store;
mod postgre;

pub use in_memory_idea_store::InMemoryIdeaStore;

/// Scoped repository for idea runs and generated ideas.
#[async_trait]
pub trait IdeaStore: Send + Sync {
    async fn create_run(
        &self,
        scope: &AgentScope,
        topic: &str,
    ) -> Result<IdeaRunRecord, PorqueMemoryError>;

    async fn get_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Option<IdeaRunRecord>, PorqueMemoryError>;

    async fn list_runs(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRunRecord>, PorqueMemoryError>;

    async fn update_run_progress(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
        progress: UpdateRunProgress,
    ) -> Result<(), PorqueMemoryError>;

    /// Mark any non-terminal runs (`stage` not `complete`/`interrupted`/`failed`) as `interrupted`.
    async fn mark_active_runs_interrupted(&self) -> Result<u64, PorqueMemoryError>;

    async fn insert_idea(
        &self,
        scope: &AgentScope,
        idea: NewIdeaRecord,
    ) -> Result<IdeaRecord, PorqueMemoryError>;

    async fn list_ideas_for_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError>;

    async fn list_recent_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError>;

    /// Unproven ideas (`status != confirmed` and `user_outcome != confirmed`) in `scope`.
    async fn list_unproven_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError>;

    async fn record_outcome(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        outcome: IdeaUserOutcome,
        note: Option<&str>,
    ) -> Result<IdeaRecord, PorqueMemoryError>;
}

/// Postgres-backed [`IdeaStore`].
#[derive(Clone)]
pub struct PostgresIdeaStore {
    pool: PgPool,
}

impl PostgresIdeaStore {
    #[must_use]
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[derive(Debug, Clone, FromRow)]
struct IdeaRunSqlRow {
    id: Uuid,
    agent_id: String,
    topic: String,
    stage: String,
    rounds_completed: i32,
    model_calls: i32,
    drafts_generated: i32,
    filtered_out: i32,
    prior_work_rejected: i32,
    tests_run: i32,
    obvious_list: serde_json::Value,
    search_queries: serde_json::Value,
    incomplete_prior_work: bool,
    decomposition: serde_json::Value,
    sparks: serde_json::Value,
    error_message: Option<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    completed_at: Option<DateTime<Utc>>,
}

impl IdeaRunSqlRow {
    fn into_record(self) -> Result<IdeaRunRecord, PorqueMemoryError> {
        let stage = IdeaRunStage::parse(&self.stage).ok_or_else(|| {
            PorqueMemoryError::InvalidState(format!("invalid idea_run stage {}", self.stage))
        })?;
        let obvious_list: Vec<String> = serde_json::from_value(self.obvious_list)?;
        let search_queries: Vec<String> = serde_json::from_value(self.search_queries)?;
        let decomposition: IdeaDecomposition =
            serde_json::from_value(self.decomposition).unwrap_or_default();
        let sparks: Vec<IdeaSpark> = serde_json::from_value(self.sparks).unwrap_or_default();
        Ok(IdeaRunRecord {
            id: self.id,
            agent_id: self.agent_id,
            topic: self.topic,
            stage,
            counts: IdeaRunCounts {
                rounds_completed: u32::try_from(self.rounds_completed).unwrap_or(0),
                model_calls: u32::try_from(self.model_calls).unwrap_or(0),
                drafts_generated: u32::try_from(self.drafts_generated).unwrap_or(0),
                filtered_out: u32::try_from(self.filtered_out).unwrap_or(0),
                prior_work_rejected: u32::try_from(self.prior_work_rejected).unwrap_or(0),
                tests_run: u32::try_from(self.tests_run).unwrap_or(0),
            },
            obvious_list,
            search_queries,
            incomplete_prior_work: self.incomplete_prior_work,
            decomposition,
            sparks,
            error_message: self.error_message,
            created_at: self.created_at,
            updated_at: self.updated_at,
            completed_at: self.completed_at,
        })
    }
}

#[derive(Debug, Clone, FromRow)]
struct IdeaSqlRow {
    id: Uuid,
    run_id: Uuid,
    agent_id: String,
    claim: String,
    mechanism: String,
    is_wild: bool,
    is_code: bool,
    novelty_rationale: String,
    sources: serde_json::Value,
    closest_match: Option<serde_json::Value>,
    status: String,
    rejection_reason: Option<String>,
    test_status: String,
    evidence: String,
    embedding: Vec<f64>,
    user_outcome: Option<String>,
    outcome_note: Option<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
}

impl IdeaSqlRow {
    fn into_record(self) -> Result<IdeaRecord, PorqueMemoryError> {
        let status = IdeaStatus::parse(&self.status).ok_or_else(|| {
            PorqueMemoryError::InvalidState(format!("invalid idea status {}", self.status))
        })?;
        let test_status = IdeaTestStatus::parse(&self.test_status).ok_or_else(|| {
            PorqueMemoryError::InvalidState(format!(
                "invalid idea test_status {}",
                self.test_status
            ))
        })?;
        let sources: Vec<IdeaSource> = serde_json::from_value(self.sources)?;
        let closest_match: Option<ClosestMatch> =
            self.closest_match.map(serde_json::from_value).transpose()?;
        let user_outcome = self
            .user_outcome
            .as_deref()
            .and_then(IdeaUserOutcome::parse);
        Ok(IdeaRecord {
            id: self.id,
            run_id: self.run_id,
            agent_id: self.agent_id,
            claim: self.claim,
            mechanism: self.mechanism,
            is_wild: self.is_wild,
            is_code: self.is_code,
            novelty_rationale: self.novelty_rationale,
            sources,
            closest_match,
            status,
            rejection_reason: self.rejection_reason,
            test_status,
            evidence: self.evidence,
            embedding: self.embedding.into_iter().map(|v| v as f32).collect(),
            user_outcome,
            outcome_note: self.outcome_note,
            created_at: self.created_at,
            updated_at: self.updated_at,
        })
    }
}

#[cfg(test)]
mod tests;
