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
    ClosestMatch, IdeaRecord, IdeaRunCounts, IdeaRunRecord, IdeaRunStage, IdeaSource, IdeaStatus,
    IdeaTestStatus, IdeaUserOutcome, NewIdeaRecord, UpdateRunProgress,
};
use crate::scope::AgentScope;
use crate::PorqueMemoryError;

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

#[async_trait]
impl IdeaStore for PostgresIdeaStore {
    async fn create_run(
        &self,
        scope: &AgentScope,
        topic: &str,
    ) -> Result<IdeaRunRecord, PorqueMemoryError> {
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"INSERT INTO idea_runs (id, agent_id, topic, stage)
               VALUES ($1, $2, $3, 'pending')
               RETURNING id, agent_id, topic, stage, rounds_completed, model_calls,
                         drafts_generated, filtered_out, prior_work_rejected, tests_run,
                         obvious_list, search_queries, incomplete_prior_work, error_message,
                         created_at, updated_at, completed_at"#,
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(topic.trim())
        .fetch_one(&self.pool)
        .await?;
        row.into_record()
    }

    async fn get_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Option<IdeaRunRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let row = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"SELECT id, agent_id, topic, stage, rounds_completed, model_calls,
                      drafts_generated, filtered_out, prior_work_rejected, tests_run,
                      obvious_list, search_queries, incomplete_prior_work, error_message,
                      created_at, updated_at, completed_at
                 FROM idea_runs
                WHERE id = $1 AND agent_id = $2"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .fetch_optional(&self.pool)
        .await?;
        row.map(IdeaRunSqlRow::into_record).transpose()
    }

    async fn list_runs(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRunRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaRunSqlRow>(
            r#"SELECT id, agent_id, topic, stage, rounds_completed, model_calls,
                      drafts_generated, filtered_out, prior_work_rejected, tests_run,
                      obvious_list, search_queries, incomplete_prior_work, error_message,
                      created_at, updated_at, completed_at
                 FROM idea_runs
                WHERE agent_id = $1
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaRunSqlRow::into_record).collect()
    }

    async fn update_run_progress(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
        progress: UpdateRunProgress,
    ) -> Result<(), PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let obvious_json = serde_json::to_value(&progress.obvious_list)?;
        let queries_json = serde_json::to_value(&progress.search_queries)?;
        let res = sqlx::query(
            r#"UPDATE idea_runs
                  SET stage = $3,
                      rounds_completed = $4,
                      model_calls = $5,
                      drafts_generated = $6,
                      filtered_out = $7,
                      prior_work_rejected = $8,
                      tests_run = $9,
                      obvious_list = $10,
                      search_queries = $11,
                      incomplete_prior_work = $12,
                      error_message = $13,
                      updated_at = NOW(),
                      completed_at = CASE WHEN $14 THEN COALESCE(completed_at, NOW()) ELSE completed_at END
                WHERE id = $1 AND agent_id = $2"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .bind(progress.stage.as_str())
        .bind(i32::try_from(progress.counts.rounds_completed).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.model_calls).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.drafts_generated).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.filtered_out).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.prior_work_rejected).unwrap_or(i32::MAX))
        .bind(i32::try_from(progress.counts.tests_run).unwrap_or(i32::MAX))
        .bind(obvious_json)
        .bind(queries_json)
        .bind(progress.incomplete_prior_work)
        .bind(progress.error_message)
        .bind(progress.completed)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea_run {run_id} not found in scope {}",
                agent_key
            )));
        }
        Ok(())
    }

    async fn mark_active_runs_interrupted(&self) -> Result<u64, PorqueMemoryError> {
        let res = sqlx::query(
            r#"UPDATE idea_runs
                  SET stage = 'interrupted',
                      error_message = COALESCE(error_message, 'interrupted by process restart'),
                      updated_at = NOW(),
                      completed_at = COALESCE(completed_at, NOW())
                WHERE stage NOT IN ('complete', 'interrupted', 'failed')"#,
        )
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected())
    }

    async fn insert_idea(
        &self,
        scope: &AgentScope,
        idea: NewIdeaRecord,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();
        let sources_json = serde_json::to_value(&idea.sources)?;
        let closest_json = idea
            .closest_match
            .as_ref()
            .map(serde_json::to_value)
            .transpose()?;
        let embedding_f64: Vec<f64> = idea.embedding.iter().map(|&x| f64::from(x)).collect();
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"INSERT INTO ideas (
                   id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                   novelty_rationale, sources, closest_match, status, rejection_reason,
                   test_status, evidence, embedding
               )
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
               RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                         novelty_rationale, sources, closest_match, status, rejection_reason,
                         test_status, evidence, embedding, user_outcome, outcome_note,
                         created_at, updated_at"#,
        )
        .bind(id)
        .bind(idea.run_id)
        .bind(agent_key.as_ref())
        .bind(idea.claim)
        .bind(idea.mechanism)
        .bind(idea.is_wild)
        .bind(idea.is_code)
        .bind(idea.novelty_rationale)
        .bind(sources_json)
        .bind(closest_json)
        .bind(idea.status.as_str())
        .bind(idea.rejection_reason)
        .bind(idea.test_status.as_str())
        .bind(idea.evidence)
        .bind(embedding_f64.as_slice())
        .fetch_one(&self.pool)
        .await?;
        row.into_record()
    }

    async fn list_ideas_for_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      created_at, updated_at
                 FROM ideas
                WHERE run_id = $1 AND agent_id = $2
                ORDER BY created_at ASC"#,
        )
        .bind(run_id)
        .bind(agent_key.as_ref())
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn list_recent_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      created_at, updated_at
                 FROM ideas
                WHERE agent_id = $1
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn list_unproven_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let agent_key = scope.as_db_key();
        let rows = sqlx::query_as::<_, IdeaSqlRow>(
            r#"SELECT id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                      novelty_rationale, sources, closest_match, status, rejection_reason,
                      test_status, evidence, embedding, user_outcome, outcome_note,
                      created_at, updated_at
                 FROM ideas
                WHERE agent_id = $1
                  AND status <> 'confirmed'
                  AND (user_outcome IS NULL OR user_outcome <> 'confirmed')
                ORDER BY created_at DESC
                LIMIT $2"#,
        )
        .bind(agent_key.as_ref())
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        rows.into_iter().map(IdeaSqlRow::into_record).collect()
    }

    async fn record_outcome(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        outcome: IdeaUserOutcome,
        note: Option<&str>,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let next_status = outcome_status(outcome);
        let row = sqlx::query_as::<_, IdeaSqlRow>(
            r#"UPDATE ideas
                  SET user_outcome = $3,
                      outcome_note = COALESCE($4, outcome_note),
                      status = $5,
                      updated_at = NOW()
                WHERE id = $1 AND agent_id = $2
                RETURNING id, run_id, agent_id, claim, mechanism, is_wild, is_code,
                          novelty_rationale, sources, closest_match, status, rejection_reason,
                          test_status, evidence, embedding, user_outcome, outcome_note,
                          created_at, updated_at"#,
        )
        .bind(idea_id)
        .bind(agent_key.as_ref())
        .bind(outcome.as_str())
        .bind(note)
        .bind(next_status.as_str())
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| {
            PorqueMemoryError::Conflict(format!("idea {idea_id} not found in scope {agent_key}"))
        })?;
        row.into_record()
    }
}

fn outcome_status(outcome: IdeaUserOutcome) -> IdeaStatus {
    match outcome {
        IdeaUserOutcome::Confirmed | IdeaUserOutcome::TestedOk => IdeaStatus::Confirmed,
        IdeaUserOutcome::Dismissed => IdeaStatus::Dismissed,
        IdeaUserOutcome::TestedFailed => IdeaStatus::Failed,
    }
}

/// In-memory [`IdeaStore`] for unit and engine tests.
#[derive(Default)]
pub struct InMemoryIdeaStore {
    runs: RwLock<Vec<IdeaRunRecord>>,
    ideas: RwLock<Vec<IdeaRecord>>,
}

impl InMemoryIdeaStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl IdeaStore for InMemoryIdeaStore {
    async fn create_run(
        &self,
        scope: &AgentScope,
        topic: &str,
    ) -> Result<IdeaRunRecord, PorqueMemoryError> {
        let now = Utc::now();
        let run = IdeaRunRecord {
            id: Uuid::new_v4(),
            agent_id: scope.as_db_key().into_owned(),
            topic: topic.trim().to_string(),
            stage: IdeaRunStage::Pending,
            counts: IdeaRunCounts::default(),
            obvious_list: Vec::new(),
            search_queries: Vec::new(),
            incomplete_prior_work: false,
            error_message: None,
            created_at: now,
            updated_at: now,
            completed_at: None,
        };
        self.runs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(run.clone());
        Ok(run)
    }

    async fn get_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Option<IdeaRunRecord>, PorqueMemoryError> {
        let key = scope.as_db_key();
        Ok(self
            .runs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|r| r.id == run_id && r.agent_id == key.as_ref())
            .cloned())
    }

    async fn list_runs(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRunRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRunRecord> = self
            .runs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|r| r.agent_id == key.as_ref())
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn update_run_progress(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
        progress: UpdateRunProgress,
    ) -> Result<(), PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut runs = self.runs.write().unwrap_or_else(|e| e.into_inner());
        let Some(run) = runs
            .iter_mut()
            .find(|r| r.id == run_id && r.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea_run {run_id} not found in scope {key}"
            )));
        };
        run.stage = progress.stage;
        run.counts = progress.counts;
        run.obvious_list = progress.obvious_list;
        run.search_queries = progress.search_queries;
        run.incomplete_prior_work = progress.incomplete_prior_work;
        run.error_message = progress.error_message;
        run.updated_at = Utc::now();
        if progress.completed && run.completed_at.is_none() {
            run.completed_at = Some(run.updated_at);
        }
        Ok(())
    }

    async fn mark_active_runs_interrupted(&self) -> Result<u64, PorqueMemoryError> {
        let now = Utc::now();
        let mut runs = self.runs.write().unwrap_or_else(|e| e.into_inner());
        let mut count = 0u64;
        for run in runs.iter_mut() {
            if !run.stage.is_terminal() {
                run.stage = IdeaRunStage::Interrupted;
                if run.error_message.is_none() {
                    run.error_message = Some("interrupted by process restart".to_string());
                }
                run.updated_at = now;
                if run.completed_at.is_none() {
                    run.completed_at = Some(now);
                }
                count += 1;
            }
        }
        Ok(count)
    }

    async fn insert_idea(
        &self,
        scope: &AgentScope,
        idea: NewIdeaRecord,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let now = Utc::now();
        let rec = IdeaRecord {
            id: Uuid::new_v4(),
            run_id: idea.run_id,
            agent_id: scope.as_db_key().into_owned(),
            claim: idea.claim,
            mechanism: idea.mechanism,
            is_wild: idea.is_wild,
            is_code: idea.is_code,
            novelty_rationale: idea.novelty_rationale,
            sources: idea.sources,
            closest_match: idea.closest_match,
            status: idea.status,
            rejection_reason: idea.rejection_reason,
            test_status: idea.test_status,
            evidence: idea.evidence,
            embedding: idea.embedding,
            user_outcome: None,
            outcome_note: None,
            created_at: now,
            updated_at: now,
        };
        self.ideas
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(rec.clone());
        Ok(rec)
    }

    async fn list_ideas_for_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        let key = scope.as_db_key();
        Ok(self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| i.run_id == run_id && i.agent_id == key.as_ref())
            .cloned()
            .collect())
    }

    async fn list_recent_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRecord> = self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| i.agent_id == key.as_ref())
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn list_unproven_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRecord> = self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| {
                i.agent_id == key.as_ref()
                    && i.status != IdeaStatus::Confirmed
                    && i.user_outcome != Some(IdeaUserOutcome::Confirmed)
            })
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn record_outcome(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        outcome: IdeaUserOutcome,
        note: Option<&str>,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut ideas = self.ideas.write().unwrap_or_else(|e| e.into_inner());
        let Some(idea) = ideas
            .iter_mut()
            .find(|i| i.id == idea_id && i.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {key}"
            )));
        };
        idea.user_outcome = Some(outcome);
        if let Some(n) = note {
            idea.outcome_note = Some(n.to_string());
        }
        idea.status = outcome_status(outcome);
        idea.updated_at = Utc::now();
        Ok(idea.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scope::AgentId;

    #[tokio::test]
    async fn in_memory_store_enforces_scope_isolation_and_restart_interruption() {
        let store = InMemoryIdeaStore::new();
        let owner = AgentScope::Owner;
        let bot = AgentScope::Bot(AgentId::new("scout").unwrap());

        let run = store.create_run(&owner, "rust memory").await.unwrap();
        assert!(store.get_run(&bot, run.id).await.unwrap().is_none());
        assert!(store.get_run(&owner, run.id).await.unwrap().is_some());

        let err = store
            .update_run_progress(
                &bot,
                run.id,
                UpdateRunProgress {
                    stage: IdeaRunStage::Research,
                    counts: IdeaRunCounts::default(),
                    obvious_list: vec![],
                    search_queries: vec![],
                    incomplete_prior_work: false,
                    error_message: None,
                    completed: false,
                },
            )
            .await
            .expect_err("cross-scope update must fail");
        assert!(err.to_string().contains("not found"));

        let idea = store
            .insert_idea(
                &owner,
                NewIdeaRecord {
                    run_id: run.id,
                    claim: "test claim".into(),
                    mechanism: "test mechanism".into(),
                    is_wild: false,
                    is_code: false,
                    novelty_rationale: "because".into(),
                    sources: vec![],
                    closest_match: None,
                    status: IdeaStatus::Selected,
                    rejection_reason: None,
                    test_status: IdeaTestStatus::UserTestProvided,
                    evidence: "run cargo test".into(),
                    embedding: vec![1.0, 0.0],
                },
            )
            .await
            .unwrap();
        assert_eq!(
            store.list_unproven_ideas(&owner, 10).await.unwrap().len(),
            1
        );
        assert_eq!(store.list_unproven_ideas(&bot, 10).await.unwrap().len(), 0);

        store
            .record_outcome(
                &owner,
                idea.id,
                IdeaUserOutcome::Confirmed,
                Some("verified"),
            )
            .await
            .unwrap();
        assert!(store
            .list_unproven_ideas(&owner, 10)
            .await
            .unwrap()
            .is_empty());

        let interrupted = store.mark_active_runs_interrupted().await.unwrap();
        assert_eq!(interrupted, 1);
        let after = store.get_run(&owner, run.id).await.unwrap().unwrap();
        assert_eq!(after.stage, IdeaRunStage::Interrupted);
    }
}
