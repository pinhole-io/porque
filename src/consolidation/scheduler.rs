//! Idempotent consolidation jobs.

use chrono::{DateTime, Duration, Utc};
use sqlx::PgPool;
use uuid::Uuid;

use crate::consolidation::pattern_extract::{
    extract_patterns_from_turns, propose_profile_candidate,
};
use crate::consolidation::restructuring::refresh_domain_metrics;
use crate::storage::PostgresMemoryStore;
use crate::PorqueMemoryError;

#[derive(Debug, Clone, Copy)]
pub enum ConsolidationJob {
    Nightly,
    Weekly,
}

impl ConsolidationJob {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nightly => "nightly",
            Self::Weekly => "weekly",
        }
    }
}

pub async fn run_job(
    job: ConsolidationJob,
    store: &PostgresMemoryStore,
    pool: &PgPool,
) -> Result<serde_json::Value, PorqueMemoryError> {
    let end = Utc::now();
    let start = match job {
        ConsolidationJob::Nightly => end - Duration::days(1),
        ConsolidationJob::Weekly => end - Duration::days(7),
    };

    if job_run_exists(pool, job.name(), start, end).await? {
        return Ok(serde_json::json!({ "skipped": true, "reason": "idempotent" }));
    }

    let run_id = Uuid::new_v4();
    insert_job_run(pool, run_id, job.name(), start, end, "running").await?;

    let result = match job {
        ConsolidationJob::Nightly => run_nightly(store, pool, start, end).await,
        ConsolidationJob::Weekly => run_weekly(store, pool, start, end).await,
    };

    match &result {
        Ok(summary) => {
            complete_job_run(pool, run_id, "completed", summary.clone()).await?;
        }
        Err(e) => {
            let _ = complete_job_run(
                pool,
                run_id,
                "failed",
                serde_json::json!({ "error": e.to_string() }),
            )
            .await;
        }
    }

    result
}

async fn run_nightly(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<serde_json::Value, PorqueMemoryError> {
    refresh_domain_metrics(pool).await?;
    let patterns = extract_patterns_from_turns(store, pool, start, end).await?;
    let candidate = propose_profile_candidate(store, pool, &patterns).await?;
    Ok(serde_json::json!({
        "patterns_created": patterns.len(),
        "profile_candidate": candidate,
    }))
}

async fn run_weekly(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<serde_json::Value, PorqueMemoryError> {
    let patterns = extract_patterns_from_turns(store, pool, start, end).await?;
    Ok(serde_json::json!({
        "cross_project_patterns": patterns.len(),
    }))
}

async fn job_run_exists(
    pool: &PgPool,
    job_name: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<bool, PorqueMemoryError> {
    let exists: bool = sqlx::query_scalar(
        "SELECT EXISTS(
            SELECT 1 FROM consolidation_job_runs
            WHERE job_name = $1 AND input_range_start = $2 AND input_range_end = $3
              AND status = 'completed'
        )",
    )
    .bind(job_name)
    .bind(start)
    .bind(end)
    .fetch_one(pool)
    .await?;
    Ok(exists)
}

async fn insert_job_run(
    pool: &PgPool,
    id: Uuid,
    job_name: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
    status: &str,
) -> Result<(), PorqueMemoryError> {
    sqlx::query(
        "INSERT INTO consolidation_job_runs (id, job_name, input_range_start, input_range_end, status)
         VALUES ($1,$2,$3,$4,$5)",
    )
    .bind(id)
    .bind(job_name)
    .bind(start)
    .bind(end)
    .bind(status)
    .execute(pool)
    .await?;
    Ok(())
}

async fn complete_job_run(
    pool: &PgPool,
    id: Uuid,
    status: &str,
    result: serde_json::Value,
) -> Result<(), PorqueMemoryError> {
    sqlx::query(
        "UPDATE consolidation_job_runs SET status = $2, result = $3, completed_at = NOW() WHERE id = $1",
    )
    .bind(id)
    .bind(status)
    .bind(result)
    .execute(pool)
    .await?;
    Ok(())
}

/// Background nightly/weekly consolidation. Abort the returned handle to stop.
pub fn spawn_scheduler(
    store: PostgresMemoryStore,
    pool: PgPool,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut nightly = tokio::time::interval(tokio::time::Duration::from_secs(86_400));
        let mut weekly = tokio::time::interval(tokio::time::Duration::from_secs(604_800));
        nightly.tick().await;
        weekly.tick().await;
        loop {
            tokio::select! {
                _ = nightly.tick() => {
                    let _ = run_job(ConsolidationJob::Nightly, &store, &pool).await;
                }
                _ = weekly.tick() => {
                    let _ = run_job(ConsolidationJob::Weekly, &store, &pool).await;
                }
            }
        }
    })
}
