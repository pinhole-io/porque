//! Idempotent per-scope consolidation jobs.

use chrono::{DateTime, Duration, Utc};
use sqlx::PgPool;
use uuid::Uuid;

use crate::consolidation::pattern_extract::{
    extract_patterns_from_turns, propose_profile_candidate,
};
use crate::consolidation::restructuring::refresh_domain_metrics;
use crate::scope::AgentScope;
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
    run_job_in_window(job, store, pool, start, end).await
}

pub async fn run_job_in_window(
    job: ConsolidationJob,
    store: &PostgresMemoryStore,
    pool: &PgPool,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<serde_json::Value, PorqueMemoryError> {
    let scopes = discover_active_scopes(pool, start, end).await?;
    let mut per_scope = serde_json::Map::with_capacity(scopes.len());

    for scope in &scopes {
        let agent_key = scope.as_db_key();
        if job_run_exists(pool, &agent_key, job.name(), start, end).await? {
            per_scope.insert(
                agent_key.into_owned(),
                serde_json::json!({ "skipped": true, "reason": "idempotent" }),
            );
            continue;
        }

        let run_id = Uuid::new_v4();
        insert_job_run(pool, run_id, &agent_key, job.name(), start, end, "running").await?;

        let result = match job {
            ConsolidationJob::Nightly => run_nightly(store, pool, scope, start, end).await,
            ConsolidationJob::Weekly => run_weekly(store, pool, scope, start, end).await,
        };

        match result {
            Ok(summary) => {
                complete_job_run(pool, run_id, &agent_key, "completed", summary.clone()).await?;
                per_scope.insert(agent_key.into_owned(), summary);
            }
            Err(e) => {
                let _ = complete_job_run(
                    pool,
                    run_id,
                    &agent_key,
                    "failed",
                    serde_json::json!({ "error": e.to_string() }),
                )
                .await;
                return Err(e);
            }
        }
    }

    Ok(serde_json::json!({
        "job": job.name(),
        "scopes": per_scope,
    }))
}

async fn discover_active_scopes(
    pool: &PgPool,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<Vec<AgentScope>, PorqueMemoryError> {
    let raw_keys: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT agent_id FROM (
            SELECT t.agent_id
            FROM turns t
            WHERE t.created_at >= $1 AND t.created_at < $2
            UNION
            SELECT t.agent_id
            FROM feedback_signals fs
            JOIN turns t ON t.id = fs.turn_id
            WHERE fs.created_at >= $1 AND fs.created_at < $2
         ) active_agents
         ORDER BY agent_id ASC",
    )
    .bind(start)
    .bind(end)
    .fetch_all(pool)
    .await?;

    if raw_keys.is_empty() {
        return Ok(vec![AgentScope::Owner]);
    }

    let mut out = Vec::with_capacity(raw_keys.len());
    for raw in raw_keys {
        out.push(AgentScope::from_db_key(&raw)?);
    }
    Ok(out)
}

async fn run_nightly(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    scope: &AgentScope,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<serde_json::Value, PorqueMemoryError> {
    refresh_domain_metrics(pool, scope).await?;
    let patterns = extract_patterns_from_turns(store, pool, scope, start, end).await?;
    let candidate = propose_profile_candidate(store, pool, scope, &patterns).await?;
    Ok(serde_json::json!({
        "patterns_created": patterns.len(),
        "profile_candidate": candidate,
    }))
}

async fn run_weekly(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    scope: &AgentScope,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<serde_json::Value, PorqueMemoryError> {
    let patterns = extract_patterns_from_turns(store, pool, scope, start, end).await?;
    Ok(serde_json::json!({
        "cross_project_patterns": patterns.len(),
    }))
}

async fn job_run_exists(
    pool: &PgPool,
    agent_key: &str,
    job_name: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
) -> Result<bool, PorqueMemoryError> {
    let exists: bool = sqlx::query_scalar(
        "SELECT EXISTS(
            SELECT 1 FROM consolidation_job_runs
            WHERE agent_id = $1
              AND job_name = $2
              AND input_range_start = $3
              AND input_range_end = $4
              AND status = 'completed'
        )",
    )
    .bind(agent_key)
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
    agent_key: &str,
    job_name: &str,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
    status: &str,
) -> Result<(), PorqueMemoryError> {
    sqlx::query(
        "INSERT INTO consolidation_job_runs (
            id, agent_id, job_name, input_range_start, input_range_end, status
         )
         VALUES ($1,$2,$3,$4,$5,$6)",
    )
    .bind(id)
    .bind(agent_key)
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
    agent_key: &str,
    status: &str,
    result: serde_json::Value,
) -> Result<(), PorqueMemoryError> {
    sqlx::query(
        "UPDATE consolidation_job_runs
         SET status = $3, result = $4, completed_at = NOW()
         WHERE id = $1 AND agent_id = $2",
    )
    .bind(id)
    .bind(agent_key)
    .bind(status)
    .bind(result)
    .execute(pool)
    .await?;
    Ok(())
}

/// Background nightly/weekly consolidation. Abort the returned handle to stop.
pub fn spawn_scheduler(store: PostgresMemoryStore, pool: PgPool) -> tokio::task::JoinHandle<()> {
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
