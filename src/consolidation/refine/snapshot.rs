//! Snapshot and undo for harness refine apply.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::PorqueMemoryError;

use super::delta::HarnessDelta;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineSnapshot {
    pub id: Uuid,
    pub session_id: Uuid,
    pub proposal_id: Option<Uuid>,
    pub memory_ids: Vec<Uuid>,
    pub artifact_ids: Vec<Uuid>,
    pub profile_version_before: Option<i32>,
    pub profile_version_after: Option<i32>,
    pub bundle: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotBundle {
    pub delta: HarnessDelta,
    pub lesson_ids_by_slug: Vec<(String, Uuid)>,
}

pub async fn insert_snapshot(
    pool: &PgPool,
    session_id: Uuid,
    proposal_id: Option<Uuid>,
    memory_ids: &[Uuid],
    artifact_ids: &[Uuid],
    profile_version_before: Option<i32>,
    profile_version_after: Option<i32>,
    bundle: &SnapshotBundle,
) -> Result<RefineSnapshot, PorqueMemoryError> {
    let id = Uuid::new_v4();
    let bundle_json = serde_json::to_value(bundle)?;
    sqlx::query(
        "INSERT INTO harness_refine_snapshots
         (id, session_id, proposal_id, memory_ids, artifact_ids,
          profile_version_before, profile_version_after, bundle)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8)",
    )
    .bind(id)
    .bind(session_id)
    .bind(proposal_id)
    .bind(memory_ids)
    .bind(artifact_ids)
    .bind(profile_version_before)
    .bind(profile_version_after)
    .bind(&bundle_json)
    .execute(pool)
    .await?;
    get_snapshot(pool, id).await
}

pub async fn get_snapshot(pool: &PgPool, id: Uuid) -> Result<RefineSnapshot, PorqueMemoryError> {
    #[derive(FromRow)]
    struct Row {
        id: Uuid,
        session_id: Uuid,
        proposal_id: Option<Uuid>,
        memory_ids: Vec<Uuid>,
        artifact_ids: Vec<Uuid>,
        profile_version_before: Option<i32>,
        profile_version_after: Option<i32>,
        bundle: serde_json::Value,
        created_at: DateTime<Utc>,
    }
    let row: Row = sqlx::query_as(
        "SELECT id, session_id, proposal_id, memory_ids, artifact_ids,
                profile_version_before, profile_version_after, bundle, created_at
         FROM harness_refine_snapshots WHERE id = $1",
    )
    .bind(id)
    .fetch_optional(pool)
    .await?
    .ok_or_else(|| PorqueMemoryError::NotFound(format!("refine snapshot {id}")))?;

    Ok(RefineSnapshot {
        id: row.id,
        session_id: row.session_id,
        proposal_id: row.proposal_id,
        memory_ids: row.memory_ids,
        artifact_ids: row.artifact_ids,
        profile_version_before: row.profile_version_before,
        profile_version_after: row.profile_version_after,
        bundle: row.bundle,
        created_at: row.created_at,
    })
}

pub async fn latest_snapshot(
    pool: &PgPool,
    session_id: Uuid,
) -> Result<Option<RefineSnapshot>, PorqueMemoryError> {
    #[derive(FromRow)]
    struct Row {
        id: Uuid,
    }
    let row: Option<Row> = sqlx::query_as(
        "SELECT id FROM harness_refine_snapshots
         WHERE session_id = $1 ORDER BY created_at DESC LIMIT 1",
    )
    .bind(session_id)
    .fetch_optional(pool)
    .await?;
    match row {
        Some(r) => Ok(Some(get_snapshot(pool, r.id).await?)),
        None => Ok(None),
    }
}

/// Soft-undo: mark refine-created memories as superseded/invalid and drop artifacts.
pub async fn undo_latest(
    pool: &PgPool,
    session_id: Uuid,
) -> Result<Option<RefineSnapshot>, PorqueMemoryError> {
    let Some(snap) = latest_snapshot(pool, session_id).await? else {
        return Ok(None);
    };

    for mid in &snap.memory_ids {
        sqlx::query(
            "UPDATE memories
             SET state = 'contested', valid_until = NOW(), updated_at = NOW()
             WHERE id = $1",
        )
        .bind(mid)
        .execute(pool)
        .await?;
    }

    for aid in &snap.artifact_ids {
        sqlx::query("DELETE FROM artifact_contents WHERE artifact_id = $1")
            .bind(aid)
            .execute(pool)
            .await?;
        sqlx::query("DELETE FROM artifacts WHERE id = $1")
            .bind(aid)
            .execute(pool)
            .await?;
    }

    // Remove this snapshot so a subsequent undo targets the previous one.
    sqlx::query("DELETE FROM harness_refine_snapshots WHERE id = $1")
        .bind(snap.id)
        .execute(pool)
        .await?;

    Ok(Some(snap))
}
