//! LLM-assisted pattern extraction from completed turns.

use sqlx::PgPool;
use uuid::Uuid;

#[cfg(feature = "server")]
use crate::config::PorqueConfig;
#[cfg(feature = "server")]
use crate::llm::LlmClient;
use crate::memory::{distill_window_patterns_with_fallback, MemoryType};
use crate::storage::{InsertProfileVersion, PorqueMemoryStore, PostgresMemoryStore, UpsertMemory};
use crate::PorqueMemoryError;

pub async fn extract_patterns_from_turns(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    start: chrono::DateTime<chrono::Utc>,
    end: chrono::DateTime<chrono::Utc>,
) -> Result<Vec<Uuid>, PorqueMemoryError> {
    let rows: Vec<(Uuid, String, String)> = sqlx::query_as(
        "SELECT id, input, COALESCE(response, '') FROM turns
         WHERE created_at >= $1 AND created_at < $2 AND response IS NOT NULL",
    )
    .bind(start)
    .bind(end)
    .fetch_all(pool)
    .await?;

    if rows.len() < 2 {
        return Ok(Vec::new());
    }

    #[cfg(feature = "server")]
    let llm = PorqueConfig::from_env()
        .ok()
        .and_then(|cfg| LlmClient::from_config(&cfg).ok());
    #[cfg(not(feature = "server"))]
    let llm = None;

    let turn_pairs: Vec<(String, String)> = rows
        .iter()
        .map(|(_, input, response)| (input.clone(), response.clone()))
        .collect();

    #[cfg(feature = "server")]
    let patterns = distill_window_patterns_with_fallback(llm.as_ref(), &turn_pairs).await;
    #[cfg(not(feature = "server"))]
    let patterns = distill_window_patterns_with_fallback(None, &turn_pairs).await;

    if patterns.is_empty() {
        return Ok(Vec::new());
    }

    let mut created = Vec::new();
    for pattern in patterns {
        let id = PorqueMemoryStore::upsert_memory(
            store,
            UpsertMemory {
                id: None,
                content: pattern.content,
                summary: pattern.summary,
                memory_type: MemoryType::Pattern,
                valid_from: Some(chrono::Utc::now()),
                valid_until: None,
                confidence: pattern.confidence,
                importance: pattern.importance,
                applies_when: Some(serde_json::to_value(&pattern.applies_when)?),
                projects: vec![],
                domain: pattern.domain.or_else(|| Some("general".into())),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".into(),
                qdrant_payload: serde_json::json!({}),
                enqueue_index: false,
            },
        )
        .await?;
        created.push(id);
    }
    Ok(created)
}

pub async fn propose_profile_candidate(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    pattern_ids: &[Uuid],
) -> Result<Option<Uuid>, PorqueMemoryError> {
    if pattern_ids.is_empty() {
        return Ok(None);
    }
    let latest = PorqueMemoryStore::fetch_latest_profile(store).await?;
    let next_version = latest.as_ref().map(|p| p.version + 1).unwrap_or(1);
    let mut profile_data = latest
        .map(|p| p.profile_data)
        .unwrap_or_else(|| serde_json::json!({ "preferences": [] }));

    if let Some(arr) = profile_data
        .get_mut("preferences")
        .and_then(|v| v.as_array_mut())
    {
        arr.push(serde_json::json!({
            "source_patterns": pattern_ids,
            "note": "consolidation candidate"
        }));
    }

    let candidate_id = Uuid::new_v4();
    sqlx::query(
        "INSERT INTO profile_candidates (id, proposed_version, profile_data, derived_from)
         VALUES ($1, $2, $3, $4)",
    )
    .bind(candidate_id)
    .bind(next_version)
    .bind(&profile_data)
    .bind(pattern_ids)
    .execute(pool)
    .await?;

    Ok(Some(candidate_id))
}

pub async fn apply_profile_candidate(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    candidate_id: Uuid,
) -> Result<Uuid, PorqueMemoryError> {
    let row: (i32, serde_json::Value, Vec<Uuid>) = sqlx::query_as(
        "SELECT proposed_version, profile_data, derived_from FROM profile_candidates
         WHERE id = $1 AND status = 'pending'",
    )
    .bind(candidate_id)
    .fetch_optional(pool)
    .await?
    .ok_or_else(|| PorqueMemoryError::NotFound(format!("candidate {candidate_id}")))?;

    let profile_id = PorqueMemoryStore::insert_profile_version(
        store,
        InsertProfileVersion {
            id: None,
            version: row.0,
            profile_data: row.1,
            derived_from: row.2,
            supersedes_id: None,
        },
    )
    .await?;

    sqlx::query(
        "UPDATE profile_candidates SET status = 'applied', applied_at = NOW() WHERE id = $1",
    )
    .bind(candidate_id)
    .execute(pool)
    .await?;

    Ok(profile_id)
}
