//! Training log outbox (Postgres-canonical; ClickHouse drainer optional).

use sqlx::PgPool;
use uuid::Uuid;

use crate::JarvisMemoryError;

pub async fn enqueue_training_row(
    pool: &PgPool,
    turn_id: Uuid,
    payload: serde_json::Value,
) -> Result<i64, JarvisMemoryError> {
    let id: i64 = sqlx::query_scalar(
        "INSERT INTO training_outbox (turn_id, payload) VALUES ($1, $2) RETURNING id",
    )
    .bind(turn_id)
    .bind(payload)
    .fetch_one(pool)
    .await?;
    Ok(id)
}

pub async fn drain_training_outbox(pool: &PgPool, batch: i64) -> Result<usize, JarvisMemoryError> {
    let rows: Vec<(i64, serde_json::Value)> = sqlx::query_as(
        "SELECT id, payload FROM training_outbox WHERE processed_at IS NULL ORDER BY id LIMIT $1",
    )
    .bind(batch)
    .fetch_all(pool)
    .await?;

    for (id, _payload) in &rows {
        #[cfg(feature = "clickhouse")]
        {
            let _ = crate::training::clickhouse::insert_training_row(_payload).await;
        }
        sqlx::query("UPDATE training_outbox SET processed_at = NOW() WHERE id = $1")
            .bind(id)
            .execute(pool)
            .await?;
    }
    Ok(rows.len())
}

pub async fn load_signal_weights(pool: &PgPool) -> Result<serde_json::Value, JarvisMemoryError> {
    let rules: Option<serde_json::Value> =
        sqlx::query_scalar("SELECT rules FROM signal_weights WHERE name = 'default' LIMIT 1")
            .fetch_optional(pool)
            .await?;
    Ok(rules.unwrap_or_else(|| {
        serde_json::json!({
            "correction": -1.0,
            "positive": 0.5,
            "ignored": -0.1
        })
    }))
}
