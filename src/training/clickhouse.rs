//! ClickHouse training log writer (optional feature).

use crate::PorqueMemoryError;

pub async fn insert_training_row(payload: &serde_json::Value) -> Result<(), PorqueMemoryError> {
    let url = std::env::var("CLICKHOUSE_URL").unwrap_or_default();
    if url.is_empty() {
        return Ok(());
    }
    let client = clickhouse::Client::default().with_url(url);
    let body = payload.to_string();
    client
        .query("INSERT INTO porque_training_log FORMAT JSONEachRow")
        .bind(body)
        .execute()
        .await
        .map_err(|e| PorqueMemoryError::InvalidState(format!("clickhouse: {e}")))?;
    Ok(())
}
