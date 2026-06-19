//! Consequential-action audit log (Postgres-canonical).

use sqlx::PgPool;
use uuid::Uuid;

use crate::JarvisMemoryError;

#[derive(Debug, Clone, serde::Serialize)]
pub struct AuditEvent {
    pub action_type: String,
    pub description: String,
    pub domain: Option<String>,
    pub autonomy_level: i32,
    pub user_confirmed: bool,
    pub outcome: Option<String>,
    pub reversibility: Option<String>,
    pub payload: serde_json::Value,
}

pub async fn record_audit_event(
    pool: &PgPool,
    turn_id: Option<Uuid>,
    event: AuditEvent,
) -> Result<Uuid, JarvisMemoryError> {
    let id = Uuid::new_v4();
    sqlx::query(
        "INSERT INTO audit_events
            (id, turn_id, action_type, description, domain, autonomy_level,
             user_confirmed, outcome, reversibility, payload)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
    )
    .bind(id)
    .bind(turn_id)
    .bind(event.action_type)
    .bind(event.description)
    .bind(event.domain)
    .bind(event.autonomy_level)
    .bind(event.user_confirmed)
    .bind(event.outcome)
    .bind(event.reversibility)
    .bind(event.payload)
    .execute(pool)
    .await?;
    Ok(id)
}
