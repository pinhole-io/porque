//! Domain restructuring metrics and state transitions.

use sqlx::PgPool;

use crate::JarvisMemoryError;

pub async fn active_restructuring_domains(pool: &PgPool) -> Result<Vec<String>, JarvisMemoryError> {
    let rows: Vec<String> = sqlx::query_scalar(
        "SELECT domain FROM restructuring_domains WHERE state = 'restructuring'",
    )
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

pub async fn refresh_domain_metrics(pool: &PgPool) -> Result<(), JarvisMemoryError> {
    let domains: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT COALESCE(domain, 'general') FROM feedback_signals WHERE created_at > NOW() - INTERVAL '7 days'",
    )
    .fetch_all(pool)
    .await?;

    for domain in domains {
        let correction_rate: f64 = sqlx::query_scalar(
            "SELECT COALESCE(
                COUNT(*) FILTER (WHERE signal = 'correction')::float /
                NULLIF(COUNT(*)::float, 0),
             0)
             FROM feedback_signals WHERE COALESCE(domain, 'general') = $1
             AND created_at > NOW() - INTERVAL '7 days'",
        )
        .bind(&domain)
        .fetch_one(pool)
        .await?;

        let contradiction_density: f64 = sqlx::query_scalar(
            "SELECT COALESCE(COUNT(*)::float / NULLIF(
                (SELECT COUNT(*) FROM memories WHERE COALESCE(domain, 'general') = $1)::float, 0),
             0)
             FROM contradictions c
             JOIN memories m ON m.id = c.memory_a_id
             WHERE COALESCE(m.domain, 'general') = $1 AND c.state = 'active'",
        )
        .bind(&domain)
        .fetch_one(pool)
        .await?;

        let state = if correction_rate > 0.25 || contradiction_density > 0.15 {
            "restructuring"
        } else if correction_rate > 0.1 {
            "contested"
        } else {
            "stable"
        };

        sqlx::query(
            "INSERT INTO restructuring_domains (domain, state, correction_rate, contradiction_density, updated_at)
             VALUES ($1, $2, $3, $4, NOW())
             ON CONFLICT (domain) DO UPDATE SET
               state = EXCLUDED.state,
               correction_rate = EXCLUDED.correction_rate,
               contradiction_density = EXCLUDED.contradiction_density,
               updated_at = NOW()",
        )
        .bind(&domain)
        .bind(state)
        .bind(correction_rate)
        .bind(contradiction_density)
        .execute(pool)
        .await?;

        if state == "restructuring" {
            sqlx::query(
                "UPDATE memories SET state = 'restructuring', updated_at = NOW()
                 WHERE COALESCE(domain, 'general') = $1 AND state = 'contested'",
            )
            .bind(&domain)
            .execute(pool)
            .await?;
        }
    }

    Ok(())
}
