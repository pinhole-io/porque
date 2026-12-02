//! Domain restructuring metrics and state transitions.

use sqlx::PgPool;

use crate::scope::AgentScope;
use crate::PorqueMemoryError;

pub async fn active_restructuring_domains(
    pool: &PgPool,
    scope: &AgentScope,
) -> Result<Vec<String>, PorqueMemoryError> {
    let agent_key = scope.as_db_key();
    let rows: Vec<String> = sqlx::query_scalar(
        "SELECT domain FROM restructuring_domains
         WHERE agent_id = $1 AND state = 'restructuring'
         ORDER BY domain ASC",
    )
    .bind(agent_key.as_ref())
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Weight of one signal in the domain friction rate.
///
/// Approvals and other signals weigh `0` and still count in the denominator.
#[must_use]
pub fn signal_friction_weight(signal: &str) -> f64 {
    match signal {
        "correction" => 1.0,
        "command_denied" => 0.8,
        "message_ignored" => 0.5,
        "turn_cancelled" => 0.4,
        _ => 0.0,
    }
}

/// Mean weighted friction in `[0, 1]`.
#[must_use]
pub fn friction_rate(signals: &[(String, f64)]) -> f64 {
    if signals.is_empty() {
        return 0.0;
    }
    let weighted: f64 = signals
        .iter()
        .map(|(signal, severity)| signal_friction_weight(signal) * severity.clamp(0.0, 1.0))
        .sum();
    (weighted / signals.len() as f64).clamp(0.0, 1.0)
}

fn threshold_domain_state(correction_rate: f64, contradiction_density: f64) -> &'static str {
    if correction_rate > 0.25 || contradiction_density > 0.15 {
        "restructuring"
    } else if correction_rate > 0.1 {
        "contested"
    } else {
        "stable"
    }
}

fn in_gray_band(correction_rate: f64, contradiction_density: f64) -> bool {
    let near_correction =
        (0.08..0.12).contains(&correction_rate) || (0.22..0.28).contains(&correction_rate);
    let near_density = (0.12..0.18).contains(&contradiction_density);
    near_correction || near_density
}

#[cfg(feature = "server")]
async fn domain_state_label(correction_rate: f64, contradiction_density: f64) -> &'static str {
    use crate::llm::SystemOneClient;
    use superglue::providers::{ProviderCredentials, ProviderId};

    let threshold = threshold_domain_state(correction_rate, contradiction_density);
    if !in_gray_band(correction_rate, contradiction_density) {
        return threshold;
    }
    let creds = ProviderCredentials::from_env();
    if !creds.has_key(ProviderId::TypeSafe) {
        return threshold;
    }
    let Some(system_one) = SystemOneClient::from_parts(creds, "typesafe:jev-latest") else {
        return threshold;
    };
    domain_state_from_system_one(
        &system_one,
        correction_rate,
        contradiction_density,
        threshold,
    )
    .await
}

#[cfg(feature = "server")]
async fn domain_state_from_system_one(
    system_one: &crate::llm::SystemOneClient,
    correction_rate: f64,
    contradiction_density: f64,
    threshold: &'static str,
) -> &'static str {
    use superglue::judge::JudgeInput;

    let state = serde_json::json!({
        "correction_rate": correction_rate,
        "contradiction_density": contradiction_density,
        "threshold_label": threshold,
    });
    let Ok(verdict) = system_one
        .judge(domain_state_judge(), JudgeInput::json(state))
        .await
    else {
        return threshold;
    };
    match verdict.text("state") {
        Some("stable") => "stable",
        Some("contested") => "contested",
        Some("restructuring") => "restructuring",
        _ => threshold,
    }
}

#[cfg(feature = "server")]
fn domain_state_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError, UnknownPolicy};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.domain_state")
            .on_error(OnError::Empty)
            .choice("state", "What is the memory-domain health label?")
            .option("stable", "Rates are noise. Domain is stable.")
            .option(
                "contested",
                "User corrections or contradictions are rising.",
            )
            .option("restructuring", "The domain needs a rewrite.")
            .done()
            .choice_output("state", "state")
            .min_confidence(crate::llm::CHOICE_MIN_CONFIDENCE)
            .on_unknown(UnknownPolicy::Omit)
            .done()
            .build()
            .expect("domain state judge")
    })
}

#[cfg(not(feature = "server"))]
async fn domain_state_label(correction_rate: f64, contradiction_density: f64) -> &'static str {
    threshold_domain_state(correction_rate, contradiction_density)
}

pub async fn refresh_domain_metrics(
    pool: &PgPool,
    scope: &AgentScope,
) -> Result<(), PorqueMemoryError> {
    let agent_key = scope.as_db_key();
    let domains: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT COALESCE(fs.domain, 'general')
         FROM feedback_signals fs
         JOIN sessions s ON s.id = fs.session_id
         WHERE s.agent_id = $1
           AND fs.created_at > NOW() - INTERVAL '7 days'",
    )
    .bind(agent_key.as_ref())
    .fetch_all(pool)
    .await?;

    for domain in domains {
        let rows: Vec<(String, f64)> = sqlx::query_as(
            "SELECT fs.signal, fs.severity
             FROM feedback_signals fs
             JOIN sessions s ON s.id = fs.session_id
             WHERE s.agent_id = $1
               AND COALESCE(fs.domain, 'general') = $2
               AND fs.created_at > NOW() - INTERVAL '7 days'",
        )
        .bind(agent_key.as_ref())
        .bind(&domain)
        .fetch_all(pool)
        .await?;
        let correction_rate = friction_rate(&rows);

        let contradiction_density: f64 = sqlx::query_scalar(
            "SELECT COALESCE(COUNT(*)::float / NULLIF(
                (SELECT COUNT(*) FROM memories WHERE agent_id = $1 AND COALESCE(domain, 'general') = $2)::float,
                0
             ), 0)
             FROM contradictions c
             JOIN memories m ON m.id = c.memory_a_id
             WHERE m.agent_id = $1
               AND COALESCE(m.domain, 'general') = $2
               AND c.state = 'active'",
        )
        .bind(agent_key.as_ref())
        .bind(&domain)
        .fetch_one(pool)
        .await?;

        let state = domain_state_label(correction_rate, contradiction_density).await;

        sqlx::query(
            "INSERT INTO restructuring_domains (
                agent_id, domain, state, correction_rate, contradiction_density, updated_at
             )
             VALUES ($1, $2, $3, $4, $5, NOW())
             ON CONFLICT (agent_id, domain) DO UPDATE SET
               state = EXCLUDED.state,
               correction_rate = EXCLUDED.correction_rate,
               contradiction_density = EXCLUDED.contradiction_density,
               updated_at = NOW()",
        )
        .bind(agent_key.as_ref())
        .bind(&domain)
        .bind(state)
        .bind(correction_rate)
        .bind(contradiction_density)
        .execute(pool)
        .await?;

        if state == "restructuring" {
            sqlx::query(
                "UPDATE memories SET state = 'restructuring', updated_at = NOW()
                 WHERE COALESCE(domain, 'general') = $1
                   AND agent_id = $2
                   AND state = 'contested'",
            )
            .bind(&domain)
            .bind(agent_key.as_ref())
            .execute(pool)
            .await?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_rates_use_thresholds() {
        assert_eq!(threshold_domain_state(0.0, 0.0), "stable");
        assert_eq!(threshold_domain_state(0.2, 0.0), "contested");
        assert_eq!(threshold_domain_state(0.3, 0.0), "restructuring");
        assert_eq!(threshold_domain_state(0.0, 0.2), "restructuring");
        assert!(!in_gray_band(0.0, 0.0));
        assert!(!in_gray_band(0.2, 0.0));
        assert!(in_gray_band(0.10, 0.0));
        assert!(in_gray_band(0.0, 0.15));
    }

    #[test]
    fn friction_rate_weights_negative_signals() {
        let rows = vec![
            ("correction".into(), 1.0),
            ("command_approved".into(), 1.0),
            ("message_ignored".into(), 1.0),
        ];
        let rate = friction_rate(&rows);
        assert!((rate - (1.0 + 0.0 + 0.5) / 3.0).abs() < 1e-9);
        assert_eq!(friction_rate(&[]), 0.0);
    }

    #[cfg(feature = "server")]
    mod system_one {
        use super::*;
        use crate::llm::system_one::test_client_for;
        use serde_json::json;
        use std::time::Duration;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        fn choice_body(choice: &str, confidence: f64) -> serde_json::Value {
            json!({
                "model": "jev-latest",
                "answers": {
                    "state": {
                        "type": "choice",
                        "choice": choice,
                        "probabilities": {},
                        "confidence": confidence
                    }
                },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })
        }

        #[tokio::test]
        async fn gray_band_uses_choice() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(choice_body("contested", 0.9)),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let label = domain_state_from_system_one(&system_one, 0.10, 0.0, "stable").await;
            assert_eq!(label, "contested");
        }

        #[tokio::test]
        async fn gray_band_timeout_keeps_threshold() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(choice_body("restructuring", 0.9))
                        .set_delay(Duration::from_secs(2)),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
            let label = domain_state_from_system_one(&system_one, 0.10, 0.0, "stable").await;
            assert_eq!(label, "stable");
        }
    }
}
