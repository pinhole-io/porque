//! Conversation mode from System One.

use std::sync::OnceLock;

use crate::error::PorqueError;
use crate::llm::SystemOneClient;
use crate::turn::types::{ConversationMode, ModeResult};
use superglue::judge::{JudgeBuilder, JudgeError, JudgeInput, OnError, UnknownPolicy};

fn mode_judge() -> &'static superglue::judge::JudgeConfig {
    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.mode")
            .on_error(OnError::Error)
            .choice(
                "mode",
                "Classify the conversational mode of this user turn.",
            )
            .option("urgent", "Time-sensitive. Needs action now.")
            .option("decision", "The user is choosing between options.")
            .option("execution", "A concrete task to run, fix, or implement.")
            .option("exploration", "Open design, architecture, or speculation.")
            .done()
            .choice_output("mode", "mode")
            .on_unknown(UnknownPolicy::Pass)
            .required()
            .emit_confidence()
            .done()
            .build()
            .expect("mode judge")
    })
}

/// Detect mode with System One.
///
/// Voice is a modality, so it does not call System One.
/// A text turn requires a System One client and a returned choice.
pub async fn detect_mode_with_system_one(
    input: &str,
    modality: &str,
    system_one: Option<&SystemOneClient>,
) -> Result<ModeResult, PorqueError> {
    if modality.eq_ignore_ascii_case("voice") {
        return Ok(ModeResult {
            mode: ConversationMode::Voice,
            confidence: 1.0,
            features: vec!["modality:voice".into()],
        });
    }
    let Some(system_one) = system_one else {
        return Err(PorqueError::Llm(
            "system one client is required".to_string(),
        ));
    };
    classify_mode_system_one(system_one, input).await
}

async fn classify_mode_system_one(
    system_one: &SystemOneClient,
    input: &str,
) -> Result<ModeResult, PorqueError> {
    tracing::info!(model = %system_one.model(), "mode: typesafe started");
    let verdict = match system_one
        .judge(mode_judge(), JudgeInput::text(input))
        .await
    {
        Ok(verdict) => verdict,
        Err(JudgeError::Missing(_)) => {
            return Err(PorqueError::Llm("system one omitted mode".to_string()));
        }
        Err(_) => {
            return Err(PorqueError::Llm("system one mode call failed".to_string()));
        }
    };
    let choice = verdict
        .text("mode")
        .ok_or_else(|| PorqueError::Llm("system one omitted mode".to_string()))?;
    if choice == ConversationMode::Voice.as_str() {
        return Err(PorqueError::Llm(
            "system one returned voice for a text turn".to_string(),
        ));
    }
    let mode = ConversationMode::parse(choice)
        .ok_or_else(|| PorqueError::Llm(format!("system one returned unknown mode: {choice}")))?;
    let confidence = verdict.number("mode_confidence").unwrap_or(0.0);
    tracing::info!(mode = mode.as_str(), confidence, "mode: typesafe finished");
    Ok(ModeResult {
        mode,
        confidence,
        features: vec!["system_one:choice".into()],
    })
}

#[cfg(test)]
mod tests {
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
                "mode": {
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
    async fn system_one_choice_maps_mode() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("urgent", 0.2)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let result = detect_mode_with_system_one("ship it tonight", "text", Some(&system_one))
            .await
            .expect("system one choice");
        assert_eq!(result.mode, ConversationMode::Urgent);
        assert_eq!(result.confidence, 0.2);
        assert_eq!(result.features, vec!["system_one:choice".to_string()]);
    }

    #[tokio::test]
    async fn missing_system_one_client_is_an_error() {
        let err = detect_mode_with_system_one("ship it", "text", None)
            .await
            .expect_err("text mode requires system one");
        assert!(err.to_string().contains("system one client is required"));
    }

    #[tokio::test]
    async fn system_one_timeout_is_an_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(choice_body("urgent", 0.9))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
        let err = detect_mode_with_system_one("ship it", "text", Some(&system_one))
            .await
            .expect_err("timeout");
        assert!(err.to_string().contains("system one mode call failed"));
    }

    #[tokio::test]
    async fn system_one_voice_choice_is_an_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("voice", 0.88)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let err = detect_mode_with_system_one(
            "My name is Nick. I work at a stealth startup.",
            "text",
            Some(&system_one),
        )
        .await
        .expect_err("voice is a modality");
        assert!(err.to_string().contains("voice for a text turn"));
    }

    #[tokio::test]
    async fn voice_modality_never_calls_system_one() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("urgent", 0.9)))
            .expect(0)
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let result = detect_mode_with_system_one("hello", "voice", Some(&system_one))
            .await
            .expect("voice modality");
        assert_eq!(result.mode, ConversationMode::Voice);
    }
}
