//! Rule-based mode detection with logged features.

use crate::llm::{SystemOneClient, CHOICE_MIN_CONFIDENCE};
use crate::turn::types::{ConversationMode, ModeResult};
use superglue::systemone::{choice_if_confident, Choice, Questions, SystemOneRequest};

/// Detect conversational mode from user input before retrieval.
#[must_use]
pub fn detect_mode(input: &str, modality: &str) -> ModeResult {
    let text = input.trim();
    let lower = text.to_ascii_lowercase();
    let mut features = Vec::new();
    let word_count = text.split_whitespace().count();

    if modality.eq_ignore_ascii_case("voice") {
        features.push("modality:voice".into());
        return ModeResult {
            mode: ConversationMode::Voice,
            confidence: 0.95,
            features,
        };
    }

    let urgent_markers = ["asap", "urgent", "now", "immediately", "hurry"];
    if word_count <= 8 && urgent_markers.iter().any(|m| lower.contains(m)) {
        features.push("short_imperative".into());
        features.push("urgency_marker".into());
        return ModeResult {
            mode: ConversationMode::Urgent,
            confidence: 0.85,
            features,
        };
    }

    let decision_markers = [
        "should i",
        "which one",
        "compare",
        "versus",
        " vs ",
        "tradeoff",
        "choose between",
        "recommend",
    ];
    if decision_markers.iter().any(|m| lower.contains(m)) {
        features.push("decision_language".into());
        return ModeResult {
            mode: ConversationMode::Decision,
            confidence: 0.82,
            features,
        };
    }

    let execution_markers = [
        "run ",
        "execute",
        "deploy",
        "fix ",
        "implement",
        "write a script",
        "create a",
        "add ",
        "delete ",
        "update ",
    ];
    if word_count <= 40 && execution_markers.iter().any(|m| lower.contains(m)) {
        features.push("direct_task".into());
        return ModeResult {
            mode: ConversationMode::Execution,
            confidence: 0.78,
            features,
        };
    }

    let exploration_markers = [
        "why ",
        "how would",
        "what if",
        "architecture",
        "design",
        "explore",
        "think about",
        "brainstorm",
    ];
    if word_count > 40 || exploration_markers.iter().any(|m| lower.contains(m)) {
        features.push("speculative_or_long".into());
        return ModeResult {
            mode: ConversationMode::Exploration,
            confidence: 0.75,
            features,
        };
    }

    if word_count <= 15 {
        features.push("default_execution_short".into());
        ModeResult {
            mode: ConversationMode::Execution,
            confidence: 0.55,
            features,
        }
    } else {
        features.push("default_exploration".into());
        ModeResult {
            mode: ConversationMode::Exploration,
            confidence: 0.55,
            features,
        }
    }
}

/// Detect mode with System One. Voice modality never calls System One.
pub async fn detect_mode_with_system_one(
    input: &str,
    modality: &str,
    system_one: Option<&SystemOneClient>,
) -> ModeResult {
    if modality.eq_ignore_ascii_case("voice") {
        return detect_mode(input, modality);
    }
    let Some(system_one) = system_one else {
        return detect_mode(input, modality);
    };
    match classify_mode_system_one(system_one, input).await {
        Some(result) => result,
        None => detect_mode(input, modality),
    }
}

async fn classify_mode_system_one(system_one: &SystemOneClient, input: &str) -> Option<ModeResult> {
    let mut questions = Questions::new();
    questions.insert(
        "mode",
        Choice::new("Classify the conversational mode of this user turn.")
            .option("urgent", "Time-sensitive. Needs action now.")
            .option("decision", "The user is choosing between options.")
            .option("execution", "A concrete task to run, fix, or implement.")
            .option("exploration", "Open design, architecture, or speculation."),
    );
    tracing::info!(model = %system_one.model(), "mode: typesafe started");
    let request = SystemOneRequest::new(input.to_string(), questions).with_model(system_one.model());
    let response = system_one.evaluate(request).await?;
    let answer = response.answer("mode")?;
    let choice = choice_if_confident(answer, CHOICE_MIN_CONFIDENCE)?;
    // Voice is modality, not a text-turn class. An off-menu answer has no dispatch.
    if choice == ConversationMode::Voice.as_str() {
        return None;
    }
    let mode = ConversationMode::parse(choice)?;
    let confidence = answer.confidence().unwrap_or(0.0);
    tracing::info!(mode = mode.as_str(), confidence, "mode: typesafe finished");
    Some(ModeResult {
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

    #[test]
    fn detects_decision_mode() {
        let r = detect_mode("Should I use Postgres or SQLite?", "text");
        assert_eq!(r.mode, ConversationMode::Decision);
    }

    #[test]
    fn detects_voice_modality() {
        let r = detect_mode("hello", "voice");
        assert_eq!(r.mode, ConversationMode::Voice);
    }

    #[test]
    fn detects_urgent_mode() {
        let r = detect_mode("Fix this ASAP", "text");
        assert_eq!(r.mode, ConversationMode::Urgent);
    }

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
    async fn system_one_confident_choice_maps_mode() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("urgent", 0.9)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let result = detect_mode_with_system_one("ship it tonight", "text", Some(&system_one)).await;
        assert_eq!(result.mode, ConversationMode::Urgent);
        assert_eq!(result.features, vec!["system_one:choice".to_string()]);
    }

    #[tokio::test]
    async fn system_one_low_confidence_uses_keyword_path() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("urgent", 0.2)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let result =
            detect_mode_with_system_one("Should I use Postgres or SQLite?", "text", Some(&system_one)).await;
        assert_eq!(result.mode, ConversationMode::Decision);
        assert!(result.features.contains(&"decision_language".to_string()));
    }

    #[tokio::test]
    async fn system_one_timeout_uses_keyword_path() {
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
        let result =
            detect_mode_with_system_one("Should I use Postgres or SQLite?", "text", Some(&system_one)).await;
        assert_eq!(result.mode, ConversationMode::Decision);
    }

    #[tokio::test]
    async fn system_one_voice_choice_falls_back_to_keyword_path() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_body("voice", 0.88)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let result = detect_mode_with_system_one(
            "My name is Nick. I work at a stealth startup.",
            "text",
            Some(&system_one),
        )
        .await;
        assert_ne!(result.mode, ConversationMode::Voice);
        assert!(result.features.iter().any(|f| f != "system_one:choice"));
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
        let result = detect_mode_with_system_one("hello", "voice", Some(&system_one)).await;
        assert_eq!(result.mode, ConversationMode::Voice);
    }
}
