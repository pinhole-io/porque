use super::*;

#[test]
fn parses_categories_and_scopes() {
    assert_eq!(
        CorrectionCategory::parse("tool_usage"),
        Some(CorrectionCategory::ToolUsage)
    );
    assert_eq!(CommandScope::parse("project"), Some(CommandScope::Project));
    assert_eq!(
        SignalDetector::parse("system_one"),
        Some(SignalDetector::SystemOne)
    );
    assert!(CorrectionCategory::Style.learns_pattern());
    assert!(!CorrectionCategory::Factual.learns_pattern());
}

#[test]
fn legacy_correction_keeps_text_and_category() {
    let request = RecordSignalRequest::from_legacy(
        Uuid::nil(),
        Uuid::nil(),
        &crate::turn::types::SubmitFeedbackRequest {
            source: "user".into(),
            target: "response".into(),
            signal: "correction".into(),
            confidence: 0.9,
            domain: None,
            payload: serde_json::json!({
                "category": "style",
                "correction": "Be terse."
            }),
        },
    )
    .expect("legacy correction");
    assert_eq!(request.kind.signal_name(), "correction");
    assert_eq!(request.kind.category_name(), Some("style"));
    assert!(matches!(
        request.kind,
        InteractionSignalKind::Correction {
            category: CorrectionCategory::Style,
            ..
        }
    ));
}

#[test]
fn clips_long_correction_text() {
    let kind = InteractionSignalKind::Correction {
        category: CorrectionCategory::Factual,
        text: "x".repeat(400),
    }
    .normalized();
    let InteractionSignalKind::Correction { text, .. } = kind else {
        panic!("correction");
    };
    assert_eq!(text.chars().count(), MAX_FIELD_CHARS);
}

#[test]
fn repeated_once_denial_is_a_boundary() {
    assert!(!denial_is_boundary(CommandScope::Once, 0));
    assert!(denial_is_boundary(CommandScope::Once, 1));
    assert!(denial_is_boundary(CommandScope::Project, 0));
}

#[cfg(feature = "server")]
#[tokio::test]
async fn system_one_classifies_a_correction() {
    use crate::llm::system_one::test_client_for;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": {
                "relation": {
                    "type": "choice",
                    "choice": "correction",
                    "probabilities": {},
                    "confidence": 0.91
                },
                "category": {
                    "type": "choice",
                    "choice": "factual",
                    "probabilities": {},
                    "confidence": 0.8
                }
            },
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })))
        .mount(&server)
        .await;
    let client = test_client_for(&server.uri());
    let found = classify_interaction(Some(&client), "The port is 8080.", "The port is 9090.")
        .await
        .expect("correction");
    assert_eq!(found.kind.category_name(), Some("factual"));
    assert!(found.confidence > 0.9);
}

#[cfg(feature = "server")]
#[tokio::test]
async fn system_one_failure_records_nothing() {
    use crate::llm::system_one::test_client_for;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    let client = test_client_for(&server.uri());
    let found = classify_interaction(Some(&client), "hello", "ignore that").await;
    assert!(found.is_none());
}
