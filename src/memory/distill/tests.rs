use super::*;

#[test]
fn parse_valid_distillation_json() {
    let raw = r#"{
          "summary": "The user asked about memory distillation and received an architecture review.",
          "importance": 1.2,
          "confidence": -0.1,
          "domain": "memory",
          "facts": [{"content": "The user prefers distilled summaries over raw transcripts.", "summary": "summary preference", "domain": "memory", "confidence": 0.9, "importance": 0.8}],
          "patterns": []
        }"#;
    let parsed = parse_turn_distillation_json(raw).unwrap();
    assert_eq!(parsed.importance, 1.0);
    assert_eq!(parsed.confidence, 0.0);
    assert_eq!(parsed.facts.len(), 1);
    assert!(!is_transcript_like(&parsed.summary));
}

#[test]
fn rejects_transcript_like_facts() {
    let raw = r#"{
          "summary": "Discussed authentication.",
          "importance": 0.5,
          "confidence": 0.5,
          "facts": [{"content": "User: fix auth\nAssistant: done", "confidence": 0.8, "importance": 0.8}]
        }"#;
    let parsed = parse_turn_distillation_json(raw).unwrap();
    assert!(parsed.facts.is_empty());
}

#[test]
fn heuristic_never_uses_transcript_format() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let distiller = HeuristicDistiller;
    let out = rt.block_on(async {
        distiller
            .distill("How does memory work?", "It stores summaries.")
            .await
    });
    assert!(!is_transcript_like(&out.summary));
    assert!(out.importance > 0.0);
    assert!(out.confidence > 0.0);
}

#[test]
fn parses_window_patterns_json() {
    let raw = r#"{"patterns":[{"content":"Prefers detailed architecture discussion.","summary":"architecture depth","confidence":0.7,"importance":0.6,"applies_when":{"modes":["exploration"],"topic_keywords":["architecture"]}}]}"#;
    let patterns = super::parse_window_patterns_json(raw).unwrap();
    assert_eq!(patterns.len(), 1);
    assert_eq!(patterns[0].applies_when.modes, vec!["exploration"]);
}

#[cfg(feature = "server")]
mod system_one {
    use super::*;
    use crate::llm::system_one::test_client_for;
    use serde_json::json;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn noul_body(noul: f64) -> serde_json::Value {
        json!({
            "model": "jev-latest",
            "answers": { "worth_storing": { "type": "noul", "noul": noul } },
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })
    }

    #[tokio::test]
    async fn confident_no_skips_persist() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(noul_body(0.1)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        assert!(!distill_should_persist(Some(&system_one), "hi", "hello").await);
    }

    #[tokio::test]
    async fn failure_still_persists() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": { "message": "upstream exploded" }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        assert!(distill_should_persist(Some(&system_one), "remember this", "ok").await);
    }

    #[tokio::test]
    async fn timeout_still_persists() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(noul_body(0.1))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
        assert!(distill_should_persist(Some(&system_one), "remember this", "ok").await);
    }

    fn fact(content: &str) -> DistilledFact {
        DistilledFact {
            content: content.into(),
            summary: None,
            domain: Some("general".into()),
            confidence: 0.8,
            importance: 0.7,
        }
    }

    fn fact_noul_body(pairs: &[(&str, f64)]) -> serde_json::Value {
        let mut answers = serde_json::Map::new();
        for (key, noul) in pairs {
            answers.insert((*key).to_string(), json!({ "type": "noul", "noul": noul }));
        }
        json!({
            "model": "jev-latest",
            "answers": answers,
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })
    }

    #[tokio::test]
    async fn fact_noul_skips_noise() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(fact_noul_body(&[("fact:0", 0.1), ("fact:1", 0.9)])),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let keep = facts_should_persist(Some(&system_one), &[fact("hi"), fact("uses rust")]).await;
        assert_eq!(keep, Some(vec![false, true]));
    }

    #[tokio::test]
    async fn fact_noul_failure_keeps_all() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": { "message": "upstream exploded" }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let keep = facts_should_persist(Some(&system_one), &[fact("uses rust")]).await;
        assert!(keep.is_none());
    }

    #[tokio::test]
    async fn near_duplicate_confident_yes_skips() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": { "same": { "type": "noul", "noul": 0.9 } },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        assert!(
            fact_is_near_duplicate(Some(&system_one), &fact("prefers rust"), "likes rust").await
        );
    }

    #[tokio::test]
    async fn near_duplicate_failure_inserts() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": { "message": "upstream exploded" }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        assert!(
            !fact_is_near_duplicate(Some(&system_one), &fact("prefers rust"), "likes rust").await
        );
    }
}
