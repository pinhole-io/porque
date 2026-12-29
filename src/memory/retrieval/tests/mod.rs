use super::*;
use chrono::Utc;

mod drop_tests;

fn stub_retrieval_query() -> RetrievalQuery {
    RetrievalQuery {
        query_vector: vec![],
        embedding_source_text: String::new(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: None,
        active_projects: vec![],
        active_goal_ids: vec![],
        explicit_instruction: None,
        pattern_conflict_delta_threshold: 0.08,
    }
}

fn stub_memory(id: Uuid, memory_type: MemoryType, state: MemoryState) -> MemoryRecord {
    MemoryRecord {
        id,
        content: "body".into(),
        summary: None,
        memory_type,
        valid_from: Utc::now(),
        valid_until: None,
        confidence: 0.9,
        importance: 0.8,
        applies_when: None,
        projects: vec![],
        domain: None,
        supersedes_id: None,
        source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    }
}

#[cfg(feature = "server")]
mod system_one {
    use super::*;
    use crate::llm::system_one::test_client_for;
    use serde_json::json;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn noul_answers(pairs: &[(&str, f64)]) -> serde_json::Value {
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

    fn choice_answers(pairs: &[(&str, &str, f64)]) -> serde_json::Value {
        let mut answers = serde_json::Map::new();
        for (key, choice, confidence) in pairs {
            answers.insert(
                (*key).to_string(),
                json!({
                    "type": "choice",
                    "choice": choice,
                    "probabilities": {},
                    "confidence": confidence
                }),
            );
        }
        json!({
            "model": "jev-latest",
            "answers": answers,
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })
    }

    #[tokio::test]
    async fn pattern_noul_below_cutoff_drops() {
        let id = Uuid::new_v4();
        let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
        memory.applies_when = Some(crate::memory::ContextCondition {
            modes: vec!["execution".into()],
            ..crate::memory::ContextCondition::default()
        });
        let server = MockServer::start().await;
        let key = format!("pattern:{id}");
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(noul_answers(&[(&key, 0.1)])))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let scores =
            judge_pattern_applies(&system_one, &stub_retrieval_query(), &[memory.clone()]).await;
        assert_eq!(scores.get(&id).copied().unwrap(), 0.1);
        let (out, _) = filter_and_precursor_logs(
            &stub_retrieval_query(),
            &[memory],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &HashSet::new(),
            false,
            &scores,
        )
        .unwrap();
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn pattern_judge_failure_keeps_match_score() {
        let id = Uuid::new_v4();
        let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
        memory.applies_when = Some(crate::memory::ContextCondition {
            modes: vec!["execution".into()],
            topic_keywords: vec!["deploy".into()],
            ..crate::memory::ContextCondition::default()
        });
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": { "message": "upstream exploded" }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let mut query = stub_retrieval_query();
        query.mode = Some("execution".into());
        query.embedding_source_text = "deploy the fix".into();
        let scores = judge_pattern_applies(&system_one, &query, &[memory.clone()]).await;
        assert!(scores.is_empty());
        let (out, _) = filter_and_precursor_logs(
            &query,
            &[memory],
            &HashMap::new(),
            None,
            Uuid::new_v4(),
            None,
            &HashSet::new(),
            false,
            &scores,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
    }

    #[tokio::test]
    async fn contradiction_choice_selects_id() {
        let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm_a = ScoredMemory {
            memory: qa.clone(),
            similarity: 0.5,
            relevance: 0.99,
        };
        let sm_b = ScoredMemory {
            memory: qb.clone(),
            similarity: 0.5,
            relevance: 0.1,
        };
        let c = ContradictionRecord {
            id: Uuid::new_v4(),
            memory_a_id: qa.id,
            memory_b_id: qb.id,
            domain: "test".into(),
            state: "active".into(),
            resolution: None,
            detected_at: Utc::now(),
            resolved_at: None,
        };
        let server = MockServer::start().await;
        let key = format!("contradiction:{}", c.id);
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                &key,
                &qb.id.to_string(),
                0.9,
            )])))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let winners =
            judge_contradiction_winners(&system_one, &stub_retrieval_query(), &[sm_a, sm_b], &[c])
                .await;
        assert_eq!(winners.values().next().copied(), Some(qb.id));
    }

    #[tokio::test]
    async fn contradiction_low_confidence_uses_relevance() {
        let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm_a = ScoredMemory {
            memory: qa.clone(),
            similarity: 0.5,
            relevance: 0.99,
        };
        let sm_b = ScoredMemory {
            memory: qb.clone(),
            similarity: 0.5,
            relevance: 0.1,
        };
        let c = ContradictionRecord {
            id: Uuid::new_v4(),
            memory_a_id: qa.id,
            memory_b_id: qb.id,
            domain: "test".into(),
            state: "active".into(),
            resolution: None,
            detected_at: Utc::now(),
            resolved_at: None,
        };
        let server = MockServer::start().await;
        let key = format!("contradiction:{}", c.id);
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                &key,
                &qb.id.to_string(),
                0.2,
            )])))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let winners = judge_contradiction_winners(
            &system_one,
            &stub_retrieval_query(),
            &[sm_a.clone(), sm_b.clone()],
            std::slice::from_ref(&c),
        )
        .await;
        assert!(winners.is_empty());
        let mut logs = vec![];
        let merged = apply_contradiction_resolution(
            vec![sm_a, sm_b],
            &[c],
            Uuid::new_v4(),
            None,
            &mut logs,
            &winners,
        );
        assert_eq!(merged[0].memory.id, qa.id);
        assert_eq!(logs[0].scores_json["source"], "relevance");
    }

    #[tokio::test]
    async fn contradiction_timeout_uses_relevance() {
        let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm_a = ScoredMemory {
            memory: qa.clone(),
            similarity: 0.5,
            relevance: 0.99,
        };
        let sm_b = ScoredMemory {
            memory: qb.clone(),
            similarity: 0.5,
            relevance: 0.1,
        };
        let c = ContradictionRecord {
            id: Uuid::new_v4(),
            memory_a_id: qa.id,
            memory_b_id: qb.id,
            domain: "test".into(),
            state: "active".into(),
            resolution: None,
            detected_at: Utc::now(),
            resolved_at: None,
        };
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(choice_answers(&[(
                        "contradiction:x",
                        &qb.id.to_string(),
                        0.9,
                    )]))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
        let winners =
            judge_contradiction_winners(&system_one, &stub_retrieval_query(), &[sm_a, sm_b], &[c])
                .await;
        assert!(winners.is_empty());
    }

    #[tokio::test]
    async fn voice_choice_selects_concise() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(choice_answers(&[("voice", "concise", 0.9)])),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let voice = judge_explicit_voice(&system_one, &stub_retrieval_query()).await;
        assert_eq!(voice, Some(ExplicitVoice::Concise));
    }

    #[tokio::test]
    async fn pattern_cluster_choice_picks_second() {
        let first = stub_memory(Uuid::new_v4(), MemoryType::Pattern, MemoryState::Stable);
        let mut second = stub_memory(Uuid::new_v4(), MemoryType::Pattern, MemoryState::Stable);
        second.content = "other pattern".into();
        let sm1 = ScoredMemory {
            memory: first.clone(),
            similarity: 0.9,
            relevance: 0.8,
        };
        let sm2 = ScoredMemory {
            memory: second.clone(),
            similarity: 0.9,
            relevance: 0.8,
        };
        let mut query = stub_retrieval_query();
        query.pattern_conflict_delta_threshold = 0.5;
        let server = MockServer::start().await;
        let key = grouping_key_pattern(&first);
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(choice_answers(&[(
                &format!("cluster:{key}"),
                &second.id.to_string(),
                0.9,
            )])))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let winners = judge_pattern_clusters(
            &system_one,
            &query,
            &[sm1.clone(), sm2.clone()],
            &HashMap::new(),
        )
        .await;
        assert_eq!(winners.get(&key).copied(), Some(second.id));
        let mut logs = vec![];
        let merged = reconcile_pattern_preferences_inner(
            &query,
            None,
            vec![sm1, sm2],
            Uuid::new_v4(),
            None,
            &mut logs,
            &HashMap::new(),
            &winners,
        )
        .unwrap();
        assert_eq!(merged[0].memory.id, second.id);
        assert!(logs
            .iter()
            .any(|l| l.action.starts_with("filtered_pattern_conflict")));
    }

    #[tokio::test]
    async fn rerank_updates_relevance_from_score() {
        let mem = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
        let sm = ScoredMemory {
            memory: mem.clone(),
            similarity: 0.4,
            relevance: 0.2,
        };
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": {
                    format!("mem:{}", mem.id): {
                        "type": "score",
                        "score": 2.0,
                        "legend": {},
                        "probabilities": {},
                        "confidence": 0.8
                    }
                },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        let out = rerank_memories_system_one(&system_one, &stub_retrieval_query(), vec![sm]).await;
        assert!((out[0].relevance - 1.0).abs() < f32::EPSILON);
    }
}
