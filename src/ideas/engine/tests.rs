use super::*;
use crate::embedder::{LexicalNoopEmbedder, PorqueEmbedder};
use crate::ideas::seams::{
    PriorWorkCandidate, ResearchPassOutput, ScriptedModelClient, ScriptedResearcher, ScriptedTester,
};
use crate::ideas::slices::InMemoryIdeaMemoryReader;
use crate::ideas::store::{IdeaStore, InMemoryIdeaStore};
use crate::PorqueMemoryError;
use async_trait::async_trait;

struct HashEmbedder;

#[async_trait]
impl PorqueEmbedder for HashEmbedder {
    fn vector_dimensions(&self) -> usize {
        4
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>, PorqueMemoryError> {
        let lower = text.to_ascii_lowercase();
        let v0 = if lower.contains("sketch") { 1.0 } else { 0.1 };
        let v1 = if lower.contains("bloom") { 1.0 } else { 0.1 };
        let v2 = if lower.contains("wavelet") { 1.0 } else { 0.1 };
        let v3 = ((text.len() % 13) as f32 + 1.0) / 14.0;
        Ok(vec![v0, v1, v2, v3])
    }
}

fn build_scripted_model(include_prior_exists: bool) -> Arc<ScriptedModelClient> {
    let model = Arc::new(ScriptedModelClient::new());
    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    model.set_fallback(move |sys, user| {
        let _idx = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if sys.contains("Decompose the topic from first principles") {
            return Ok(serde_json::json!({
                "problem": "filter ideas without repeating obvious caches",
                "constraints": ["must stay testable"],
                "assumptions": ["obvious caches are enough"],
                "facets": [
                    {"id": "cache", "question": "how to remember rejected ideas", "why_it_matters": "avoid repeats"},
                    {"id": "recall", "question": "how to keep recall while filtering", "why_it_matters": "quality"}
                ],
                "success_criteria": ["novel mechanism"],
                "out_of_scope": ["ui"]
            })
            .to_string());
        }
        if sys.contains("Extract surprising connections") {
            return Ok(serde_json::json!({ "sparks": [] }).to_string());
        }
        if sys.contains("Keep only sparks that are remotely novel") {
            return Ok(serde_json::json!({ "decisions": [] }).to_string());
        }
        if user.contains("Angle:") {
            // First two angles repeat an obvious Redis idea; the wild angle is unique.
            if user.contains("unconventional cross-disciplinary leap") {
                return Ok(serde_json::json!({ "ideas": [] }).to_string());
            }
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Cache embeddings inside Redis",
                    "mechanism": "Hash query strings with sha256 into Redis cache entries",
                    "falsification_test": "Measure cache hit ratio",
                    "is_wild": false,
                    "is_code": false
                }]
            })
            .to_string());
        }
        if sys.contains("memory slices") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Wavelet sketch prefilter for memory recall",
                    "mechanism": "Project vectors into Haar wavelet buckets before Qdrant search",
                    "falsification_test": "Compare recall@10 and p95 latency on 10k vectors",
                    "is_wild": true,
                    "is_code": false
                }]
            })
            .to_string());
        }
        if user.contains("Research pass: topic") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Bloom-backed negative idea cache",
                    "mechanism": "Encode rejected claim shingles in a counting Bloom filter before model calls",
                    "falsification_test": "Measure model calls saved vs false positive drop rate",
                    "is_wild": false,
                    "is_code": true,
                    "novelty_rationale": "Uses counting Bloom shingles over rejected drafts",
                    "source_urls": ["https://example.org/topic", "https://hallucinated.bad/fake"]
                }]
            })
            .to_string());
        }
        if user.contains("Research pass: analogous_domains") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Thermodynamic annealing over failed claim embeddings",
                    "mechanism": "Repel new drafts from failed embedding centroids with cooling schedule",
                    "falsification_test": "Measure semantic spread across 3 rounds",
                    "is_wild": false,
                    "is_code": false,
                    "novelty_rationale": "Applies simulated annealing repulsion to ideation",
                    "source_urls": ["https://example.org/analogous_domains"]
                }]
            })
            .to_string());
        }
        if user.contains("Research pass: failed_approaches") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Sketch-guided branch pruning for novelty loops",
                    "mechanism": "Maintain a count-min sketch of visited concepts to prune redundant rounds",
                    "falsification_test": "Compare round diversity with and without pruning",
                    "is_wild": false,
                    "is_code": false,
                    "novelty_rationale": "Applies count-min frequency bounds to round pruning",
                    "source_urls": ["https://example.org/failed_approaches"]
                }]
            })
            .to_string());
        }
        if sys.contains("Filter candidate ideas") {
            return Ok(serde_json::json!({ "decisions": [] }).to_string());
        }
        if sys.contains("Compare the candidate idea against the retrieved prior-work") {
            if include_prior_exists && user.contains("Bloom-backed") {
                return Ok(serde_json::json!({
                    "verdict": "exists",
                    "closest_index": 0,
                    "reason": "already published in 2024"
                })
                .to_string());
            }
            return Ok(serde_json::json!({
                "verdict": "similar",
                "closest_index": 0,
                "difference": "Targets negative idea rejection across rounds rather than token caching",
                "novelty_rationale": "Distinct mechanism for round-level idea pruning"
            })
            .to_string());
        }
        if sys.contains("baseline vs idea comparison") {
            return Ok(serde_json::json!({
                "files": [{"path": "bench.py", "content": "print('ok')"}],
                "baseline_command": "python3 bench.py --baseline",
                "idea_command": "python3 bench.py --idea"
            })
            .to_string());
        }
        Ok(serde_json::json!({ "ideas": [] }).to_string())
    });
    model
}

#[tokio::test]
async fn engine_rejects_lexical_zero_vector_embedder() {
    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(LexicalNoopEmbedder::new(4)),
        model: Arc::new(ScriptedModelClient::new()),
        researcher: Arc::new(ScriptedResearcher::new()),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig::default(),
    };
    let err = engine
        .run_ideas(&AgentScope::Owner, "vector search", None)
        .await
        .expect_err("zero-vector embedder must fail cleanly");
    assert!(matches!(err, IdeaError::EmbeddingsRequired(_)));
}

#[tokio::test]
async fn engine_runs_full_loop_filters_obvious_rejects_prior_work_and_tests_code() {
    let store = Arc::new(InMemoryIdeaStore::new());
    let mut reader = InMemoryIdeaMemoryReader::new();
    reader.push_memory(
        &AgentScope::Owner,
        "Haar wavelets compress embeddings quickly",
        Some("search"),
        false,
        false,
    );

    let researcher = Arc::new(
        ScriptedResearcher::new().with_default_prior(PriorWorkCheck {
            queries: vec!["prior check query".into()],
            matches: vec![PriorWorkCandidate {
                title: "Prior Cache Paper".into(),
                url: "https://arxiv.org/abs/2401.00001".into(),
                source: "arxiv".into(),
                year: Some(2024),
                excerpt: Some("Uses standard LRU caching".into()),
                semantic_score: 0.71,
            }],
            sources_ok: vec!["arxiv".into(), "web".into()],
            sources_failed: vec![],
            incomplete: false,
        }),
    );
    let tester = Arc::new(ScriptedTester::new());
    let model = build_scripted_model(false);

    let engine = IdeasEngine {
        store: store.clone(),
        memory_reader: Arc::new(reader),
        embedder: Arc::new(HashEmbedder),
        model: model.clone(),
        researcher: researcher.clone(),
        tester: tester.clone(),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };

    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run succeeds");
    assert_eq!(view.run.stage, IdeaRunStage::Complete);
    assert_eq!(view.run.counts.rounds_completed, 1);
    assert!(view.run.obvious_list.iter().any(|o| o.contains("Redis")));
    assert!(!view.run.search_queries.is_empty());
    assert!(
        (3..=5).contains(&view.ideas.len()),
        "got {} ideas",
        view.ideas.len()
    );
    assert!(
        view.ideas.iter().any(|i| i.is_wild),
        "expected at least one wild idea"
    );

    // Verify hallucinated URL was stripped and only grounded URLs remain.
    for idea in &view.ideas {
        assert!(!idea
            .sources
            .iter()
            .any(|s| s.url.contains("hallucinated.bad")));
    }

    // Verify code idea was tested via IdeaTester and labelled "passed automatic test".
    let code_idea = view.ideas.iter().find(|i| i.is_code).expect("code idea");
    assert_eq!(code_idea.test_status, IdeaTestStatus::PassedAutomaticTest);
    assert!(code_idea.evidence.contains("passed automatic test"));
    assert_eq!(tester.recorded_cases().len(), 1);
}

#[tokio::test]
async fn incomplete_prior_work_marks_idea_not_fully_checked_not_selected() {
    let researcher = Arc::new(
        ScriptedResearcher::new().with_default_prior(PriorWorkCheck {
            queries: vec!["q1".into()],
            matches: vec![],
            sources_ok: vec![],
            sources_failed: vec!["arxiv".into()],
            incomplete: true,
        }),
    );
    let store = Arc::new(InMemoryIdeaStore::new());
    let engine = IdeasEngine {
        store: store.clone(),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(false),
        researcher,
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };

    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert!(view.run.incomplete_prior_work);
    assert!(
        view.ideas.is_empty(),
        "incomplete checks must not yield selected ideas"
    );
    let all = store
        .list_ideas_for_run(&AgentScope::Owner, view.run.id)
        .await
        .unwrap();
    assert!(all.iter().any(|i| i.status == IdeaStatus::NotFullyChecked));
}

#[tokio::test]
async fn prior_work_exists_rejects_idea_and_records_rejection() {
    let researcher = Arc::new(
        ScriptedResearcher::new()
            .with_default_pass(ResearchPassOutput {
                query: "q".into(),
                notes: "notes".into(),
                sources: vec![IdeaSource {
                    title: "Src".into(),
                    url: "https://example.org/topic".into(),
                    source: "web".into(),
                }],
            })
            .with_default_prior(PriorWorkCheck {
                queries: vec!["prior q".into()],
                matches: vec![PriorWorkCandidate {
                    title: "Existing Bloom Filter Idea".into(),
                    url: "https://arxiv.org/abs/2402.00002".into(),
                    source: "arxiv".into(),
                    year: Some(2024),
                    excerpt: None,
                    semantic_score: 0.92,
                }],
                sources_ok: vec!["arxiv".into()],
                sources_failed: vec![],
                incomplete: false,
            }),
    );
    let store = Arc::new(InMemoryIdeaStore::new());
    let engine = IdeasEngine {
        store: store.clone(),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(true),
        researcher,
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };

    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert!(view.run.counts.prior_work_rejected >= 1);
    assert!(!view.ideas.iter().any(|i| i.claim.contains("Bloom-backed")));
}

#[tokio::test]
async fn engine_persists_decomposition_and_researches_facets_in_parallel() {
    let researcher = Arc::new(ScriptedResearcher::new());
    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(false),
        researcher: researcher.clone(),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };

    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert_eq!(view.run.decomposition.facets.len(), 2);
    assert!(view
        .run
        .decomposition
        .facets
        .iter()
        .any(|facet| facet.id == "cache"));

    let recorded = researcher.recorded_passes();
    assert!(recorded
        .iter()
        .any(|call| call.pass == crate::ideas::ResearchPassKind::Topic && call.facet_id.is_none()));
    assert!(recorded
        .iter()
        .any(|call| call.facet_id.as_deref() == Some("cache")));
    assert!(recorded
        .iter()
        .any(|call| call.facet_id.as_deref() == Some("recall")));
    assert!(recorded.len() >= 5);
}

#[tokio::test]
async fn cancelled_run_stops_and_marks_interrupted() {
    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(false),
        researcher: Arc::new(ScriptedResearcher::new()),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let err = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", Some(cancel))
        .await
        .expect_err("cancelled run");
    assert!(matches!(err, crate::ideas::IdeaError::Cancelled));
}

struct InflightResearcher {
    inner: ScriptedResearcher,
    inflight: Arc<std::sync::atomic::AtomicUsize>,
    max_inflight: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait]
impl crate::ideas::IdeaResearcher for InflightResearcher {
    async fn research_pass(
        &self,
        request: &crate::ideas::ResearchPassRequest,
    ) -> Result<ResearchPassOutput, crate::ideas::IdeaError> {
        let now = self
            .inflight
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        self.max_inflight
            .fetch_max(now, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let out = self.inner.research_pass(request).await;
        self.inflight
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        out
    }

    async fn check_prior_work(
        &self,
        claim: &str,
        mechanism: &str,
    ) -> Result<crate::ideas::PriorWorkCheck, crate::ideas::IdeaError> {
        self.inner.check_prior_work(claim, mechanism).await
    }
}

#[tokio::test]
async fn research_pool_respects_max_parallel_research() {
    let inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_inflight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let researcher = Arc::new(InflightResearcher {
        inner: ScriptedResearcher::new(),
        inflight: inflight.clone(),
        max_inflight: max_inflight.clone(),
    });
    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(false),
        researcher,
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            max_parallel_research: 2,
            ..Default::default()
        },
    };
    engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert!(max_inflight.load(std::sync::atomic::Ordering::SeqCst) <= 2);
    assert!(max_inflight.load(std::sync::atomic::Ordering::SeqCst) >= 1);
}

#[tokio::test]
async fn restated_spark_is_dropped_and_not_researched() {
    let researcher = Arc::new(ScriptedResearcher::new());
    let model = Arc::new(ScriptedModelClient::new());
    model.set_fallback(|sys, user| {
        if sys.contains("Decompose the topic from first principles") {
            return Ok(serde_json::json!({
                "problem": "filter ideas",
                "facets": [{"id": "cache", "question": "how to cache", "why_it_matters": "speed"}]
            })
            .to_string());
        }
        if user.contains("Angle:") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Cache embeddings inside Redis",
                    "mechanism": "Hash query strings with sha256 into Redis cache entries",
                    "falsification_test": "Measure cache hit ratio",
                    "is_wild": false,
                    "is_code": false
                }]
            })
            .to_string());
        }
        if sys.contains("Extract surprising connections") {
            return Ok(serde_json::json!({
                "sparks": [{
                    "claim": "Cache embeddings inside Redis",
                    "mechanism": "Hash query strings with sha256 into Redis cache entries",
                    "connection": "repeats the blind Redis cache idea from drafts",
                    "origin_trace": "blind_draft",
                    "falsification_test": "Measure cache hit ratio"
                }]
            })
            .to_string());
        }
        if user.contains("Research pass:") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Bloom-backed negative idea cache",
                    "mechanism": "Encode rejected claim shingles in a counting Bloom filter before model calls",
                    "falsification_test": "Measure model calls saved vs false positive drop rate",
                    "is_wild": false,
                    "is_code": false,
                    "novelty_rationale": "Uses counting Bloom shingles over rejected drafts",
                    "source_urls": ["https://example.org/topic"]
                }]
            })
            .to_string());
        }
        if sys.contains("Filter candidate ideas") || sys.contains("Keep only sparks") {
            return Ok(serde_json::json!({ "decisions": [] }).to_string());
        }
        if sys.contains("Compare the candidate idea against the retrieved prior-work") {
            return Ok(serde_json::json!({
                "verdict": "novel",
                "closest_index": 0,
                "difference": "new mechanism",
                "novelty_rationale": "distinct"
            })
            .to_string());
        }
        Ok(serde_json::json!({ "ideas": [] }).to_string())
    });

    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model,
        researcher: researcher.clone(),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            ..Default::default()
        },
    };
    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert!(view.run.sparks.iter().any(|spark| {
        spark.claim.contains("Redis") && !spark.kept && spark.drop_reason.is_some()
    }));
    assert!(researcher
        .recorded_passes()
        .iter()
        .all(|call| call.spark_query.is_none()));
}

#[tokio::test]
async fn thin_cross_trace_spark_gets_one_followup_research_job() {
    let researcher = Arc::new(ScriptedResearcher::new());
    let model = Arc::new(ScriptedModelClient::new());
    model.set_fallback(|sys, user| {
        if sys.contains("Decompose the topic from first principles") {
            return Ok(serde_json::json!({
                "problem": "filter ideas",
                "facets": [{"id": "cache", "question": "how to cache", "why_it_matters": "speed"}]
            })
            .to_string());
        }
        if user.contains("Angle:") {
            if user.contains("unconventional") {
                return Ok(serde_json::json!({ "ideas": [] }).to_string());
            }
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Cache embeddings inside Redis",
                    "mechanism": "Hash query strings with sha256 into Redis cache entries",
                    "falsification_test": "Measure cache hit ratio",
                    "is_wild": false,
                    "is_code": false
                }]
            })
            .to_string());
        }
        if sys.contains("Extract surprising connections") {
            return Ok(serde_json::json!({
                "sparks": [{
                    "claim": "Wavelet Bloom hybrid prefilter",
                    "mechanism": "Project vectors into Haar buckets before Bloom membership checks",
                    "connection": "joins wavelet memory notes with Bloom research traces",
                    "origin_trace": "memory+research",
                    "falsification_test": ""
                }]
            })
            .to_string());
        }
        if sys.contains("Keep only sparks that are remotely novel") {
            return Ok(serde_json::json!({
                "decisions": [{"index": 0, "keep": true, "reason": "new combination"}]
            })
            .to_string());
        }
        if user.contains("Research pass:") {
            return Ok(serde_json::json!({
                "ideas": [{
                    "claim": "Bloom-backed negative idea cache",
                    "mechanism": "Encode rejected claim shingles in a counting Bloom filter before model calls",
                    "falsification_test": "Measure model calls saved vs false positive drop rate",
                    "is_wild": false,
                    "is_code": false,
                    "novelty_rationale": "Uses counting Bloom shingles over rejected drafts",
                    "source_urls": ["https://example.org/topic"]
                }]
            })
            .to_string());
        }
        if sys.contains("Filter candidate ideas") {
            return Ok(serde_json::json!({ "decisions": [] }).to_string());
        }
        if sys.contains("Compare the candidate idea against the retrieved prior-work") {
            return Ok(serde_json::json!({
                "verdict": "novel",
                "closest_index": 0,
                "difference": "new mechanism",
                "novelty_rationale": "distinct"
            })
            .to_string());
        }
        Ok(serde_json::json!({ "ideas": [] }).to_string())
    });

    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model,
        researcher: researcher.clone(),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            max_spark_followups_per_round: 1,
            max_spark_depth: 1,
            ..Default::default()
        },
    };
    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    assert!(view
        .run
        .sparks
        .iter()
        .any(|spark| spark.kept && spark.investigated));
    let spark_jobs = researcher
        .recorded_passes()
        .iter()
        .filter(|call| call.spark_query.is_some())
        .count();
    assert_eq!(spark_jobs, 1);
}

#[tokio::test]
async fn spark_followups_stop_at_configured_budget() {
    let researcher = Arc::new(ScriptedResearcher::new());
    let model = Arc::new(ScriptedModelClient::new());
    model.set_fallback(|sys, user| {
        if sys.contains("Decompose the topic from first principles") {
            return Ok(serde_json::json!({
                "problem": "filter ideas",
                "facets": [{"id": "cache", "question": "how to cache", "why_it_matters": "speed"}]
            })
            .to_string());
        }
        if user.contains("Angle:") {
            return Ok(serde_json::json!({ "ideas": [] }).to_string());
        }
        if sys.contains("Extract surprising connections") {
            return Ok(serde_json::json!({
                "sparks": [
                    {
                        "claim": "Wavelet Bloom hybrid prefilter",
                        "mechanism": "Project vectors into Haar buckets before Bloom membership checks",
                        "connection": "joins wavelet memory notes with Bloom research traces",
                        "origin_trace": "memory+research",
                        "falsification_test": ""
                    },
                    {
                        "claim": "Annealing repulsion over failed sketches",
                        "mechanism": "Push new drafts away from failed embedding centroids while cooling",
                        "connection": "joins failed-approach traces with sketch memory notes",
                        "origin_trace": "failed+memory",
                        "falsification_test": ""
                    }
                ]
            })
            .to_string());
        }
        if sys.contains("Keep only sparks that are remotely novel") {
            return Ok(serde_json::json!({
                "decisions": [
                    {"index": 0, "keep": true, "reason": "new combination"},
                    {"index": 1, "keep": true, "reason": "new combination"}
                ]
            })
            .to_string());
        }
        if user.contains("Research pass:") {
            return Ok(serde_json::json!({ "ideas": [] }).to_string());
        }
        if sys.contains("Filter candidate ideas") {
            return Ok(serde_json::json!({ "decisions": [] }).to_string());
        }
        Ok(serde_json::json!({ "ideas": [] }).to_string())
    });

    let engine = IdeasEngine {
        store: Arc::new(InMemoryIdeaStore::new()),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model,
        researcher: researcher.clone(),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            max_spark_followups_per_round: 1,
            max_spark_depth: 1,
            ..Default::default()
        },
    };
    let view = engine
        .run_ideas(&AgentScope::Owner, "idea filtering", None)
        .await
        .expect("run");
    let spark_jobs = researcher
        .recorded_passes()
        .iter()
        .filter(|call| call.spark_query.is_some())
        .count();
    assert_eq!(spark_jobs, 1);
    assert!(view.run.sparks.iter().any(|spark| {
        !spark.kept
            && spark
                .drop_reason
                .as_deref()
                .is_some_and(|reason| reason.contains("follow-up budget"))
    }));
}

struct SlowCancelResearcher {
    inner: ScriptedResearcher,
    started: Arc<std::sync::atomic::AtomicBool>,
}

#[async_trait]
impl crate::ideas::IdeaResearcher for SlowCancelResearcher {
    async fn research_pass(
        &self,
        request: &crate::ideas::ResearchPassRequest,
    ) -> Result<ResearchPassOutput, crate::ideas::IdeaError> {
        self.started
            .store(true, std::sync::atomic::Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        self.inner.research_pass(request).await
    }

    async fn check_prior_work(
        &self,
        claim: &str,
        mechanism: &str,
    ) -> Result<crate::ideas::PriorWorkCheck, crate::ideas::IdeaError> {
        self.inner.check_prior_work(claim, mechanism).await
    }
}

#[tokio::test]
async fn cancel_during_research_wave_marks_run_interrupted() {
    let store = Arc::new(InMemoryIdeaStore::new());
    let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let engine = IdeasEngine {
        store: store.clone(),
        memory_reader: Arc::new(InMemoryIdeaMemoryReader::new()),
        embedder: Arc::new(HashEmbedder),
        model: build_scripted_model(false),
        researcher: Arc::new(SlowCancelResearcher {
            inner: ScriptedResearcher::new(),
            started: started.clone(),
        }),
        tester: Arc::new(ScriptedTester::new()),
        config: IdeasEngineConfig {
            max_rounds: 1,
            max_parallel_research: 1,
            ..Default::default()
        },
    };
    let spawned = engine
        .start_background(AgentScope::Owner, "idea filtering")
        .await
        .expect("start");
    for _ in 0..50 {
        if started.load(std::sync::atomic::Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    spawned
        .cancel
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let err = spawned
        .handle
        .await
        .expect("join")
        .expect_err("cancelled run");
    assert!(matches!(err, crate::ideas::IdeaError::Cancelled));
    let run = store
        .get_run(&AgentScope::Owner, spawned.run.id)
        .await
        .expect("get run")
        .expect("run exists");
    assert_eq!(run.stage, IdeaRunStage::Interrupted);
}
