use async_trait::async_trait;

use crate::scope::AgentId;
use crate::storage::finalize_memory_qdrant_payload;

use super::*;

struct StubEmbedder;

#[async_trait]
impl PorqueEmbedder for StubEmbedder {
    fn vector_dimensions(&self) -> usize {
        3
    }

    async fn embed(&self, _text: &str) -> Result<Vec<f32>, crate::PorqueMemoryError> {
        Ok(vec![0.1, 0.2, 0.3])
    }
}

#[test]
fn formats_budgeted_section() {
    let lessons = vec![("harness lesson:foo".into(), "Do foo".into())];
    let section = format_harness_prompt_section(&lessons, &[], 500);
    assert!(section.contains("Do foo"));
    assert!(section.contains("### Lessons"));
}

#[test]
fn empty_section_when_no_data() {
    assert!(format_harness_prompt_section(&[], &[], 100).is_empty());
}

#[tokio::test]
async fn lesson_payload_disables_index_without_embedder_and_finalizes_with_embedder() {
    let (no_emb_payload, enqueue) =
        build_lesson_index_payload("slug-a", &[], "Prefer cargo test", None).await;
    assert!(!enqueue);
    assert!(no_emb_payload.get("embedding").is_none());

    let (emb_payload, enqueue_with) =
        build_lesson_index_payload("slug-a", &[], "Prefer cargo test", Some(&StubEmbedder)).await;
    assert!(enqueue_with);
    let scope = AgentScope::Bot(AgentId::new("coder").unwrap());
    let finalized =
        finalize_memory_qdrant_payload(&scope, emb_payload, Uuid::new_v4(), &MemoryType::Pattern)
            .expect("finalizes cleanly");
    assert_eq!(finalized["agent_id"], serde_json::json!("bot:coder"));
}
