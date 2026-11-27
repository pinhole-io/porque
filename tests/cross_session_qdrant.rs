#![cfg(feature = "qdrant")]

use std::sync::Arc;

use chrono::Utc;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;

use porque::embedder::{build_embedder, PorqueEmbedder};
use porque::memory::{MemoryRetriever, MemoryType, RetrievalQuery, RetrieveOpts};
use porque::storage::{
    drain_memory_outbox_with_embedder, finalize_memory_qdrant_payload, LocalHotCache,
    MemoryVectorIndex, PorqueMemoryStore, QdrantMemoryIndex, UpsertMemory,
};
use porque::{AgentId, AgentScope};

fn required_env(name: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| panic!("{name} must be set for this ignored integration test"))
}

#[tokio::test]
#[ignore = "requires Postgres, Qdrant, and an OpenAI API key"]
async fn retrieves_a_name_fact_from_a_different_session() {
    let database_url = std::env::var("PORQUE_DATABASE_URL")
        .or_else(|_| std::env::var("DATABASE_URL"))
        .unwrap_or_else(|_| {
            panic!("PORQUE_DATABASE_URL or DATABASE_URL must be set for this test")
        });
    let qdrant_url =
        std::env::var("QDRANT_URL").unwrap_or_else(|_| "http://127.0.0.1:6334".to_string());
    let collection =
        std::env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "porque_mem".to_string());
    let dims = std::env::var("QDRANT_DIMS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1536);
    let api_key = required_env("OPENAI_API_KEY");
    let base_url =
        std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com".to_string());
    let model = std::env::var("PORQUE_EMBEDDING_MODEL")
        .unwrap_or_else(|_| "text-embedding-3-small".to_string());

    let pool = PgPoolOptions::new()
        .max_connections(5)
        .connect(&database_url)
        .await
        .expect("connect Postgres");
    porque::run_migrations(&pool).await.expect("run migrations");
    let store = Arc::new(porque::storage::PostgresMemoryStore::new(pool));

    let index = Arc::new(
        QdrantMemoryIndex::connect(&qdrant_url, None, collection, dims)
            .await
            .expect("connect Qdrant"),
    );
    index
        .ensure_collection()
        .await
        .expect("ensure Qdrant collection");
    let embedder: Arc<dyn PorqueEmbedder + Send + Sync> =
        build_embedder("openai", dims, &base_url, Some(&api_key), &model);

    let owner = AgentScope::Owner;
    let other_bot = AgentScope::Bot(AgentId::new("isolated-bot").unwrap());

    let memory_id = Uuid::new_v4();
    let remembered_name = format!("IntegrationName{}", memory_id.simple());
    let memory_type = MemoryType::Fact;
    let payload = finalize_memory_qdrant_payload(
        &owner,
        json!({"embedding": vec![0.0_f32; dims]}),
        memory_id,
        &memory_type,
    )
    .expect("build index payload");
    store
        .upsert_memory(
            &owner,
            UpsertMemory {
                id: Some(memory_id),
                content: format!("The user's name is {remembered_name}."),
                summary: None,
                memory_type,
                valid_from: Some(Utc::now()),
                valid_until: None,
                confidence: 1.0,
                importance: 1.0,
                applies_when: None,
                projects: Vec::new(),
                domain: Some("identity".to_string()),
                supersedes_id: None,
                source_turn_id: None,
                state: "stable".to_string(),
                qdrant_payload: payload,
                enqueue_index: true,
            },
        )
        .await
        .expect("insert name fact");

    drain_memory_outbox_with_embedder(store.as_ref(), index.as_ref(), embedder.as_ref(), 256)
        .await
        .expect("drain memory outbox");

    let query_text = "What is my integration test name?";
    let query_vector = embedder.embed(query_text).await.expect("embed query");
    let retriever = MemoryRetriever::new(
        store.clone(),
        index.clone() as Arc<dyn MemoryVectorIndex + Send + Sync>,
        Arc::new(LocalHotCache::default()),
    );
    let query = RetrievalQuery {
        query_vector,
        embedding_source_text: query_text.to_string(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: Some("identity".to_string()),
        active_projects: Vec::new(),
        active_goal_ids: Vec::new(),
        explicit_instruction: None,
        pattern_conflict_delta_threshold: 0.08,
    };
    let opts = RetrieveOpts {
        include_latest_profile: false,
        max_goal_items: 0,
        ..RetrieveOpts::default()
    };
    let (retrieved, _) = retriever
        .retrieve(
            &owner,
            &query,
            Uuid::new_v4(),
            Some(Uuid::new_v4()),
            opts.clone(),
        )
        .await
        .expect("retrieve from another session");

    assert!(
        retrieved
            .items
            .iter()
            .any(|item| item.memory.id == memory_id),
        "the semantic result did not contain the name fact"
    );

    let (cross_scope, _) = retriever
        .retrieve(
            &other_bot,
            &query,
            Uuid::new_v4(),
            Some(Uuid::new_v4()),
            opts,
        )
        .await
        .expect("retrieve under disjoint bot scope");
    assert!(
        !cross_scope
            .items
            .iter()
            .any(|item| item.memory.id == memory_id),
        "disjoint bot scope must not retrieve owner memory"
    );

    index
        .delete_memory_vector(memory_id)
        .await
        .expect("delete Qdrant point");
    sqlx::query("DELETE FROM memories WHERE id = $1")
        .bind(memory_id)
        .execute(store.pool())
        .await
        .expect("delete test memory");
}
