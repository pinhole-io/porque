use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use super::*;

struct MockStore {
    pending: Vec<IndexOutboxItem>,
    sources: HashMap<Uuid, OutboxMemorySource>,
    marked: Mutex<Vec<i64>>,
}

#[async_trait]
impl ReembeddingOutboxStore for MockStore {
    async fn pending(&self, _batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError> {
        Ok(self.pending.clone())
    }

    async fn memory_sources(
        &self,
        _ids: &[Uuid],
    ) -> Result<HashMap<Uuid, OutboxMemorySource>, PorqueMemoryError> {
        Ok(self.sources.clone())
    }

    async fn mark_processed(&self, row_ids: &[i64]) -> Result<(), PorqueMemoryError> {
        match self.marked.lock() {
            Ok(mut marked) => marked.extend_from_slice(row_ids),
            Err(poisoned) => poisoned.into_inner().extend_from_slice(row_ids),
        }
        Ok(())
    }
}

struct MockIndex {
    dims: usize,
    failures: HashSet<Uuid>,
    upserts: Mutex<Vec<(Uuid, Vec<f32>, Value)>>,
}

#[async_trait]
impl MemoryVectorIndex for MockIndex {
    async fn search_similar(
        &self,
        _scope: &AgentScope,
        _vector: &[f32],
        _limit: usize,
    ) -> Result<Vec<Uuid>, PorqueMemoryError> {
        Ok(Vec::new())
    }

    async fn upsert_memory_vector(
        &self,
        id: Uuid,
        vector: Vec<f32>,
        payload: Value,
    ) -> Result<(), PorqueMemoryError> {
        if self.failures.contains(&id) {
            return Err(PorqueMemoryError::InvalidState(
                "simulated index failure".to_string(),
            ));
        }
        match self.upserts.lock() {
            Ok(mut upserts) => upserts.push((id, vector, payload)),
            Err(poisoned) => poisoned.into_inner().push((id, vector, payload)),
        }
        Ok(())
    }

    async fn delete_memory_vector(&self, _id: Uuid) -> Result<(), PorqueMemoryError> {
        Ok(())
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn is_real_index(&self) -> bool {
        true
    }
}

struct MockEmbedder {
    declared_dims: usize,
    output_dims: usize,
}

#[async_trait]
impl PorqueEmbedder for MockEmbedder {
    fn vector_dimensions(&self) -> usize {
        self.declared_dims
    }

    async fn embed(&self, _source_text_for_model: &str) -> Result<Vec<f32>, PorqueMemoryError> {
        Ok(vec![0.25; self.output_dims])
    }
}

fn upsert_row(id: i64, memory_id: Uuid, agent_id: &str) -> IndexOutboxItem {
    IndexOutboxItem {
        id,
        memory_id,
        op: "upsert".to_string(),
        payload: serde_json::json!({
            "agent_id": agent_id,
            "embedding": [0.0, 0.0, 0.0]
        }),
    }
}

fn source(agent_id: &str, text: &str) -> OutboxMemorySource {
    OutboxMemorySource {
        agent_id: agent_id.to_string(),
        text: text.to_string(),
    }
}

fn marked(store: &MockStore) -> Vec<i64> {
    match store.marked.lock() {
        Ok(marked) => marked.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

fn upserts(index: &MockIndex) -> Vec<(Uuid, Vec<f32>, Value)> {
    match index.upserts.lock() {
        Ok(upserts) => upserts.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

#[tokio::test]
async fn reembeds_injects_agent_id_and_marks_successful_rows() {
    let memory_id = Uuid::new_v4();
    let store = MockStore {
        pending: vec![IndexOutboxItem {
            id: 7,
            memory_id,
            op: "upsert".to_string(),
            payload: serde_json::json!({"embedding": [0.0, 0.0, 0.0]}),
        }],
        sources: HashMap::from([(memory_id, source("bot:alpha", "remembered fact"))]),
        marked: Mutex::new(Vec::new()),
    };
    let index = MockIndex {
        dims: 3,
        failures: HashSet::new(),
        upserts: Mutex::new(Vec::new()),
    };
    let embedder = MockEmbedder {
        declared_dims: 3,
        output_dims: 3,
    };

    let processed = drain_reembedded(&store, &index, &embedder, 64)
        .await
        .expect("drain succeeded");
    assert_eq!(processed, 1);
    assert_eq!(marked(&store), [7]);
    let items = upserts(&index);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].0, memory_id);
    assert_eq!(items[0].1, vec![0.25, 0.25, 0.25]);
    assert_eq!(items[0].2["agent_id"], serde_json::json!("bot:alpha"));
}

#[tokio::test]
async fn rejects_payload_agent_id_mismatch() {
    let memory_id = Uuid::new_v4();
    let store = MockStore {
        pending: vec![upsert_row(1, memory_id, "owner")],
        sources: HashMap::from([(memory_id, source("bot:alpha", "fact"))]),
        marked: Mutex::new(Vec::new()),
    };
    let index = MockIndex {
        dims: 3,
        failures: HashSet::new(),
        upserts: Mutex::new(Vec::new()),
    };
    let embedder = MockEmbedder {
        declared_dims: 3,
        output_dims: 3,
    };

    assert!(drain_reembedded(&store, &index, &embedder, 64)
        .await
        .is_err());
    assert!(marked(&store).is_empty());
    assert!(upserts(&index).is_empty());
}

#[tokio::test]
async fn upsert_payload_vector_requires_valid_agent_id() {
    let index = MockIndex {
        dims: 3,
        failures: HashSet::new(),
        upserts: Mutex::new(Vec::new()),
    };
    let memory_id = Uuid::new_v4();
    let missing = upsert_payload_vector(
        &index,
        memory_id,
        serde_json::json!({"embedding": [0.1, 0.2, 0.3]}),
        3,
    )
    .await;
    assert!(missing.is_err());

    let reserved = upsert_payload_vector(
        &index,
        memory_id,
        serde_json::json!({"agent_id": "bot:owner", "embedding": [0.1, 0.2, 0.3]}),
        3,
    )
    .await;
    assert!(reserved.is_err());
}

#[tokio::test]
async fn failed_rows_stay_pending_while_successes_are_marked() {
    let successful_id = Uuid::new_v4();
    let failed_id = Uuid::new_v4();
    let store = MockStore {
        pending: vec![
            upsert_row(1, successful_id, "owner"),
            upsert_row(2, failed_id, "owner"),
        ],
        sources: HashMap::from([
            (successful_id, source("owner", "first")),
            (failed_id, source("owner", "second")),
        ]),
        marked: Mutex::new(Vec::new()),
    };
    let index = MockIndex {
        dims: 3,
        failures: HashSet::from([failed_id]),
        upserts: Mutex::new(Vec::new()),
    };
    let embedder = MockEmbedder {
        declared_dims: 3,
        output_dims: 3,
    };

    assert!(drain_reembedded(&store, &index, &embedder, 64)
        .await
        .is_err());
    assert_eq!(marked(&store), [1]);
    let items = upserts(&index);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].0, successful_id);
    assert_eq!(items[0].1, vec![0.25, 0.25, 0.25]);
}

#[tokio::test]
async fn dimension_mismatch_keeps_all_rows_pending() {
    let memory_id = Uuid::new_v4();
    let store = MockStore {
        pending: vec![upsert_row(1, memory_id, "owner")],
        sources: HashMap::from([(memory_id, source("owner", "fact"))]),
        marked: Mutex::new(Vec::new()),
    };
    let index = MockIndex {
        dims: 3,
        failures: HashSet::new(),
        upserts: Mutex::new(Vec::new()),
    };
    let embedder = MockEmbedder {
        declared_dims: 3,
        output_dims: 2,
    };

    assert!(drain_reembedded(&store, &index, &embedder, 64)
        .await
        .is_err());
    assert!(marked(&store).is_empty());
    assert!(upserts(&index).is_empty());
}
