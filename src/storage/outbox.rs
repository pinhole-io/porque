//! Drains pending rows from [`memory_index_outbox`](super::postgres::PostgresMemoryStore::peek_index_outbox).

use std::collections::HashMap;

use async_trait::async_trait;
use serde_json::Value;
use tracing::warn;
use uuid::Uuid;

use crate::embedder::PorqueEmbedder;
use crate::PorqueMemoryError;

use super::postgres::PostgresMemoryStore;
use super::traits::{IndexOutboxItem, MemoryVectorIndex, PorqueMemoryStore};

pub async fn drain_memory_outbox(
    store: &PostgresMemoryStore,
    index: &dyn MemoryVectorIndex,
    batch: i64,
) -> Result<(), crate::PorqueMemoryError> {
    if !index.is_real_index() {
        return Ok(());
    }
    let pending = store.peek_index_outbox(batch).await?;
    if pending.is_empty() {
        return Ok(());
    }

    let dims = index.dimensions();
    let mut processed: Vec<i64> = Vec::with_capacity(pending.len());
    let mut failed = false;

    for r in pending {
        let memory_id = r.memory_id;
        let result = match r.op.as_str() {
            "delete" => MemoryVectorIndex::delete_memory_vector(index, memory_id).await,
            "upsert" => upsert_payload_vector(index, memory_id, r.payload, dims).await,
            _ => {
                warn!(memory_id = %memory_id, "unknown memory index operation");
                failed = true;
                continue;
            }
        };
        match result {
            Ok(()) => processed.push(r.id),
            Err(_) => {
                warn!(memory_id = %memory_id, "memory index operation will retry");
                failed = true;
            }
        }
    }

    if !processed.is_empty() {
        store.mark_outbox_processed_ids(&processed).await?;
    }
    if failed {
        return Err(PorqueMemoryError::InvalidState(
            "memory index drain incomplete".to_string(),
        ));
    }
    Ok(())
}

async fn upsert_payload_vector(
    index: &dyn MemoryVectorIndex,
    memory_id: Uuid,
    payload: Value,
    dims: usize,
) -> Result<(), PorqueMemoryError> {
    let embed_val = payload.get("embedding").ok_or_else(|| {
        PorqueMemoryError::InvalidState("memory index embedding is missing".to_string())
    })?;
    let raw = serde_json::from_value::<Vec<f64>>(embed_val.clone()).map_err(|_| {
        PorqueMemoryError::InvalidState("memory index embedding is malformed".to_string())
    })?;
    let vector: Vec<f32> = raw.into_iter().map(|value| value as f32).collect();
    if vector.len() != dims {
        return Err(PorqueMemoryError::InvalidState(
            "memory index embedding dimensions differ from index".to_string(),
        ));
    }
    index.upsert_memory_vector(memory_id, vector, payload).await
}

#[async_trait]
trait ReembeddingOutboxStore: Send + Sync {
    async fn pending(&self, batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError>;

    async fn memory_texts(&self, ids: &[Uuid]) -> Result<HashMap<Uuid, String>, PorqueMemoryError>;

    async fn mark_processed(&self, row_ids: &[i64]) -> Result<(), PorqueMemoryError>;
}

#[async_trait]
impl ReembeddingOutboxStore for PostgresMemoryStore {
    async fn pending(&self, batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError> {
        self.peek_index_outbox(batch).await
    }

    async fn memory_texts(&self, ids: &[Uuid]) -> Result<HashMap<Uuid, String>, PorqueMemoryError> {
        let memories = self.fetch_memories(ids).await?;
        Ok(memories
            .into_iter()
            .map(|memory| {
                let text = match memory.summary {
                    Some(summary) if !summary.trim().is_empty() => {
                        format!("{summary}\n{}", memory.content)
                    }
                    _ => memory.content,
                };
                (memory.id, text)
            })
            .collect())
    }

    async fn mark_processed(&self, row_ids: &[i64]) -> Result<(), PorqueMemoryError> {
        self.mark_outbox_processed_ids(row_ids).await
    }
}

/// Re-embed and drain pending memory rows into a real vector index.
///
/// Successful rows are marked processed. Failed rows remain pending for a later retry.
pub async fn drain_memory_outbox_with_embedder(
    store: &PostgresMemoryStore,
    index: &dyn MemoryVectorIndex,
    embedder: &dyn PorqueEmbedder,
    batch: i64,
) -> Result<usize, PorqueMemoryError> {
    drain_reembedded(store, index, embedder, batch).await
}

async fn drain_reembedded(
    store: &dyn ReembeddingOutboxStore,
    index: &dyn MemoryVectorIndex,
    embedder: &dyn PorqueEmbedder,
    batch: i64,
) -> Result<usize, PorqueMemoryError> {
    if !index.is_real_index() {
        return Ok(0);
    }
    if embedder.vector_dimensions() != index.dimensions() {
        return Err(PorqueMemoryError::InvalidState(
            "embedder and vector index dimensions differ".to_string(),
        ));
    }

    let pending = store.pending(batch.max(1)).await?;
    if pending.is_empty() {
        return Ok(0);
    }

    let memory_ids: Vec<Uuid> = pending
        .iter()
        .filter(|row| row.op == "upsert")
        .map(|row| row.memory_id)
        .collect();
    let memory_texts = store.memory_texts(&memory_ids).await?;
    let mut processed = Vec::with_capacity(pending.len());
    let mut failed = false;

    for row in pending {
        let result = match row.op.as_str() {
            "delete" => index.delete_memory_vector(row.memory_id).await,
            "upsert" => reembed_and_upsert(index, embedder, &memory_texts, &row).await,
            _ => {
                warn!(memory_id = %row.memory_id, "unknown memory index operation");
                failed = true;
                continue;
            }
        };
        match result {
            Ok(()) => processed.push(row.id),
            Err(_) => {
                warn!(memory_id = %row.memory_id, "memory index operation will retry");
                failed = true;
            }
        }
    }

    if !processed.is_empty() {
        store.mark_processed(&processed).await?;
    }
    if failed {
        return Err(PorqueMemoryError::InvalidState(
            "memory index drain incomplete".to_string(),
        ));
    }
    Ok(processed.len())
}

async fn reembed_and_upsert(
    index: &dyn MemoryVectorIndex,
    embedder: &dyn PorqueEmbedder,
    memory_texts: &HashMap<Uuid, String>,
    row: &IndexOutboxItem,
) -> Result<(), PorqueMemoryError> {
    let text = memory_texts.get(&row.memory_id).ok_or_else(|| {
        PorqueMemoryError::InvalidState("memory index source is missing".to_string())
    })?;
    let vector = embedder.embed(text).await?;
    if vector.len() != index.dimensions() {
        return Err(PorqueMemoryError::InvalidState(
            "embedded vector dimensions differ from index".to_string(),
        ));
    }
    let mut payload = row.payload.clone();
    let object = payload.as_object_mut().ok_or_else(|| {
        PorqueMemoryError::InvalidState("memory index payload must be an object".to_string())
    })?;
    object.insert("embedding".to_string(), serde_json::json!(vector));
    index
        .upsert_memory_vector(row.memory_id, vector, Value::Object(object.clone()))
        .await
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;

    use super::*;

    struct MockStore {
        pending: Vec<IndexOutboxItem>,
        texts: HashMap<Uuid, String>,
        marked: Mutex<Vec<i64>>,
    }

    #[async_trait]
    impl ReembeddingOutboxStore for MockStore {
        async fn pending(&self, _batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError> {
            Ok(self.pending.clone())
        }

        async fn memory_texts(
            &self,
            _ids: &[Uuid],
        ) -> Result<HashMap<Uuid, String>, PorqueMemoryError> {
            Ok(self.texts.clone())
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
        upserts: Mutex<Vec<(Uuid, Vec<f32>)>>,
    }

    #[async_trait]
    impl MemoryVectorIndex for MockIndex {
        async fn search_similar(
            &self,
            _vector: &[f32],
            _limit: usize,
        ) -> Result<Vec<Uuid>, PorqueMemoryError> {
            Ok(Vec::new())
        }

        async fn upsert_memory_vector(
            &self,
            id: Uuid,
            vector: Vec<f32>,
            _payload: Value,
        ) -> Result<(), PorqueMemoryError> {
            if self.failures.contains(&id) {
                return Err(PorqueMemoryError::InvalidState(
                    "simulated index failure".to_string(),
                ));
            }
            match self.upserts.lock() {
                Ok(mut upserts) => upserts.push((id, vector)),
                Err(poisoned) => poisoned.into_inner().push((id, vector)),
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

    fn upsert_row(id: i64, memory_id: Uuid) -> IndexOutboxItem {
        IndexOutboxItem {
            id,
            memory_id,
            op: "upsert".to_string(),
            payload: serde_json::json!({"embedding": [0.0, 0.0, 0.0]}),
        }
    }

    fn marked(store: &MockStore) -> Vec<i64> {
        match store.marked.lock() {
            Ok(marked) => marked.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn upserts(index: &MockIndex) -> Vec<(Uuid, Vec<f32>)> {
        match index.upserts.lock() {
            Ok(upserts) => upserts.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    #[tokio::test]
    async fn reembeds_and_marks_successful_rows() {
        let memory_id = Uuid::new_v4();
        let store = MockStore {
            pending: vec![upsert_row(7, memory_id)],
            texts: HashMap::from([(memory_id, "remembered fact".to_string())]),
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

        let result = drain_reembedded(&store, &index, &embedder, 64).await;

        match result {
            Ok(processed) => assert_eq!(processed, 1),
            Err(error) => panic!("drain failed: {error}"),
        }
        assert_eq!(marked(&store), [7]);
        assert_eq!(upserts(&index), [(memory_id, vec![0.25, 0.25, 0.25])]);
    }

    #[tokio::test]
    async fn failed_rows_stay_pending_while_successes_are_marked() {
        let successful_id = Uuid::new_v4();
        let failed_id = Uuid::new_v4();
        let store = MockStore {
            pending: vec![upsert_row(1, successful_id), upsert_row(2, failed_id)],
            texts: HashMap::from([
                (successful_id, "first".to_string()),
                (failed_id, "second".to_string()),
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
        assert_eq!(upserts(&index), [(successful_id, vec![0.25, 0.25, 0.25])]);
    }

    #[tokio::test]
    async fn dimension_mismatch_keeps_all_rows_pending() {
        let memory_id = Uuid::new_v4();
        let store = MockStore {
            pending: vec![upsert_row(1, memory_id)],
            texts: HashMap::from([(memory_id, "fact".to_string())]),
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
}
