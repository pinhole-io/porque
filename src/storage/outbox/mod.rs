//! Drains pending rows from [`memory_index_outbox`](super::postgres::PostgresMemoryStore::peek_index_outbox).

use std::collections::HashMap;

use async_trait::async_trait;
use serde_json::Value;
use tracing::warn;
use uuid::Uuid;

use crate::embedder::PorqueEmbedder;
use crate::scope::AgentScope;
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
    let agent_id = payload
        .get("agent_id")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            PorqueMemoryError::InvalidState("memory index agent_id is missing".to_string())
        })?;
    AgentScope::from_db_key(agent_id)?;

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

#[derive(Clone, Debug)]
struct OutboxMemorySource {
    agent_id: String,
    text: String,
}

#[async_trait]
trait ReembeddingOutboxStore: Send + Sync {
    async fn pending(&self, batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError>;

    async fn memory_sources(
        &self,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, OutboxMemorySource>, PorqueMemoryError>;

    async fn mark_processed(&self, row_ids: &[i64]) -> Result<(), PorqueMemoryError>;
}

#[async_trait]
impl ReembeddingOutboxStore for PostgresMemoryStore {
    async fn pending(&self, batch: i64) -> Result<Vec<IndexOutboxItem>, PorqueMemoryError> {
        self.peek_index_outbox(batch).await
    }

    async fn memory_sources(
        &self,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, OutboxMemorySource>, PorqueMemoryError> {
        let rows = self.memory_sources_unscoped(ids).await?;
        Ok(rows
            .into_iter()
            .map(|(id, agent_id, summary, content)| {
                let text = match summary {
                    Some(summary) if !summary.trim().is_empty() => {
                        format!("{summary}\n{content}")
                    }
                    _ => content,
                };
                (id, OutboxMemorySource { agent_id, text })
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
    let sources = store.memory_sources(&memory_ids).await?;
    let mut processed = Vec::with_capacity(pending.len());
    let mut failed = false;

    for row in pending {
        let result = match row.op.as_str() {
            "delete" => index.delete_memory_vector(row.memory_id).await,
            "upsert" => reembed_and_upsert(index, embedder, &sources, &row).await,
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
    sources: &HashMap<Uuid, OutboxMemorySource>,
    row: &IndexOutboxItem,
) -> Result<(), PorqueMemoryError> {
    let source = sources.get(&row.memory_id).ok_or_else(|| {
        PorqueMemoryError::InvalidState("memory index source is missing".to_string())
    })?;
    AgentScope::from_db_key(&source.agent_id)?;

    let vector = embedder.embed(&source.text).await?;
    if vector.len() != index.dimensions() {
        return Err(PorqueMemoryError::InvalidState(
            "embedded vector dimensions differ from index".to_string(),
        ));
    }
    let mut payload = row.payload.clone();
    let object = payload.as_object_mut().ok_or_else(|| {
        PorqueMemoryError::InvalidState("memory index payload must be an object".to_string())
    })?;
    if let Some(existing_agent) = object.get("agent_id").and_then(Value::as_str) {
        if existing_agent != source.agent_id {
            return Err(PorqueMemoryError::InvalidState(
                "memory index payload agent_id mismatch".to_string(),
            ));
        }
    }
    object.insert(
        "agent_id".to_string(),
        Value::String(source.agent_id.clone()),
    );
    object.insert("embedding".to_string(), serde_json::json!(vector));
    index
        .upsert_memory_vector(row.memory_id, vector, Value::Object(object.clone()))
        .await
}

#[cfg(test)]
mod tests;
