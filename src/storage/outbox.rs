//! Drains pending rows from [`memory_index_outbox`](super::postgres::PostgresMemoryStore::peek_index_outbox).

use tracing::warn;

use super::postgres::PostgresMemoryStore;
use super::traits::{JarvisMemoryStore, MemoryVectorIndex};

pub async fn drain_memory_outbox(
    store: &PostgresMemoryStore,
    index: &dyn MemoryVectorIndex,
    batch: i64,
) -> Result<(), crate::JarvisMemoryError> {
    let pending = store.peek_index_outbox(batch).await?;
    if pending.is_empty() {
        return Ok(());
    }

    let dims = index.dimensions();

    let mut processed: Vec<i64> = Vec::with_capacity(pending.len());

    for r in pending {
        processed.push(r.id);
        let memory_id = r.memory_id;

        match r.op.as_str() {
            "delete" => {
                MemoryVectorIndex::delete_memory_vector(index, memory_id).await?;
            }
            "upsert" => {
                if index.is_real_index() {
                    let Some(embed_val) = r.payload.get("embedding") else {
                        warn!(
                            memory_id = %memory_id,
                            "skipped qdrant upsert: embedding missing",
                        );
                        continue;
                    };
                    match serde_json::from_value::<Vec<f64>>(embed_val.clone()) {
                        Ok(raw) => {
                            let floats: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
                            if floats.len() != dims {
                                warn!(
                                    memory_id = %memory_id,
                                    got = floats.len(),
                                    expected = dims,
                                    "skipped qdrant upsert: embedding dimension mismatch",
                                );
                                continue;
                            }
                            MemoryVectorIndex::upsert_memory_vector(
                                index, memory_id, floats, r.payload,
                            )
                            .await?;
                        }
                        Err(e) => warn!(
                            memory_id = %memory_id,
                            error = %e,
                            "skipped qdrant upsert: malformed embedding JSON",
                        ),
                    }
                }
            }
            other => warn!(memory_id = %memory_id, op = %other, "unknown outbox op"),
        }
    }

    store.mark_outbox_processed_ids(&processed).await?;

    Ok(())
}
