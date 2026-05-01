//! No-op vector index: always reports `is_real_index = false`; search returns empty.
//! Used for unit tests or when Qdrant is not configured.

use async_trait::async_trait;
use serde_json::Value;
use uuid::Uuid;

use crate::storage::traits::MemoryVectorIndex;
use crate::JarvisMemoryError;

#[derive(Clone, Default)]
pub struct NoopVectorIndex {
    dims: usize,
}

impl NoopVectorIndex {
    pub fn new(dims: usize) -> Self {
        Self { dims }
    }
}

#[async_trait]
impl MemoryVectorIndex for NoopVectorIndex {
    async fn search_similar(
        &self,
        vector: &[f32],
        _limit: usize,
    ) -> Result<Vec<Uuid>, JarvisMemoryError> {
        if vector.len() != self.dims {
            return Err(JarvisMemoryError::InvalidState(format!(
                "query vector dims {} mismatch index dims {}",
                vector.len(),
                self.dims
            )));
        }
        Ok(vec![])
    }

    async fn upsert_memory_vector(
        &self,
        _id: Uuid,
        vector: Vec<f32>,
        _payload: Value,
    ) -> Result<(), JarvisMemoryError> {
        if vector.len() != self.dims {
            return Err(JarvisMemoryError::InvalidState(
                "vector dims mismatch".into(),
            ));
        }
        Ok(())
    }

    async fn delete_memory_vector(&self, _id: Uuid) -> Result<(), JarvisMemoryError> {
        Ok(())
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn is_real_index(&self) -> bool {
        false
    }
}
