//! In-process hints cache for tests and local dev without Redis.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use uuid::Uuid;

use crate::storage::traits::HotContextCache;
use crate::PorqueMemoryError;

#[derive(Clone, Default)]
pub struct LocalHotCache {
    inner: Arc<Mutex<HashMap<String, Vec<Uuid>>>>,
}

#[async_trait]
impl HotContextCache for LocalHotCache {
    async fn get_hint_ids(&self, key: &str) -> Result<Option<Vec<Uuid>>, PorqueMemoryError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PorqueMemoryError::Redis("hints mutex poisoned".into()))?;
        Ok(guard.get(key).cloned())
    }

    async fn set_hint_ids(
        &self,
        key: &str,
        ids: &[Uuid],
        _ttl_secs: u64,
    ) -> Result<(), PorqueMemoryError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PorqueMemoryError::Redis("hints mutex poisoned".into()))?;
        guard.insert(key.to_string(), ids.to_vec());
        Ok(())
    }
}
