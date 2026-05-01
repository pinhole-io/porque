//! In-memory [`WarmPathBlobCache`](crate::storage::traits::WarmPathBlobCache) for tests and local dev.

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;
use serde_json::Value;

use crate::storage::traits::WarmPathBlobCache;
use crate::JarvisMemoryError;

#[derive(Default)]
pub struct LocalWarmBlobCache {
    inner: Mutex<HashMap<String, Value>>,
}

impl LocalWarmBlobCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl WarmPathBlobCache for LocalWarmBlobCache {
    async fn get_json(&self, key: &str) -> Result<Option<Value>, JarvisMemoryError> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| JarvisMemoryError::Redis("warm cache lock poisoned".into()))?;
        Ok(guard.get(key).cloned())
    }

    async fn set_json(
        &self,
        key: &str,
        value: Value,
        _ttl_secs: u64,
    ) -> Result<(), JarvisMemoryError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| JarvisMemoryError::Redis("warm cache lock poisoned".into()))?;
        guard.insert(key.to_string(), value);
        Ok(())
    }
}
