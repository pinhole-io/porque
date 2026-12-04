//! Redis-backed hot-context hint cache storing `Vec<Uuid>` as JSON.

use async_trait::async_trait;
use serde_json::{from_str, to_string, Value};
use uuid::Uuid;

use crate::storage::traits::{HotContextCache, WarmPathBlobCache};
use crate::PorqueMemoryError;

#[derive(Clone)]
pub struct RedisHotCache {
    mgr: redis::aio::ConnectionManager,
}

impl RedisHotCache {
    pub async fn connect(url: &str) -> Result<Self, PorqueMemoryError> {
        let client =
            redis::Client::open(url).map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        let mgr = redis::aio::ConnectionManager::new(client)
            .await
            .map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        Ok(Self { mgr })
    }

    #[cfg(test)]
    pub fn unreachable_test_stub() -> Self {
        unreachable!("test stub constructed without connect")
    }
}

#[async_trait]
impl HotContextCache for RedisHotCache {
    async fn get_hint_ids(&self, key: &str) -> Result<Option<Vec<Uuid>>, PorqueMemoryError> {
        let mut conn = self.mgr.clone();
        let k = format!("porque:hint:{key}");
        let v: redis::RedisResult<Option<String>> =
            redis::cmd("GET").arg(&k).query_async(&mut conn).await;

        match v.map_err(|e| PorqueMemoryError::Redis(e.to_string()))? {
            Some(s) => Ok(Some(from_str(&s)?)),
            None => Ok(None),
        }
    }

    async fn set_hint_ids(
        &self,
        key: &str,
        ids: &[Uuid],
        ttl_secs: u64,
    ) -> Result<(), PorqueMemoryError> {
        let mut conn = self.mgr.clone();
        let k = format!("porque:hint:{key}");
        let serialized = to_string(ids)?;
        redis::pipe()
            .set(&k, serialized)
            .ignore()
            .expire(&k, ttl_secs as i64)
            .exec_async(&mut conn)
            .await
            .map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        Ok(())
    }
}

/// JSON blob cache (`porque:warm:{key}`) for profile snapshots, serialized goals, session working-memory DTOs.
#[derive(Clone)]
pub struct RedisWarmBlobCache {
    mgr: redis::aio::ConnectionManager,
}

impl RedisWarmBlobCache {
    pub async fn connect(url: &str) -> Result<Self, PorqueMemoryError> {
        let client =
            redis::Client::open(url).map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        let mgr = redis::aio::ConnectionManager::new(client)
            .await
            .map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        Ok(Self { mgr })
    }

    #[cfg(test)]
    pub fn unreachable_warm_stub() -> Self {
        unreachable!("warm cache stub constructed without connect")
    }
}

#[async_trait]
impl WarmPathBlobCache for RedisWarmBlobCache {
    async fn get_json(&self, key: &str) -> Result<Option<Value>, PorqueMemoryError> {
        let mut conn = self.mgr.clone();
        let k = format!("porque:warm:{key}");
        let v: redis::RedisResult<Option<String>> =
            redis::cmd("GET").arg(&k).query_async(&mut conn).await;

        match v.map_err(|e| PorqueMemoryError::Redis(e.to_string()))? {
            Some(s) => Ok(Some(from_str(&s)?)),
            None => Ok(None),
        }
    }

    async fn set_json(
        &self,
        key: &str,
        value: Value,
        ttl_secs: u64,
    ) -> Result<(), PorqueMemoryError> {
        let mut conn = self.mgr.clone();
        let k = format!("porque:warm:{key}");
        let serialized = to_string(&value)?;
        redis::pipe()
            .set(&k, serialized)
            .ignore()
            .expire(&k, ttl_secs as i64)
            .exec_async(&mut conn)
            .await
            .map_err(|e| PorqueMemoryError::Redis(e.to_string()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rediss_url_constructs_tls_client() {
        let client = redis::Client::open("rediss://cache.example.internal:6379")
            .expect("rediss:// URL should be accepted when rustls TLS is enabled");
        assert!(matches!(
            client.get_connection_info().addr,
            redis::ConnectionAddr::TcpTls { .. }
        ));
    }
}
