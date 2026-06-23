//! No-op Graphiti client when integration is disabled.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::source::GraphContextSource;
use super::types::{GraphContextSnapshot, GraphMessage};

pub struct NoopGraphContext;

#[async_trait]
impl GraphContextSource for NoopGraphContext {
    async fn fetch_context(
        &self,
        _group_id: &str,
        _messages: &[GraphMessage],
        _max_facts: usize,
    ) -> GraphContextSnapshot {
        GraphContextSnapshot::empty()
    }

    async fn ingest_turn(
        &self,
        _group_id: &str,
        _turn_id: Uuid,
        _user_input: &str,
        _assistant_response: &str,
        _timestamp: DateTime<Utc>,
    ) {
    }

    async fn healthcheck(&self) -> Result<(), String> {
        Ok(())
    }
}
