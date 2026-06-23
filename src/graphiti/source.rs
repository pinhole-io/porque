//! Graph context source trait.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::types::{GraphContextSnapshot, GraphMessage};

#[async_trait]
pub trait GraphContextSource: Send + Sync {
    async fn fetch_context(
        &self,
        group_id: &str,
        messages: &[GraphMessage],
        max_facts: usize,
    ) -> GraphContextSnapshot;

    async fn ingest_turn(
        &self,
        group_id: &str,
        turn_id: Uuid,
        user_input: &str,
        assistant_response: &str,
        timestamp: DateTime<Utc>,
    );

    async fn healthcheck(&self) -> Result<(), String>;
}
