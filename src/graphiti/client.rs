//! HTTP client for the Graphiti FastAPI sidecar.

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use reqwest::Client;
use tracing::warn;
use uuid::Uuid;

use crate::config::JarvisConfig;

use super::source::GraphContextSource;
use super::types::{
    build_add_messages_body, build_get_memory_body, GetMemoryResponse, GraphContextSnapshot,
    GraphMessage, GraphRoleType,
};

pub struct HttpGraphitiClient {
    base_url: String,
    read_timeout: Duration,
    ingest_timeout: Duration,
    ingest_enabled: bool,
    http: Client,
}

impl HttpGraphitiClient {
    pub fn from_config(config: &JarvisConfig) -> Option<Self> {
        let base_url = config
            .graphiti_url
            .as_ref()?
            .trim_end_matches('/')
            .to_string();
        Some(Self {
            base_url,
            read_timeout: Duration::from_millis(config.graphiti_read_timeout_ms),
            ingest_timeout: Duration::from_millis(config.graphiti_ingest_timeout_ms),
            ingest_enabled: config.graphiti_ingest_enabled,
            http: Client::builder().build().expect("reqwest client"),
        })
    }
}

#[async_trait]
impl GraphContextSource for HttpGraphitiClient {
    async fn fetch_context(
        &self,
        group_id: &str,
        messages: &[GraphMessage],
        max_facts: usize,
    ) -> GraphContextSnapshot {
        let url = format!("{}/get-memory", self.base_url);
        let body = build_get_memory_body(group_id, messages, max_facts);
        let response = self
            .http
            .post(&url)
            .timeout(self.read_timeout)
            .json(&body)
            .send()
            .await;

        match response {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<GetMemoryResponse>().await {
                    Ok(payload) => GraphContextSnapshot {
                        facts: payload
                            .facts
                            .into_iter()
                            .map(super::types::GraphFact::from_response)
                            .collect(),
                        degraded: super::types::GraphContextDegraded::None,
                    },
                    Err(e) => {
                        warn!(error = %e, "graphiti get-memory decode failed");
                        GraphContextSnapshot::degraded(e.to_string())
                    }
                }
            }
            Ok(resp) => {
                let detail = format!("HTTP {}", resp.status());
                warn!(status = %resp.status(), "graphiti get-memory failed");
                GraphContextSnapshot::degraded(detail)
            }
            Err(e) => {
                warn!(error = %e, "graphiti get-memory request failed");
                GraphContextSnapshot::degraded(e.to_string())
            }
        }
    }

    async fn ingest_turn(
        &self,
        group_id: &str,
        turn_id: Uuid,
        user_input: &str,
        assistant_response: &str,
        timestamp: DateTime<Utc>,
    ) {
        if !self.ingest_enabled {
            return;
        }

        let user_uuid = format!("{turn_id}-user");
        let assistant_uuid = format!("{turn_id}-assistant");
        let messages = [
            GraphMessage {
                content: user_input.to_string(),
                role_type: GraphRoleType::User,
                uuid: Some(user_uuid),
                role: Some("user".into()),
                timestamp,
                source_description: "jarvis turn".into(),
            },
            GraphMessage {
                content: assistant_response.to_string(),
                role_type: GraphRoleType::Assistant,
                uuid: Some(assistant_uuid),
                role: Some("assistant".into()),
                timestamp,
                source_description: "jarvis turn".into(),
            },
        ];
        let url = format!("{}/messages", self.base_url);
        let body = build_add_messages_body(group_id, &messages);
        let response = self
            .http
            .post(&url)
            .timeout(self.ingest_timeout)
            .json(&body)
            .send()
            .await;

        match response {
            Ok(resp) if resp.status().is_success() || resp.status().as_u16() == 202 => {}
            Ok(resp) => {
                warn!(status = %resp.status(), turn_id = %turn_id, "graphiti ingest failed");
            }
            Err(e) => {
                warn!(error = %e, turn_id = %turn_id, "graphiti ingest request failed");
            }
        }
    }

    async fn healthcheck(&self) -> Result<(), String> {
        let url = format!("{}/healthcheck", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(self.read_timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if resp.status().is_success() {
            Ok(())
        } else {
            Err(format!("graphiti healthcheck HTTP {}", resp.status()))
        }
    }
}
