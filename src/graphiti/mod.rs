//! Optional Graphiti sidecar integration (entity graph context).

mod client;
mod markdown;
mod noop;
mod source;
mod types;

pub use markdown::format_graph_context_markdown;
pub use source::GraphContextSource;
pub use types::{GraphContextDegraded, GraphContextSnapshot, GraphMessage, GraphRoleType};

use std::sync::Arc;

use chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::config::JarvisConfig;
use crate::turn::types::TurnRecord;

use client::HttpGraphitiClient;
use noop::NoopGraphContext;

pub fn build_graph_context(config: &JarvisConfig) -> Arc<dyn GraphContextSource> {
    if let Some(client) = HttpGraphitiClient::from_config(config) {
        Arc::new(client)
    } else {
        Arc::new(NoopGraphContext)
    }
}

/// Build Graphiti messages from recent turns plus the current user input.
#[must_use]
pub fn messages_for_turn(recent_turns: &[TurnRecord], current_input: &str) -> Vec<GraphMessage> {
    let mut messages = Vec::new();
    for turn in recent_turns {
        messages.push(GraphMessage {
            content: turn.input.clone(),
            role_type: GraphRoleType::User,
            uuid: Some(format!("{}-user", turn.id)),
            role: Some("user".into()),
            timestamp: turn.created_at,
            source_description: String::new(),
        });
        if let Some(resp) = &turn.response {
            messages.push(GraphMessage {
                content: resp.clone(),
                role_type: GraphRoleType::Assistant,
                uuid: Some(format!("{}-assistant", turn.id)),
                role: Some("assistant".into()),
                timestamp: turn.created_at,
                source_description: String::new(),
            });
        }
    }
    messages.push(GraphMessage {
        content: current_input.to_string(),
        role_type: GraphRoleType::User,
        uuid: None,
        role: Some("user".into()),
        timestamp: Utc::now(),
        source_description: String::new(),
    });
    messages
}

/// Fire-and-forget Graphiti ingest for a completed turn.
pub fn spawn_ingest(
    client: Arc<dyn GraphContextSource>,
    group_id: String,
    turn_id: Uuid,
    user_input: String,
    assistant_response: String,
    timestamp: DateTime<Utc>,
) {
    tokio::spawn(async move {
        client
            .ingest_turn(
                &group_id,
                turn_id,
                &user_input,
                &assistant_response,
                timestamp,
            )
            .await;
    });
}
