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

use crate::config::PorqueConfig;
use crate::turn::types::TurnRecord;

use client::HttpGraphitiClient;
use noop::NoopGraphContext;

pub fn build_graph_context(config: &PorqueConfig) -> Arc<dyn GraphContextSource> {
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
    maybe_spawn_ingest(
        client,
        group_id,
        turn_id,
        user_input,
        assistant_response,
        timestamp,
        None,
    );
}

/// Ingest after an optional System One gate. Timeout or error still ingests.
pub fn maybe_spawn_ingest(
    client: Arc<dyn GraphContextSource>,
    group_id: String,
    turn_id: Uuid,
    user_input: String,
    assistant_response: String,
    timestamp: DateTime<Utc>,
    system_one: Option<crate::llm::SystemOneClient>,
) {
    tokio::spawn(async move {
        if !graphiti_should_ingest(system_one.as_ref(), &user_input, &assistant_response).await {
            tracing::info!(%turn_id, "graphiti: ingest skipped");
            return;
        }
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

#[cfg(feature = "server")]
async fn graphiti_should_ingest(
    system_one: Option<&crate::llm::SystemOneClient>,
    input: &str,
    response: &str,
) -> bool {
    use crate::llm::clip_state;
    use superglue::judge::JudgeInput;

    let Some(system_one) = system_one else {
        return true;
    };
    let state = format!(
        "User: {}\nAssistant: {}",
        clip_state(input, 400),
        clip_state(response, 400)
    );
    let Ok(verdict) = system_one
        .judge(ingest_judge(), JudgeInput::text(state))
        .await
    else {
        return true;
    };
    verdict.bool("ingest") != Some(false)
}

#[cfg(feature = "server")]
fn ingest_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.graph_ingest")
            .on_error(OnError::Empty)
            .noul(
                "ingest",
                "Does this turn add entities or relations worth graph ingest?",
            )
            .criteria(
                "Named people, projects, decisions, or lasting relations.",
                "Greeting, noise, or no new graph entities.",
            )
            .done()
            .noul_output("ingest", "ingest")
            .threshold(crate::llm::NOUL_YES)
            .done()
            .build()
            .expect("graph ingest judge")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::system_one::test_client_for;
    use serde_json::json;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn noul_body(noul: f64) -> serde_json::Value {
        json!({
            "model": "jev-latest",
            "answers": { "ingest": { "type": "noul", "noul": noul } },
            "usage": { "input_tokens": 4, "output_tokens": 1 }
        })
    }

    #[tokio::test]
    async fn missing_system_one_ingests() {
        assert!(graphiti_should_ingest(None, "hi", "hello").await);
    }

    #[tokio::test]
    async fn confident_no_skips() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(noul_body(0.1)))
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri());
        assert!(!graphiti_should_ingest(Some(&system_one), "hi", "hello").await);
    }

    #[tokio::test]
    async fn timeout_ingests() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(noul_body(0.1))
                    .set_delay(Duration::from_secs(2)),
            )
            .mount(&server)
            .await;
        let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
        assert!(graphiti_should_ingest(Some(&system_one), "ship Project X", "ok").await);
    }
}
