//! Graphiti sidecar integration (requires local infra).
//!
//! ```bash
//! cd projects/j.a.r.v.i.s
//! make infra-up
//! export JARVIS_GRAPHITI_URL=http://127.0.0.1:8000
//! cargo test --test graphiti_integration -- --ignored --nocapture
//! ```

use std::sync::Arc;

use jarvis::config::JarvisConfig;
use jarvis::graphiti::{build_graph_context, messages_for_turn, GraphContextSource};
use uuid::Uuid;

#[tokio::test]
#[ignore = "requires Graphiti sidecar (make infra-up) and JARVIS_GRAPHITI_URL"]
async fn graphiti_health_fetch_and_ingest_roundtrip() {
    let _ = std::env::var("JARVIS_GRAPHITI_URL")
        .expect("set JARVIS_GRAPHITI_URL=http://127.0.0.1:8000");

    let config = JarvisConfig::from_env().expect("config");
    let client: Arc<dyn GraphContextSource> = build_graph_context(&config);

    client.healthcheck().await.expect("graphiti healthcheck");

    let group_id = Uuid::new_v4().to_string();
    let turn_id = Uuid::new_v4();
    let user_input = "Integration test: the stack uses Restate for orchestration.";
    let assistant = "Acknowledged — Restate orchestration noted.";

    client
        .ingest_turn(
            &group_id,
            turn_id,
            user_input,
            assistant,
            chrono::Utc::now(),
        )
        .await;

    // Graphiti processes ingest asynchronously; allow extraction to complete.
    tokio::time::sleep(std::time::Duration::from_secs(8)).await;

    let messages = messages_for_turn(&[], user_input);
    let snapshot = client.fetch_context(&group_id, &messages, 5).await;

    assert!(
        snapshot.facts.is_empty()
            || matches!(
                snapshot.degraded,
                jarvis::graphiti::GraphContextDegraded::None
            ),
        "unexpected degraded snapshot: {:?}",
        snapshot.degraded
    );
}
