//! In-process turn harness via [`AppState`] — no HTTP server.
//!
//! ```text
//! export JARVIS_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
//! export OPENAI_API_KEY=sk-...
//! export JARVIS_TURNS_ENABLED=1
//! cargo run --example turn_harness_demo
//! ```

use jarvis::config::JarvisConfig;
use jarvis::turn::types::{CreateTurnRequest, SubmitFeedbackRequest};
use jarvis::AppState;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = JarvisConfig::from_env()?;
    let state = AppState::build(config).await?;

    let session = state
        .turn_engine
        .create_session(serde_json::json!({ "demo": "turn_harness_demo" }))
        .await?;
    println!("session_id={}", session.id);

    let turn = state
        .turn_engine
        .process_turn(
            session.id,
            CreateTurnRequest {
                input: "What is Jarvis in one sentence?".into(),
                modality: "text".into(),
                explicit_instruction: None,
                active_goal_ids: vec![],
                active_projects: vec![],
            },
        )
        .await?;

    println!(
        "turn {} mode={} confidence={:.2}",
        turn.turn_number,
        turn.mode.as_str(),
        turn.mode_confidence
    );
    println!("response: {}", turn.response);

    let feedback = state
        .feedback_handler
        .submit(
            session.id,
            turn.turn_id,
            SubmitFeedbackRequest {
                source: "user".into(),
                target: "response".into(),
                signal: "positive".into(),
                confidence: 0.9,
                domain: Some("demo".into()),
                payload: serde_json::json!({}),
            },
        )
        .await?;
    println!("feedback recorded id={}", feedback.id);

    let history = state.turn_engine.list_turns(session.id).await?;
    println!("turn history count={}", history.len());

    Ok(())
}
