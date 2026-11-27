//! Full end-to-end walkthrough of the standalone Porque system (in-process via [`AppState`]).
//!
//! Covers: memory seed, session, LLM turns, feedback/reinforcement, audit, artifacts,
//! consolidation, profile apply, and training outbox drain.
//!
//! Requires Postgres and a live OpenAI key. Optional: `REDIS_URL`, `QDRANT_URL`.
//!
//! Re-running may skip nightly consolidation if the same idempotency window already completed.
//!
//! ```text
//! export PORQUE_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
//! export OPENAI_API_KEY=sk-...
//! export PORQUE_TURNS_ENABLED=1
//! cargo run --example full_stack_demo
//! ```

use chrono::Utc;
use uuid::Uuid;

use porque::artifacts::CreateArtifactRequest;
use porque::audit::{record_audit_event, AuditEvent};
use porque::config::PorqueConfig;
use porque::consolidation::pattern_extract::apply_profile_candidate;
use porque::consolidation::{run_job, ConsolidationJob};
use porque::memory::MemoryType;
use porque::storage::{PorqueMemoryStore, UpsertGoal, UpsertMemory};
use porque::training::outbox::{drain_training_outbox, load_signal_weights};
use porque::turn::types::{CreateTurnRequest, SubmitFeedbackRequest};
use porque::{AgentScope, AppState};

const SEED_TOKEN: &str = "full_stack_demo_seed";
const GOAL_STATEMENT: &str = "Understand how Porque full_stack_demo works end to end";

fn step(n: u32, label: &str) {
    println!("\n=== [{n}] {label} ===");
}

async fn seed_memory(
    state: &AppState,
    scope: &AgentScope,
) -> Result<(Uuid, Uuid), Box<dyn std::error::Error>> {
    let fact_id = PorqueMemoryStore::upsert_memory(
        state.memory_store.as_ref(),
        scope,
        UpsertMemory {
            id: None,
            content: format!(
                "Porque is a standalone personal intelligence system. {SEED_TOKEN} demo fact."
            ),
            summary: Some("full_stack_demo seed fact".into()),
            memory_type: MemoryType::Fact,
            valid_from: Some(Utc::now()),
            valid_until: None,
            confidence: 0.9,
            importance: 0.75,
            applies_when: None,
            projects: vec!["full_stack_demo".into()],
            domain: Some("demo".into()),
            supersedes_id: None,
            source_turn_id: None,
            state: "stable".into(),
            qdrant_payload: serde_json::json!({}),
            enqueue_index: false,
        },
    )
    .await?;

    let goal_id = PorqueMemoryStore::upsert_goal(
        state.memory_store.as_ref(),
        scope,
        UpsertGoal {
            id: None,
            statement: GOAL_STATEMENT.into(),
            goal_type: "learning".into(),
            status: "active".into(),
            confidence: 0.85,
            derived_from: vec![],
        },
    )
    .await?;

    Ok((fact_id, goal_id))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut checklist: Vec<&str> = Vec::new();
    let scope = AgentScope::Owner;

    step(1, "Build AppState (config, migrations, retrieval wiring)");
    let config = PorqueConfig::from_env()?;
    let state = AppState::build(config).await?;
    checklist.push("AppState");
    println!("ready");

    step(2, "Seed memory (fact + active goal)");
    let (fact_id, goal_id) = seed_memory(&state, &scope).await?;
    checklist.push("memory seed");
    println!("fact={fact_id} goal={goal_id}");

    step(3, "Create session");
    let session = state
        .turn_engine
        .create_session(&scope, serde_json::json!({ "demo": "full_stack_demo" }))
        .await?;
    checklist.push("session");
    println!("session_id={}", session.id);

    step(
        4,
        "Turn 1 (mode, retrieval, prompt, LLM, interaction memory, training enqueue)",
    );
    let turn1 = state
        .turn_engine
        .process_turn(
            &scope,
            session.id,
            CreateTurnRequest {
                input: format!(
                    "Explain what Porque is and how {SEED_TOKEN} relates to personal intelligence."
                ),
                modality: "text".into(),
                explicit_instruction: Some("Answer in two short paragraphs.".into()),
                active_goal_ids: vec![goal_id],
                active_projects: vec!["full_stack_demo".into()],
            },
        )
        .await?;
    checklist.push("turn 1");
    println!(
        "turn={} mode={} confidence={:.2}",
        turn1.turn_number,
        turn1.mode.as_str(),
        turn1.mode_confidence
    );
    println!(
        "response (truncated): {}…",
        turn1.response.chars().take(120).collect::<String>()
    );

    step(5, "Correction feedback (reinforcement path)");
    let _feedback = state
        .feedback_handler
        .submit(
            &scope,
            session.id,
            turn1.turn_id,
            SubmitFeedbackRequest {
                source: "user".into(),
                target: "response".into(),
                signal: "correction".into(),
                confidence: 0.9,
                domain: Some("demo".into()),
                payload: serde_json::json!({
                    "correction": "Prefer calling it a personal intelligence system, not an assistant."
                }),
            },
        )
        .await?;
    checklist.push("feedback + reinforcement");

    step(6, "Audit event");
    let audit_id = record_audit_event(
        &state.pool,
        Some(turn1.turn_id),
        AuditEvent {
            action_type: "demo_turn".into(),
            description: "Recorded full_stack_demo turn 1".into(),
            domain: Some("demo".into()),
            autonomy_level: 0,
            user_confirmed: true,
            outcome: Some("completed".into()),
            reversibility: Some("reversible".into()),
            payload: serde_json::json!({ "example": "full_stack_demo" }),
        },
    )
    .await?;
    checklist.push("audit");
    println!("audit_id={audit_id}");

    step(7, "Create artifact");
    let artifact = state
        .artifact_store
        .create(
            &scope,
            CreateArtifactRequest {
                artifact_type: "notes".into(),
                title: "Full stack demo notes".into(),
                content: format!("# Demo\n\nSeed token: {SEED_TOKEN}\n\nGoal: {GOAL_STATEMENT}"),
                projects: vec!["full_stack_demo".into()],
                domain: Some("demo".into()),
                metadata: serde_json::json!({ "turn_id": turn1.turn_id }),
                supersedes_id: None,
            },
        )
        .await?;
    checklist.push("artifact");
    println!("artifact_id={} title={}", artifact.id, artifact.title);

    step(8, "Turn 2 (recent turns + retrieval)");
    let turn2 = state
        .turn_engine
        .process_turn(
            &scope,
            session.id,
            CreateTurnRequest {
                input: "What did we just discuss about Porque and the demo goal?".into(),
                modality: "text".into(),
                explicit_instruction: None,
                active_goal_ids: vec![goal_id],
                active_projects: vec!["full_stack_demo".into()],
            },
        )
        .await?;
    checklist.push("turn 2");
    println!(
        "turn={} mode={} response (truncated): {}…",
        turn2.turn_number,
        turn2.mode.as_str(),
        turn2.response.chars().take(120).collect::<String>()
    );

    step(9, "Nightly consolidation");
    let nightly = run_job(
        ConsolidationJob::Nightly,
        state.memory_store.as_ref(),
        &state.pool,
    )
    .await?;
    checklist.push("consolidation");
    println!("{nightly}");

    step(10, "Apply profile candidate (if pending)");
    let owner_summary = nightly.get("scopes").and_then(|s| s.get("owner"));
    if let Some(candidate) = owner_summary
        .and_then(|s| s.get("profile_candidate"))
        .and_then(|v| v.as_str())
    {
        if let Ok(candidate_id) = Uuid::parse_str(candidate) {
            let profile_id =
                apply_profile_candidate(state.memory_store.as_ref(), &state.pool, candidate_id)
                    .await?;
            checklist.push("profile apply");
            println!("applied profile_id={profile_id}");
        } else {
            println!("no profile candidate this run");
        }
    } else if owner_summary
        .and_then(|s| s.get("skipped"))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        println!("consolidation skipped (idempotent window already completed)");
    } else {
        println!("no profile candidate this run");
    }

    step(11, "Training outbox (signal weights + drain)");
    let weights = load_signal_weights(&state.pool).await?;
    let drained = drain_training_outbox(&state.pool, 64).await?;
    checklist.push("training outbox");
    println!("signal_weights={weights}");
    println!("drained {drained} training row(s)");

    step(12, "Summary");
    println!("Completed steps:");
    for item in &checklist {
        println!("  - {item}");
    }
    println!("\nFull stack demo finished OK.");

    Ok(())
}
