//! Thin binary wrapper around [`porque::scenario_harness`] (see `src/scenario_harness/mod.rs`).
//!
//! ```text
//! export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
//! # Optional: AGENT_SCENARIO_VERBOSE=1  AGENT_SCENARIO_PRINT_MARKDOWN=1   (same as scenario_harness docs)
//! cargo run --example agent_scenario_demo --features scenario-harness
//! ```

#[tokio::main]
async fn main() {
    if let Err(e) = porque::scenario_harness::run().await {
        eprintln!("agent_scenario_demo failed: {e}");
        std::process::exit(1);
    }
}
