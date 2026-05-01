//! Thin binary wrapper around [`jarvis::scenario_harness`] (see `src/scenario_harness.rs`).
//!
//! ```text
//! export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
//! # Optional: AGENT_SCENARIO_VERBOSE=1  AGENT_SCENARIO_PRINT_MARKDOWN=1   (same as scenario_harness docs)
//! cargo run --example agent_scenario_demo --features scenario-harness
//! ```

#[tokio::main]
async fn main() {
    if let Err(e) = jarvis::scenario_harness::run().await {
        eprintln!("agent_scenario_demo failed: {e}");
        std::process::exit(1);
    }
}
