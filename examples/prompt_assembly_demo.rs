//! Assemble a full system prompt (7-layer harness) without calling the LLM.
//!
//! ```text
//! cargo run --example prompt_assembly_demo
//! ```

use porque::memory::{RetrievalDegraded, RetrievalOutput};
use porque::personality::{assemble, PromptHarnessInput};
use porque::turn::types::ConversationMode;

fn main() {
    let retrieval = RetrievalOutput {
        items: vec![],
        profile_snapshot: None,
        active_goals: vec![],
        degraded: RetrievalDegraded::None,
    };

    let assembled = assemble(PromptHarnessInput {
        mode: ConversationMode::Exploration,
        retrieval: &retrieval,
        recent_turns: &[],
        user_input: "Explain how Porque assembles prompts.",
        explicit_instruction: Some("Keep it under three paragraphs.".into()),
        graph_context_md: Some("### Graph context\n\n- **Project**: Uses Restate\n"),
        restructuring_md: None,
        harness_md: None,
    });

    println!("system_prompt_hash={}", assembled.system_prompt_hash);
    println!(
        "--- assembled system prompt ---\n{}",
        assembled.system_prompt
    );

    assert!(assembled.system_prompt.contains("Stable character"));
    assert!(assembled.system_prompt.contains("Explain how Porque"));
    assert!(assembled.system_prompt.contains("Graph context"));
    println!("\nOK: stable character and user input present");
}
