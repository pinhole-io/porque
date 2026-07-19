//! Rule-based mode detection — no database or LLM.
//!
//! ```text
//! cargo run --example mode_detection_demo
//! ```

use porque::personality::detect_mode;

fn main() {
    let samples: &[(&str, &str)] = &[
        ("Should I use Postgres or SQLite for this?", "text"),
        ("Deploy the fix now ASAP", "text"),
        (
            "How would we design a memory architecture for long-horizon agents?",
            "text",
        ),
        ("Run the migration script", "text"),
        ("hello there", "voice"),
    ];

    for (input, modality) in samples {
        let result = detect_mode(input, modality);
        println!(
            "[{modality}] mode={} confidence={:.2} features={:?}\n  input: {input}\n",
            result.mode.as_str(),
            result.confidence,
            result.features,
        );
    }
}
