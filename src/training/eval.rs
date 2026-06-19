//! Offline evaluation runner over fixture JSON.

use crate::personality::detect_mode;

#[derive(Debug, serde::Deserialize)]
struct ModeFixture {
    input: String,
    modality: String,
    expected: String,
}

pub fn eval_mode_detection_fixtures() -> usize {
    let fixtures: Vec<ModeFixture> = serde_json::from_str(
        r#"[
          {"input":"Should I use Postgres or SQLite?","modality":"text","expected":"decision"},
          {"input":"Fix this ASAP","modality":"text","expected":"urgent"},
          {"input":"hello","modality":"voice","expected":"voice"}
        ]"#,
    )
    .unwrap_or_default();

    let mut passed = 0;
    for f in fixtures {
        let result = detect_mode(&f.input, &f.modality);
        let got = result.mode.as_str();
        if got == f.expected {
            passed += 1;
        }
    }
    passed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_mode_detection() {
        assert_eq!(eval_mode_detection_fixtures(), 3);
    }

    #[test]
    fn eval_detects_exploration_default() {
        let r = detect_mode(
            "How would we design a memory architecture for long horizon agents with many tools?",
            "text",
        );
        assert_eq!(r.mode, crate::turn::types::ConversationMode::Exploration);
    }
}
