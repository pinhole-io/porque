//! Rule-based mode detection with logged features.

use crate::turn::types::{ConversationMode, ModeResult};

/// Detect conversational mode from user input before retrieval.
#[must_use]
pub fn detect_mode(input: &str, modality: &str) -> ModeResult {
    let text = input.trim();
    let lower = text.to_ascii_lowercase();
    let mut features = Vec::new();
    let word_count = text.split_whitespace().count();

    if modality.eq_ignore_ascii_case("voice") {
        features.push("modality:voice".into());
        return ModeResult {
            mode: ConversationMode::Voice,
            confidence: 0.95,
            features,
        };
    }

    let urgent_markers = ["asap", "urgent", "now", "immediately", "hurry"];
    if word_count <= 8 && urgent_markers.iter().any(|m| lower.contains(m)) {
        features.push("short_imperative".into());
        features.push("urgency_marker".into());
        return ModeResult {
            mode: ConversationMode::Urgent,
            confidence: 0.85,
            features,
        };
    }

    let decision_markers = [
        "should i",
        "which one",
        "compare",
        "versus",
        " vs ",
        "tradeoff",
        "choose between",
        "recommend",
    ];
    if decision_markers.iter().any(|m| lower.contains(m)) {
        features.push("decision_language".into());
        return ModeResult {
            mode: ConversationMode::Decision,
            confidence: 0.82,
            features,
        };
    }

    let execution_markers = [
        "run ",
        "execute",
        "deploy",
        "fix ",
        "implement",
        "write a script",
        "create a",
        "add ",
        "delete ",
        "update ",
    ];
    if word_count <= 40 && execution_markers.iter().any(|m| lower.contains(m)) {
        features.push("direct_task".into());
        return ModeResult {
            mode: ConversationMode::Execution,
            confidence: 0.78,
            features,
        };
    }

    let exploration_markers = [
        "why ",
        "how would",
        "what if",
        "architecture",
        "design",
        "explore",
        "think about",
        "brainstorm",
    ];
    if word_count > 40 || exploration_markers.iter().any(|m| lower.contains(m)) {
        features.push("speculative_or_long".into());
        return ModeResult {
            mode: ConversationMode::Exploration,
            confidence: 0.75,
            features,
        };
    }

    if word_count <= 15 {
        features.push("default_execution_short".into());
        ModeResult {
            mode: ConversationMode::Execution,
            confidence: 0.55,
            features,
        }
    } else {
        features.push("default_exploration".into());
        ModeResult {
            mode: ConversationMode::Exploration,
            confidence: 0.55,
            features,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_decision_mode() {
        let r = detect_mode("Should I use Postgres or SQLite?", "text");
        assert_eq!(r.mode, ConversationMode::Decision);
    }

    #[test]
    fn detects_voice_modality() {
        let r = detect_mode("hello", "voice");
        assert_eq!(r.mode, ConversationMode::Voice);
    }

    #[test]
    fn detects_urgent_mode() {
        let r = detect_mode("Fix this ASAP", "text");
        assert_eq!(r.mode, ConversationMode::Urgent);
    }
}
