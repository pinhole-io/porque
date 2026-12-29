use super::*;

pub(super) fn payload_string(payload: &serde_json::Value, key: &str) -> String {
    payload
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

pub(super) fn payload_opt(payload: &serde_json::Value, key: &str) -> Option<String> {
    payload
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
}

#[must_use]
pub fn clip_field(text: &str) -> String {
    let mut out = String::new();
    for (i, ch) in text.chars().enumerate() {
        if i >= MAX_FIELD_CHARS {
            break;
        }
        if ch == '\0' {
            continue;
        }
        out.push(ch);
    }
    out
}

/// A repeated once-denial, or any session or project denial, is a boundary.
#[must_use]
pub fn denial_is_boundary(scope: CommandScope, prior_same: i64) -> bool {
    !matches!(scope, CommandScope::Once) || prior_same >= 1
}

/// Result of comparing the current user turn with the previous assistant turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplicitSignal {
    pub kind: InteractionSignalKind,
    pub confidence: f64,
    pub severity: f64,
}

impl ImplicitSignal {
    #[must_use]
    pub fn snapshot_value(&self) -> serde_json::Value {
        serde_json::json!({
            "signal": self.kind.signal_name(),
            "category": self.kind.category_name(),
            "confidence": self.confidence,
            "severity": self.severity,
        })
    }

    #[must_use]
    pub fn into_request(self, session_id: Uuid, turn_id: Uuid) -> RecordSignalRequest {
        RecordSignalRequest {
            session_id,
            turn_id: Some(turn_id),
            kind: self.kind,
            detector: SignalDetector::SystemOne,
            source: "system_one".into(),
            target: "turn".into(),
            confidence: self.confidence,
            severity: self.severity,
            domain: None,
        }
    }
}

/// Classify the user turn against the previous assistant message.
///
/// Returns `None` when System One is off, the call fails, or the turn is not a
/// correction and not an ignored message.
#[cfg(feature = "server")]
pub async fn classify_interaction(
    system_one: Option<&crate::llm::SystemOneClient>,
    previous_response: &str,
    user_input: &str,
) -> Option<ImplicitSignal> {
    use crate::llm::clip_state;
    use superglue::judge::JudgeInput;

    let system_one = system_one?;
    if previous_response.trim().is_empty() || user_input.trim().is_empty() {
        return None;
    }
    let state = format!(
        "Previous assistant:\n{}\n\nCurrent user:\n{}",
        clip_state(previous_response, 800),
        clip_state(user_input, 800)
    );
    let verdict = system_one
        .judge(interaction_judge(), JudgeInput::text(state))
        .await
        .ok()?;
    let relation = verdict.text("relation")?;
    let confidence = verdict.number("relation_confidence").unwrap_or(0.0);
    let severity = confidence.clamp(0.0, 1.0);
    let kind = match relation {
        "correction" => InteractionSignalKind::Correction {
            category: verdict
                .text("category")
                .and_then(CorrectionCategory::parse)
                .unwrap_or(CorrectionCategory::Other),
            text: clip_field(user_input),
        },
        "message_ignored" => InteractionSignalKind::MessageIgnored { note: None },
        _ => return None,
    };
    Some(ImplicitSignal {
        kind: kind.normalized(),
        confidence,
        severity,
    })
}

#[cfg(feature = "server")]
pub(super) fn interaction_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError, UnknownPolicy};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.interaction_signal")
            .on_error(OnError::Empty)
            .choice(
                "relation",
                "How does this user turn relate to the previous assistant message?",
            )
            .option(
                "none",
                "The user continues, asks something new, or the link is unclear.",
            )
            .option(
                "correction",
                "The user corrects, rejects, or replaces the previous assistant claim or action.",
            )
            .option(
                "message_ignored",
                "The user skips the assistant question or prompt and moves on.",
            )
            .done()
            .choice_output("relation", "relation")
            .omit("none")
            .on_unknown(UnknownPolicy::Omit)
            .emit_confidence()
            .done()
            .choice(
                "category",
                "When the user is correcting, what kind of correction is it?",
            )
            .option("factual", "A fact, name, or claim is wrong.")
            .option("style", "The response style or tone is wrong.")
            .option("preference", "A standing user preference was missed.")
            .option("scope", "The assistant did too much or too little.")
            .option("tool_usage", "A tool, command, or action was wrong.")
            .option("other", "Some other correction.")
            .option("none", "This is not a correction.")
            .done()
            .choice_output("category", "category")
            .omit("none")
            .on_unknown(UnknownPolicy::Omit)
            .done()
            .build()
            .expect("interaction signal judge")
    })
}
