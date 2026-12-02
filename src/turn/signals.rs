//! Typed user interaction signals and the implicit turn classifier.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::PorqueMemoryError;

/// Maximum JSON size of one stored signal payload.
pub const MAX_SIGNAL_PAYLOAD_BYTES: usize = 8 * 1024;

const MAX_FIELD_CHARS: usize = 240;

/// How long an approval applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandScope {
    Once,
    Session,
    Project,
}

impl CommandScope {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Session => "session",
            Self::Project => "project",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "once" => Some(Self::Once),
            "session" => Some(Self::Session),
            "project" => Some(Self::Project),
            _ => None,
        }
    }
}

/// What kind of correction the user made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionCategory {
    Factual,
    Style,
    Preference,
    Scope,
    ToolUsage,
    Other,
}

impl CorrectionCategory {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Factual => "factual",
            Self::Style => "style",
            Self::Preference => "preference",
            Self::Scope => "scope",
            Self::ToolUsage => "tool_usage",
            Self::Other => "other",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "factual" => Some(Self::Factual),
            "style" => Some(Self::Style),
            "preference" => Some(Self::Preference),
            "scope" => Some(Self::Scope),
            "tool_usage" => Some(Self::ToolUsage),
            "other" => Some(Self::Other),
            _ => None,
        }
    }

    #[must_use]
    pub fn learns_pattern(self) -> bool {
        matches!(self, Self::Style | Self::Preference)
    }
}

/// One classified user interaction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InteractionSignalKind {
    Correction {
        category: CorrectionCategory,
        text: String,
    },
    CommandApproved {
        tool: String,
        resource: Option<String>,
        scope: CommandScope,
    },
    CommandDenied {
        tool: String,
        resource: Option<String>,
        scope: CommandScope,
        reason: Option<String>,
    },
    MessageIgnored {
        note: Option<String>,
    },
    TurnCancelled {
        stage: Option<String>,
    },
    ExplicitPositive,
    ExplicitNegative,
}

impl InteractionSignalKind {
    #[must_use]
    pub fn signal_name(&self) -> &'static str {
        match self {
            Self::Correction { .. } => "correction",
            Self::CommandApproved { .. } => "command_approved",
            Self::CommandDenied { .. } => "command_denied",
            Self::MessageIgnored { .. } => "message_ignored",
            Self::TurnCancelled { .. } => "turn_cancelled",
            Self::ExplicitPositive => "positive",
            Self::ExplicitNegative => "negative",
        }
    }

    #[must_use]
    pub fn category_name(&self) -> Option<&'static str> {
        match self {
            Self::Correction { category, .. } => Some(category.as_str()),
            _ => None,
        }
    }

    /// Clip free text so a signal cannot carry an unbounded payload.
    #[must_use]
    pub fn normalized(self) -> Self {
        match self {
            Self::Correction { category, text } => Self::Correction {
                category,
                text: clip_field(&text),
            },
            Self::CommandApproved {
                tool,
                resource,
                scope,
            } => Self::CommandApproved {
                tool: clip_field(&tool),
                resource: resource
                    .as_deref()
                    .map(clip_field)
                    .filter(|s| !s.is_empty()),
                scope,
            },
            Self::CommandDenied {
                tool,
                resource,
                scope,
                reason,
            } => Self::CommandDenied {
                tool: clip_field(&tool),
                resource: resource
                    .as_deref()
                    .map(clip_field)
                    .filter(|s| !s.is_empty()),
                scope,
                reason: reason.as_deref().map(clip_field).filter(|s| !s.is_empty()),
            },
            Self::MessageIgnored { note } => Self::MessageIgnored {
                note: note.as_deref().map(clip_field).filter(|s| !s.is_empty()),
            },
            Self::TurnCancelled { stage } => Self::TurnCancelled {
                stage: stage.as_deref().map(clip_field).filter(|s| !s.is_empty()),
            },
            other => other,
        }
    }

    pub(crate) fn payload(&self) -> serde_json::Value {
        match self {
            Self::Correction { category, text } => serde_json::json!({
                "category": category.as_str(),
                "correction": text,
            }),
            Self::CommandApproved {
                tool,
                resource,
                scope,
            } => serde_json::json!({
                "tool": tool,
                "resource": resource,
                "scope": scope.as_str(),
            }),
            Self::CommandDenied {
                tool,
                resource,
                scope,
                reason,
            } => serde_json::json!({
                "tool": tool,
                "resource": resource,
                "scope": scope.as_str(),
                "reason": reason,
            }),
            Self::MessageIgnored { note } => serde_json::json!({ "note": note }),
            Self::TurnCancelled { stage } => serde_json::json!({ "stage": stage }),
            Self::ExplicitPositive | Self::ExplicitNegative => serde_json::json!({}),
        }
    }
}

/// Who observed the signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalDetector {
    Explicit,
    Runtime,
    SystemOne,
    Distill,
}

impl SignalDetector {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Runtime => "runtime",
            Self::SystemOne => "system_one",
            Self::Distill => "distill",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "explicit" => Some(Self::Explicit),
            "runtime" => Some(Self::Runtime),
            "system_one" => Some(Self::SystemOne),
            "distill" => Some(Self::Distill),
            _ => None,
        }
    }
}

/// Request to store one interaction signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordSignalRequest {
    pub session_id: Uuid,
    pub turn_id: Option<Uuid>,
    pub kind: InteractionSignalKind,
    pub detector: SignalDetector,
    pub source: String,
    pub target: String,
    pub confidence: f64,
    pub severity: f64,
    pub domain: Option<String>,
}

impl RecordSignalRequest {
    /// Build a typed request from the legacy feedback body.
    ///
    /// Returns `None` when `signal` is not a known interaction kind.
    #[must_use]
    pub fn from_legacy(
        session_id: Uuid,
        turn_id: Uuid,
        req: &crate::turn::SubmitFeedbackRequest,
    ) -> Option<Self> {
        let kind = legacy_kind(&req.signal, &req.payload)?;
        Some(Self {
            session_id,
            turn_id: Some(turn_id),
            kind,
            detector: SignalDetector::Explicit,
            source: clip_field(&req.source),
            target: clip_field(&req.target),
            confidence: req.confidence,
            severity: req.confidence.clamp(0.0, 1.0),
            domain: req
                .domain
                .as_deref()
                .map(clip_field)
                .filter(|value| !value.is_empty()),
        })
    }

    pub(crate) fn validate(&self) -> Result<(), PorqueMemoryError> {
        if self.source.trim().is_empty() || self.source.chars().count() > 64 {
            return Err(PorqueMemoryError::InvalidSignal(
                "source must be 1 to 64 characters".into(),
            ));
        }
        if self.target.trim().is_empty() || self.target.chars().count() > 64 {
            return Err(PorqueMemoryError::InvalidSignal(
                "target must be 1 to 64 characters".into(),
            ));
        }
        let payload = self.kind.payload();
        let bytes = serde_json::to_vec(&payload)?;
        if bytes.len() > MAX_SIGNAL_PAYLOAD_BYTES {
            return Err(PorqueMemoryError::InvalidSignal(
                "signal payload is too large".into(),
            ));
        }
        Ok(())
    }
}

fn legacy_kind(signal: &str, payload: &serde_json::Value) -> Option<InteractionSignalKind> {
    let kind = match signal.trim().to_ascii_lowercase().as_str() {
        "correction" => InteractionSignalKind::Correction {
            category: payload
                .get("category")
                .and_then(|v| v.as_str())
                .and_then(CorrectionCategory::parse)
                .unwrap_or(CorrectionCategory::Other),
            text: payload
                .get("correction")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        },
        "positive" => InteractionSignalKind::ExplicitPositive,
        "negative" => InteractionSignalKind::ExplicitNegative,
        "command_approved" => InteractionSignalKind::CommandApproved {
            tool: payload_string(payload, "tool"),
            resource: payload_opt(payload, "resource"),
            scope: payload
                .get("scope")
                .and_then(|v| v.as_str())
                .and_then(CommandScope::parse)
                .unwrap_or(CommandScope::Once),
        },
        "command_denied" => InteractionSignalKind::CommandDenied {
            tool: payload_string(payload, "tool"),
            resource: payload_opt(payload, "resource"),
            scope: payload
                .get("scope")
                .and_then(|v| v.as_str())
                .and_then(CommandScope::parse)
                .unwrap_or(CommandScope::Once),
            reason: payload_opt(payload, "reason"),
        },
        "message_ignored" => InteractionSignalKind::MessageIgnored {
            note: payload_opt(payload, "note"),
        },
        "turn_cancelled" => InteractionSignalKind::TurnCancelled {
            stage: payload_opt(payload, "stage"),
        },
        _ => return None,
    };
    Some(kind.normalized())
}

fn payload_string(payload: &serde_json::Value, key: &str) -> String {
    payload
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn payload_opt(payload: &serde_json::Value, key: &str) -> Option<String> {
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
fn interaction_judge() -> &'static superglue::judge::JudgeConfig {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_categories_and_scopes() {
        assert_eq!(
            CorrectionCategory::parse("tool_usage"),
            Some(CorrectionCategory::ToolUsage)
        );
        assert_eq!(CommandScope::parse("project"), Some(CommandScope::Project));
        assert_eq!(
            SignalDetector::parse("system_one"),
            Some(SignalDetector::SystemOne)
        );
        assert!(CorrectionCategory::Style.learns_pattern());
        assert!(!CorrectionCategory::Factual.learns_pattern());
    }

    #[test]
    fn legacy_correction_keeps_text_and_category() {
        let request = RecordSignalRequest::from_legacy(
            Uuid::nil(),
            Uuid::nil(),
            &crate::turn::types::SubmitFeedbackRequest {
                source: "user".into(),
                target: "response".into(),
                signal: "correction".into(),
                confidence: 0.9,
                domain: None,
                payload: serde_json::json!({
                    "category": "style",
                    "correction": "Be terse."
                }),
            },
        )
        .expect("legacy correction");
        assert_eq!(request.kind.signal_name(), "correction");
        assert_eq!(request.kind.category_name(), Some("style"));
        assert!(matches!(
            request.kind,
            InteractionSignalKind::Correction {
                category: CorrectionCategory::Style,
                ..
            }
        ));
    }

    #[test]
    fn clips_long_correction_text() {
        let kind = InteractionSignalKind::Correction {
            category: CorrectionCategory::Factual,
            text: "x".repeat(400),
        }
        .normalized();
        let InteractionSignalKind::Correction { text, .. } = kind else {
            panic!("correction");
        };
        assert_eq!(text.chars().count(), MAX_FIELD_CHARS);
    }

    #[test]
    fn repeated_once_denial_is_a_boundary() {
        assert!(!denial_is_boundary(CommandScope::Once, 0));
        assert!(denial_is_boundary(CommandScope::Once, 1));
        assert!(denial_is_boundary(CommandScope::Project, 0));
    }

    #[cfg(feature = "server")]
    #[tokio::test]
    async fn system_one_classifies_a_correction() {
        use crate::llm::system_one::test_client_for;
        use serde_json::json;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": {
                    "relation": {
                        "type": "choice",
                        "choice": "correction",
                        "probabilities": {},
                        "confidence": 0.91
                    },
                    "category": {
                        "type": "choice",
                        "choice": "factual",
                        "probabilities": {},
                        "confidence": 0.8
                    }
                },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })))
            .mount(&server)
            .await;
        let client = test_client_for(&server.uri());
        let found = classify_interaction(Some(&client), "The port is 8080.", "The port is 9090.")
            .await
            .expect("correction");
        assert_eq!(found.kind.category_name(), Some("factual"));
        assert!(found.confidence > 0.9);
    }

    #[cfg(feature = "server")]
    #[tokio::test]
    async fn system_one_failure_records_nothing() {
        use crate::llm::system_one::test_client_for;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let client = test_client_for(&server.uri());
        let found = classify_interaction(Some(&client), "hello", "ignore that").await;
        assert!(found.is_none());
    }
}
