//! Typed user interaction signals and the implicit turn classifier.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::PorqueMemoryError;

mod interaction;

#[cfg(feature = "server")]
pub use interaction::classify_interaction;
pub use interaction::{clip_field, denial_is_boundary, ImplicitSignal};
use interaction::{payload_opt, payload_string};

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

#[cfg(test)]
mod tests;
