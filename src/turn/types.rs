//! Turn/session domain types.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConversationMode {
    Exploration,
    Execution,
    Decision,
    Urgent,
    Voice,
}

impl ConversationMode {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Exploration => "exploration",
            Self::Execution => "execution",
            Self::Decision => "decision",
            Self::Urgent => "urgent",
            Self::Voice => "voice",
        }
    }

    /// Parse a System One choice or stored mode string.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "exploration" => Some(Self::Exploration),
            "execution" => Some(Self::Execution),
            "decision" => Some(Self::Decision),
            "urgent" => Some(Self::Urgent),
            "voice" => Some(Self::Voice),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeResult {
    pub mode: ConversationMode,
    pub confidence: f64,
    pub features: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: Uuid,
    pub agent_id: String,
    pub created_at: DateTime<Utc>,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    pub id: Uuid,
    pub agent_id: String,
    pub session_id: Uuid,
    pub turn_number: i32,
    pub input: String,
    pub modality: String,
    pub mode: String,
    pub mode_confidence: f64,
    pub system_prompt_hash: String,
    pub retrieval_query_id: Uuid,
    pub response: Option<String>,
    pub restructuring_state: serde_json::Value,
    pub profile_version: Option<i32>,
    pub context_snapshot: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnResponse {
    pub turn_id: Uuid,
    pub session_id: Uuid,
    pub turn_number: i32,
    pub mode: ConversationMode,
    pub mode_confidence: f64,
    pub response: String,
    pub retrieval_query_id: Uuid,
    pub profile_version: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackRecord {
    pub id: Uuid,
    pub session_id: Uuid,
    pub turn_id: Option<Uuid>,
    pub source: String,
    pub target: String,
    pub signal: String,
    pub category: Option<String>,
    pub detected_by: String,
    pub confidence: f64,
    pub severity: f64,
    pub domain: Option<String>,
    pub payload: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateTurnRequest {
    pub input: String,
    #[serde(default = "default_modality")]
    pub modality: String,
    #[serde(default)]
    pub explicit_instruction: Option<String>,
    #[serde(default)]
    pub active_goal_ids: Vec<Uuid>,
    #[serde(default)]
    pub active_projects: Vec<String>,
}

fn default_modality() -> String {
    "text".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitFeedbackRequest {
    pub source: String,
    pub target: String,
    pub signal: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    pub domain: Option<String>,
    #[serde(default)]
    pub payload: serde_json::Value,
}

fn default_confidence() -> f64 {
    0.8
}
