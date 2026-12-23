//! Domain types for Porque idea generation runs and saved ideas.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Lifecycle stage of an ideas generation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdeaRunStage {
    Pending,
    BlindDrafts,
    Research,
    MemoryDraft,
    Filtering,
    PriorWork,
    Testing,
    Selecting,
    Complete,
    Interrupted,
    Failed,
}

impl IdeaRunStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::BlindDrafts => "blind_drafts",
            Self::Research => "research",
            Self::MemoryDraft => "memory_draft",
            Self::Filtering => "filtering",
            Self::PriorWork => "prior_work",
            Self::Testing => "testing",
            Self::Selecting => "selecting",
            Self::Complete => "complete",
            Self::Interrupted => "interrupted",
            Self::Failed => "failed",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" => Some(Self::Pending),
            "blind_drafts" => Some(Self::BlindDrafts),
            "research" => Some(Self::Research),
            "memory_draft" => Some(Self::MemoryDraft),
            "filtering" => Some(Self::Filtering),
            "prior_work" => Some(Self::PriorWork),
            "testing" => Some(Self::Testing),
            "selecting" => Some(Self::Selecting),
            "complete" => Some(Self::Complete),
            "interrupted" => Some(Self::Interrupted),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Interrupted | Self::Failed)
    }
}

/// Persisted disposition of one candidate or final idea.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdeaStatus {
    Selected,
    Rejected,
    NotFullyChecked,
    Confirmed,
    Dismissed,
    Failed,
}

impl IdeaStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::Rejected => "rejected",
            Self::NotFullyChecked => "not_fully_checked",
            Self::Confirmed => "confirmed",
            Self::Dismissed => "dismissed",
            Self::Failed => "failed",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "selected" => Some(Self::Selected),
            "rejected" => Some(Self::Rejected),
            "not_fully_checked" => Some(Self::NotFullyChecked),
            "confirmed" => Some(Self::Confirmed),
            "dismissed" => Some(Self::Dismissed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Automated or manual test status attached to an idea.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdeaTestStatus {
    NotRun,
    PassedAutomaticTest,
    FailedAutomaticTest,
    UserTestProvided,
    SandboxUnavailable,
}

impl IdeaTestStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::PassedAutomaticTest => "passed_automatic_test",
            Self::FailedAutomaticTest => "failed_automatic_test",
            Self::UserTestProvided => "user_test_provided",
            Self::SandboxUnavailable => "sandbox_unavailable",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotRun => "not run",
            Self::PassedAutomaticTest => "passed automatic test",
            Self::FailedAutomaticTest => "failed automatic test",
            Self::UserTestProvided => "test provided for user",
            Self::SandboxUnavailable => "sandbox unavailable",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "not_run" => Some(Self::NotRun),
            "passed_automatic_test" => Some(Self::PassedAutomaticTest),
            "failed_automatic_test" => Some(Self::FailedAutomaticTest),
            "user_test_provided" => Some(Self::UserTestProvided),
            "sandbox_unavailable" => Some(Self::SandboxUnavailable),
            _ => None,
        }
    }
}

/// User-reported outcome on a saved idea.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdeaUserOutcome {
    Confirmed,
    Dismissed,
    TestedOk,
    TestedFailed,
}

impl IdeaUserOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::Dismissed => "dismissed",
            Self::TestedOk => "tested_ok",
            Self::TestedFailed => "tested_failed",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "confirmed" => Some(Self::Confirmed),
            "dismissed" => Some(Self::Dismissed),
            "tested_ok" => Some(Self::TestedOk),
            "tested_failed" => Some(Self::TestedFailed),
            _ => None,
        }
    }
}

/// Grounded source found during research or prior-work checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaSource {
    pub title: String,
    pub url: String,
    pub source: String,
}

/// Closest existing work found during prior-work verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClosestMatch {
    pub title: String,
    pub url: String,
    pub source: String,
    pub semantic_score: f32,
    pub difference: Option<String>,
}

/// Aggregate work counts tracked for a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaRunCounts {
    pub rounds_completed: u32,
    pub model_calls: u32,
    pub drafts_generated: u32,
    pub filtered_out: u32,
    pub prior_work_rejected: u32,
    pub tests_run: u32,
}

/// Persisted `idea_runs` row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdeaRunRecord {
    pub id: Uuid,
    pub agent_id: String,
    pub topic: String,
    pub stage: IdeaRunStage,
    pub counts: IdeaRunCounts,
    pub obvious_list: Vec<String>,
    pub search_queries: Vec<String>,
    pub incomplete_prior_work: bool,
    pub error_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub completed_at: Option<DateTime<Utc>>,
}

/// Persisted `ideas` row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdeaRecord {
    pub id: Uuid,
    pub run_id: Uuid,
    pub agent_id: String,
    pub claim: String,
    pub mechanism: String,
    pub is_wild: bool,
    pub is_code: bool,
    pub novelty_rationale: String,
    pub sources: Vec<IdeaSource>,
    pub closest_match: Option<ClosestMatch>,
    pub status: IdeaStatus,
    pub rejection_reason: Option<String>,
    pub test_status: IdeaTestStatus,
    pub evidence: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub embedding: Vec<f32>,
    pub user_outcome: Option<IdeaUserOutcome>,
    pub outcome_note: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Input to create a new idea record inside a run.
#[derive(Debug, Clone)]
pub struct NewIdeaRecord {
    pub run_id: Uuid,
    pub claim: String,
    pub mechanism: String,
    pub is_wild: bool,
    pub is_code: bool,
    pub novelty_rationale: String,
    pub sources: Vec<IdeaSource>,
    pub closest_match: Option<ClosestMatch>,
    pub status: IdeaStatus,
    pub rejection_reason: Option<String>,
    pub test_status: IdeaTestStatus,
    pub evidence: String,
    pub embedding: Vec<f32>,
}

/// Run progress update written between stages.
#[derive(Debug, Clone)]
pub struct UpdateRunProgress {
    pub stage: IdeaRunStage,
    pub counts: IdeaRunCounts,
    pub obvious_list: Vec<String>,
    pub search_queries: Vec<String>,
    pub incomplete_prior_work: bool,
    pub error_message: Option<String>,
    pub completed: bool,
}

/// Combined run summary and its associated ideas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdeaRunView {
    pub run: IdeaRunRecord,
    pub ideas: Vec<IdeaRecord>,
}
