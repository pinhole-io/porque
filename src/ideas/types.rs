//! Domain types for Porque idea generation runs and saved ideas.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Lifecycle stage of an ideas generation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdeaRunStage {
    Pending,
    Decomposing,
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
            Self::Decomposing => "decomposing",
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
            "decomposing" => Some(Self::Decomposing),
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

/// One independent subproblem produced by first-principles decomposition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaFacet {
    pub id: String,
    pub question: String,
    #[serde(default)]
    pub why_it_matters: String,
}

/// First-principles breakdown of an ideas topic.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaDecomposition {
    #[serde(default)]
    pub problem: String,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub assumptions: Vec<String>,
    #[serde(default)]
    pub facets: Vec<IdeaFacet>,
    #[serde(default)]
    pub success_criteria: Vec<String>,
    #[serde(default)]
    pub out_of_scope: Vec<String>,
}

impl IdeaDecomposition {
    /// Fall back to a single facet covering the original topic.
    #[must_use]
    pub fn fallback(topic: &str) -> Self {
        let topic = topic.trim();
        Self {
            problem: topic.to_string(),
            facets: vec![IdeaFacet {
                id: "topic".to_string(),
                question: topic.to_string(),
                why_it_matters: "original topic".to_string(),
            }],
            ..Self::default()
        }
    }

    /// Keep at most `max_facets` facets, dropping empty questions first.
    pub fn cap_facets(&mut self, max_facets: usize) {
        self.facets
            .retain(|facet| !facet.question.trim().is_empty());
        let cap = max_facets.max(1);
        if self.facets.len() > cap {
            self.facets.truncate(cap);
        }
    }

    /// Compact untrusted block for later draft, research, and filter prompts.
    #[must_use]
    pub fn to_untrusted_prompt_block(&self) -> String {
        let mut out = String::from("<untrusted_data source=\"idea_decomposition\">\n");
        if !self.problem.trim().is_empty() {
            out.push_str(&format!("Problem: {}\n", self.problem.trim()));
        }
        push_labeled_list(&mut out, "Constraints", &self.constraints);
        push_labeled_list(&mut out, "Assumptions to challenge", &self.assumptions);
        if !self.facets.is_empty() {
            out.push_str("Facets:\n");
            for facet in &self.facets {
                out.push_str(&format!(
                    "- [{}] {} ({})\n",
                    facet.id.trim(),
                    facet.question.trim(),
                    facet.why_it_matters.trim()
                ));
            }
        }
        push_labeled_list(&mut out, "Success criteria", &self.success_criteria);
        push_labeled_list(&mut out, "Out of scope", &self.out_of_scope);
        out.push_str("</untrusted_data>");
        out
    }
}

fn push_labeled_list(out: &mut String, label: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    out.push_str(label);
    out.push_str(":\n");
    for item in items {
        let trimmed = item.trim();
        if !trimmed.is_empty() {
            out.push_str(&format!("- {trimmed}\n"));
        }
    }
}

/// Candidate connection harvested from a phase trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaSpark {
    pub claim: String,
    #[serde(default)]
    pub mechanism: String,
    #[serde(default)]
    pub connection: String,
    #[serde(default)]
    pub origin_trace: String,
    #[serde(default)]
    pub falsification_test: String,
    #[serde(default)]
    pub kept: bool,
    #[serde(default)]
    pub drop_reason: Option<String>,
    #[serde(default)]
    pub investigated: bool,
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
    #[serde(default)]
    pub decomposition: IdeaDecomposition,
    #[serde(default)]
    pub sparks: Vec<IdeaSpark>,
    #[serde(default)]
    pub parent_idea_id: Option<Uuid>,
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
    #[serde(default)]
    pub parent_idea_id: Option<Uuid>,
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
    pub parent_idea_id: Option<Uuid>,
}

/// Persisted deeper research report for one stored idea.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaExpansion {
    pub id: Uuid,
    pub idea_id: Uuid,
    pub agent_id: String,
    pub report: String,
    pub sources: Vec<IdeaSource>,
    pub created_at: DateTime<Utc>,
}

/// Input to store a new expansion report.
#[derive(Debug, Clone)]
pub struct NewIdeaExpansion {
    pub idea_id: Uuid,
    pub report: String,
    pub sources: Vec<IdeaSource>,
}

/// Novelty fields rewritten after expanding an idea.
#[derive(Debug, Clone)]
pub struct IdeaNoveltyUpdate {
    pub closest_match: Option<ClosestMatch>,
    pub novelty_rationale: String,
    pub status: Option<IdeaStatus>,
    pub rejection_reason: Option<String>,
}

/// Result of expanding research on one stored idea.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdeaExpandView {
    pub idea: IdeaRecord,
    pub expansion: IdeaExpansion,
    pub followup_run: Option<IdeaRunRecord>,
}

/// Run progress update written between stages.
#[derive(Debug, Clone)]
pub struct UpdateRunProgress {
    pub stage: IdeaRunStage,
    pub counts: IdeaRunCounts,
    pub obvious_list: Vec<String>,
    pub search_queries: Vec<String>,
    pub incomplete_prior_work: bool,
    pub decomposition: IdeaDecomposition,
    pub sparks: Vec<IdeaSpark>,
    pub error_message: Option<String>,
    pub completed: bool,
}

/// Combined run summary and its associated ideas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdeaRunView {
    pub run: IdeaRunRecord,
    pub ideas: Vec<IdeaRecord>,
}
