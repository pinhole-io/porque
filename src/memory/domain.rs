//! Domain types for the memory layer (facts, interactions, patterns, profiles, goals,
//! retrieval queries, contradiction state).

use std::collections::HashSet;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Memory taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryType {
    Fact,
    Interaction,
    Pattern,
    /// Durable codex/design or reference material surfaced like facts after facts in budget.
    Artifact,
}

impl MemoryType {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryType::Fact => "fact",
            MemoryType::Interaction => "interaction",
            MemoryType::Pattern => "pattern",
            MemoryType::Artifact => "artifact",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fact" => Some(MemoryType::Fact),
            "interaction" => Some(MemoryType::Interaction),
            "pattern" => Some(MemoryType::Pattern),
            "artifact" => Some(MemoryType::Artifact),
            _ => None,
        }
    }
}

/// Persistence / learning state per SDD-like lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryState {
    Stable,
    Contested,
    Restructuring,
}

impl MemoryState {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryState::Stable => "stable",
            MemoryState::Contested => "contested",
            MemoryState::Restructuring => "restructuring",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "stable" => Some(MemoryState::Stable),
            "contested" => Some(MemoryState::Contested),
            "restructuring" => Some(MemoryState::Restructuring),
            _ => None,
        }
    }
}

/// Graph edge between memories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryEdgeType {
    RelatesTo,
    Contradicts,
    Supports,
    Supersedes,
}

impl MemoryEdgeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryEdgeType::RelatesTo => "relates_to",
            MemoryEdgeType::Contradicts => "contradicts",
            MemoryEdgeType::Supports => "supports",
            MemoryEdgeType::Supersedes => "supersedes",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "relates_to" => Some(MemoryEdgeType::RelatesTo),
            "contradicts" => Some(MemoryEdgeType::Contradicts),
            "supports" => Some(MemoryEdgeType::Supports),
            "supersedes" => Some(MemoryEdgeType::Supersedes),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEdge {
    pub from_id: Uuid,
    pub to_id: Uuid,
    pub edge_type: MemoryEdgeType,
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

/// Context condition attached to conditional preferences / patterns (`applies_when`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ContextCondition {
    #[serde(default)]
    pub modes: Vec<String>,
    #[serde(default)]
    pub topic_keywords: Vec<String>,
    #[serde(default)]
    pub project_ids: Vec<String>,
    #[serde(default)]
    pub domains: Vec<String>,
    /// Optional grouping key for pattern conflict clustering.
    #[serde(default)]
    pub preference_group: Option<String>,
}

impl ContextCondition {
    /// Returns a heuristic score [0..1].
    pub fn match_score(&self, q: &RetrievalQuery) -> f32 {
        let mut hit = 0u32;
        let mut denom = 0u32;

        if !self.modes.is_empty() {
            denom += 1;
            if let Some(m) = &q.mode {
                if self.modes.iter().any(|x| eq_ci(x, m)) {
                    hit += 1;
                }
            }
        }

        if !self.project_ids.is_empty() {
            denom += 1;
            let q_projects: HashSet<&str> = q.active_projects.iter().map(|p| p.as_str()).collect();
            let any = self
                .project_ids
                .iter()
                .any(|p| q_projects.contains(p.as_str()));
            if any {
                hit += 1;
            }
        }

        if !self.domains.is_empty() {
            denom += 1;
            let qd = q.topic_domain.as_deref();
            let ok = match qd {
                Some(d) => self.domains.iter().any(|x| eq_ci(x, d)),
                None => false,
            };
            if ok {
                hit += 1;
            }
        }

        if !self.topic_keywords.is_empty() {
            denom += 1;
            let mut buf = q.embedding_source_text.clone();
            if let Some(ins) = &q.explicit_instruction {
                buf.push(' ');
                buf.push_str(ins);
            }
            let low = buf.to_ascii_lowercase();
            let kw_hit = self
                .topic_keywords
                .iter()
                .any(|kw| low.contains(&kw.to_ascii_lowercase()));
            if kw_hit {
                hit += 1;
            }
        }

        if denom == 0 {
            return 1.0;
        }
        (hit as f32) / (denom as f32)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: Uuid,
    pub content: String,
    pub summary: Option<String>,
    pub memory_type: MemoryType,
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    pub confidence: f32,
    pub importance: f32,
    pub applies_when: Option<ContextCondition>,
    pub projects: Vec<String>,
    pub domain: Option<String>,
    pub supersedes_id: Option<Uuid>,
    pub source_turn_id: Option<Uuid>,
    pub retrieval_count: i32,
    pub last_reinforced: Option<DateTime<Utc>>,
    pub state: MemoryState,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl MemoryRecord {
    pub fn active_at(&self, anchor: DateTime<Utc>) -> bool {
        if self.valid_from > anchor {
            return false;
        }
        match self.valid_until {
            Some(u) => anchor < u,
            None => true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalRecord {
    pub id: Uuid,
    pub statement: String,
    pub goal_type: String,
    pub status: String,
    pub confidence: f32,
    pub derived_from: Vec<Uuid>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserProfileVersion {
    pub id: Uuid,
    pub version: i32,
    pub profile_data: serde_json::Value,
    pub derived_from: Vec<Uuid>,
    pub created_at: DateTime<Utc>,
    pub supersedes_id: Option<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionRecord {
    pub id: Uuid,
    pub memory_a_id: Uuid,
    pub memory_b_id: Uuid,
    pub domain: String,
    pub state: String,
    pub resolution: Option<String>,
    pub detected_at: DateTime<Utc>,
    pub resolved_at: Option<DateTime<Utc>>,
}

/// Query passed into retrieval: mode, embedding text, temporal anchor, etc.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalQuery {
    /// Embedding vector aligned with configured Qdrant collection size when vector search enabled.
    pub query_vector: Vec<f32>,
    /// Combined text used for lexical overlap with `topic_keywords`.
    #[serde(default)]
    pub embedding_source_text: String,
    pub temporal_anchor: DateTime<Utc>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub topic_domain: Option<String>,
    #[serde(default)]
    pub active_projects: Vec<String>,
    #[serde(default)]
    pub active_goal_ids: Vec<Uuid>,
    /// Explicit preference like "give me the short version" — wins over conflicting patterns when set.
    #[serde(default)]
    pub explicit_instruction: Option<String>,
    /// Minimum score delta to pick a winner between conflicting patterns.
    #[serde(default = "default_confidence_delta")]
    pub pattern_conflict_delta_threshold: f32,
}

fn default_confidence_delta() -> f32 {
    0.08
}

/// Scored candidate after filtering and semantic + heuristic scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredMemory {
    pub memory: MemoryRecord,
    pub similarity: f32,
    #[serde(default)]
    pub relevance: f32,
}

impl ScoredMemory {
    pub fn combined_rank_key(&self) -> (u8, f32, f32, i64) {
        let prio = bucket_priority(&self.memory.memory_type);
        let ts = self.memory.updated_at.timestamp();
        (prio, self.relevance, self.similarity, ts)
    }
}

pub fn bucket_priority(t: &MemoryType) -> u8 {
    match t {
        MemoryType::Pattern => 0,
        MemoryType::Interaction => 1,
        MemoryType::Fact => 2,
        MemoryType::Artifact => 3,
    }
}

/// Preserve `active_goal_ids` ordering for downstream prompt assembly; unknown ids sort last.
pub fn sort_goals_by_query_order(mut goals: Vec<GoalRecord>, order: &[Uuid]) -> Vec<GoalRecord> {
    use std::collections::HashMap;
    let pos: HashMap<Uuid, usize> = order.iter().enumerate().map(|(i, u)| (*u, i)).collect();
    goals.sort_by_key(|g| pos.get(&g.id).copied().unwrap_or(usize::MAX));
    goals
}

/// Outcomes for pathway reinforcement (`reinforcement.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathwayOutcome {
    Retrieved,
    RetrievedCorrected,
    /// The user did not use the retrieved memory (ignore or cancel).
    RetrievedUnused,
    Ignored,
    MissedButNeeded,
}

/// Log entry persisted for debugging retrieval quality (before or after filter).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalLogEntry {
    pub retrieval_query_id: Uuid,
    pub session_id: Option<Uuid>,
    pub memory_id: Option<Uuid>,
    pub action: String,
    pub scores_json: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryIndexOutboxRow {
    pub id: i64,
    pub memory_id: Uuid,
    pub op: String,
    #[serde(default)]
    pub payload: serde_json::Value,
}

fn eq_ci(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}
