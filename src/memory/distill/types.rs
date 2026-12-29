use super::fact::{
    default_confidence, default_fact_confidence, default_fact_importance, default_importance,
    default_pattern_confidence, default_pattern_importance,
};
use super::*;

#[derive(Debug, Deserialize)]
pub(super) struct RawTurnDistillation {
    pub(super) summary: String,
    #[serde(default = "default_importance")]
    pub(super) importance: f32,
    #[serde(default = "default_confidence")]
    pub(super) confidence: f32,
    pub(super) domain: Option<String>,
    #[serde(default)]
    pub(super) facts: Vec<RawDistilledFact>,
    #[serde(default)]
    pub(super) patterns: Vec<RawDistilledPattern>,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawDistilledFact {
    pub(super) content: String,
    pub(super) summary: Option<String>,
    pub(super) domain: Option<String>,
    #[serde(default = "default_fact_confidence")]
    pub(super) confidence: f32,
    #[serde(default = "default_fact_importance")]
    pub(super) importance: f32,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawDistilledPattern {
    pub(super) content: String,
    pub(super) summary: Option<String>,
    pub(super) domain: Option<String>,
    #[serde(default = "default_pattern_confidence")]
    pub(super) confidence: f32,
    #[serde(default = "default_pattern_importance")]
    pub(super) importance: f32,
    #[serde(default)]
    pub(super) applies_when: RawAppliesWhen,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawAppliesWhen {
    #[serde(default)]
    pub(super) modes: Vec<String>,
    #[serde(default)]
    pub(super) topic_keywords: Vec<String>,
    #[serde(default)]
    pub(super) project_ids: Vec<String>,
    #[serde(default)]
    pub(super) domains: Vec<String>,
    pub(super) preference_group: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawWindowPatterns {
    #[serde(default)]
    pub(super) patterns: Vec<RawDistilledPattern>,
}
