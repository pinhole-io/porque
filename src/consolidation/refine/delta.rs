//! Structured harness refinement delta produced by the Refiner LLM.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Domain tag for harness lesson memories written by refine apply.
pub const HARNESS_DOMAIN: &str = "harness";

/// Preference group in `applies_when` for refine-produced patterns.
pub const HARNESS_PREFERENCE_GROUP: &str = "harness_refine";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum HarnessOp {
    UpsertLesson {
        id: Option<String>,
        text: String,
        #[serde(default)]
        evidence_turn_ids: Vec<Uuid>,
        #[serde(default = "default_confidence")]
        confidence: f32,
        #[serde(default = "default_importance")]
        importance: f32,
    },
    DeleteLesson {
        id: String,
    },
    CreateSkill {
        id: String,
        name: Option<String>,
        description: Option<String>,
        body: String,
    },
    UpdateSkill {
        id: String,
        name: Option<String>,
        description: Option<String>,
        body: Option<String>,
    },
    CreateRule {
        id: String,
        category: Option<String>,
        description: Option<String>,
        #[serde(default)]
        always_apply: bool,
        #[serde(default)]
        paths: Vec<String>,
        body: String,
    },
    UpdateRule {
        id: String,
        category: Option<String>,
        description: Option<String>,
        always_apply: Option<bool>,
        paths: Option<Vec<String>>,
        body: Option<String>,
    },
    UpsertPlaybook {
        name: String,
        when_to_use: String,
        prompt_template: String,
    },
    DeletePlaybook {
        name: String,
    },
    ProfileNote {
        note: String,
    },
}

fn default_confidence() -> f32 {
    0.7
}

fn default_importance() -> f32 {
    0.65
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct HarnessDelta {
    #[serde(default)]
    pub rationale: String,
    #[serde(default)]
    pub failure_signatures: Vec<String>,
    #[serde(default)]
    pub ops: Vec<HarnessOp>,
}

impl HarnessDelta {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.ops.len() > 24 {
            return Err(format!(
                "too many ops ({}); max 24 per refine",
                self.ops.len()
            ));
        }
        for (i, op) in self.ops.iter().enumerate() {
            match op {
                HarnessOp::UpsertLesson { text, .. } => {
                    if text.trim().is_empty() {
                        return Err(format!("ops[{i}]: lesson text is empty"));
                    }
                    if text.chars().count() > 2_000 {
                        return Err(format!("ops[{i}]: lesson text exceeds 2000 chars"));
                    }
                }
                HarnessOp::DeleteLesson { id } => {
                    if id.trim().is_empty() {
                        return Err(format!("ops[{i}]: delete lesson id is empty"));
                    }
                }
                HarnessOp::CreateSkill { id, body, .. }
                | HarnessOp::UpdateSkill {
                    id,
                    body: Some(body),
                    ..
                } => {
                    validate_slug(id, i, "skill")?;
                    if body.trim().is_empty() {
                        return Err(format!("ops[{i}]: skill body is empty"));
                    }
                }
                HarnessOp::UpdateSkill { id, body: None, .. } => {
                    validate_slug(id, i, "skill")?;
                }
                HarnessOp::CreateRule { id, body, .. } => {
                    validate_slug(id, i, "rule")?;
                    if body.trim().is_empty() {
                        return Err(format!("ops[{i}]: rule body is empty"));
                    }
                }
                HarnessOp::UpdateRule { id, .. } => {
                    validate_slug(id, i, "rule")?;
                }
                HarnessOp::UpsertPlaybook {
                    name,
                    when_to_use,
                    prompt_template,
                } => {
                    if name.trim().is_empty() {
                        return Err(format!("ops[{i}]: playbook name is empty"));
                    }
                    if when_to_use.trim().is_empty() || prompt_template.trim().is_empty() {
                        return Err(format!("ops[{i}]: playbook fields incomplete"));
                    }
                }
                HarnessOp::DeletePlaybook { name } => {
                    if name.trim().is_empty() {
                        return Err(format!("ops[{i}]: playbook name is empty"));
                    }
                }
                HarnessOp::ProfileNote { note } => {
                    if note.trim().is_empty() {
                        return Err(format!("ops[{i}]: profile note is empty"));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if !self.rationale.trim().is_empty() {
            lines.push(format!("Rationale: {}", self.rationale.trim()));
        }
        for sig in &self.failure_signatures {
            lines.push(format!("Failure: {sig}"));
        }
        for op in &self.ops {
            lines.push(format!("- {}", op_label(op)));
        }
        if lines.is_empty() {
            lines.push("No harness changes proposed.".into());
        }
        lines
    }
}

fn validate_slug(id: &str, i: usize, kind: &str) -> Result<(), String> {
    let ok = !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
    if !ok {
        return Err(format!(
            "ops[{i}]: invalid {kind} id `{id}` (use lowercase a-z, 0-9, -)"
        ));
    }
    Ok(())
}

fn op_label(op: &HarnessOp) -> String {
    match op {
        HarnessOp::UpsertLesson { id, text, .. } => {
            let preview: String = text.chars().take(72).collect();
            match id {
                Some(id) => format!("upsert lesson `{id}`: {preview}"),
                None => format!("upsert lesson: {preview}"),
            }
        }
        HarnessOp::DeleteLesson { id } => format!("delete lesson `{id}`"),
        HarnessOp::CreateSkill { id, .. } => format!("create skill `{id}`"),
        HarnessOp::UpdateSkill { id, .. } => format!("update skill `{id}`"),
        HarnessOp::CreateRule { id, .. } => format!("create rule `{id}`"),
        HarnessOp::UpdateRule { id, .. } => format!("update rule `{id}`"),
        HarnessOp::UpsertPlaybook { name, .. } => format!("upsert playbook `{name}`"),
        HarnessOp::DeletePlaybook { name } => format!("delete playbook `{name}`"),
        HarnessOp::ProfileNote { note } => {
            let preview: String = note.chars().take(72).collect();
            format!("profile note: {preview}")
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineProposal {
    pub id: Uuid,
    pub session_id: Uuid,
    pub status: String,
    pub delta: HarnessDelta,
    pub trajectory_summary: String,
    pub window_turn_ids: Vec<Uuid>,
    pub created_at: DateTime<Utc>,
    pub applied_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineStatus {
    pub session_id: Uuid,
    pub pending_proposal: Option<RefineProposal>,
    pub last_snapshot_id: Option<Uuid>,
    pub last_snapshot_at: Option<DateTime<Utc>>,
    pub harness_lesson_count: i64,
    pub harness_playbook_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineApplyResult {
    pub proposal_id: Uuid,
    pub snapshot_id: Uuid,
    pub memory_ids: Vec<Uuid>,
    pub artifact_ids: Vec<Uuid>,
    pub profile_version_after: Option<i32>,
    /// Disk-facing ops Harn should apply after Porque commit (skills/rules/playbooks).
    pub disk_ops: Vec<HarnessOp>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_delta_is_empty() {
        assert!(HarnessDelta::default().is_empty());
    }

    #[test]
    fn validates_lesson_and_skill() {
        let delta = HarnessDelta {
            rationale: "loops".into(),
            failure_signatures: vec!["repeated failed shell".into()],
            ops: vec![
                HarnessOp::UpsertLesson {
                    id: Some("prefer-cargo-test".into()),
                    text: "Prefer cargo test -p crate over workspace-wide tests.".into(),
                    evidence_turn_ids: vec![],
                    confidence: 0.8,
                    importance: 0.7,
                },
                HarnessOp::CreateSkill {
                    id: "crate-test".into(),
                    name: Some("Crate test".into()),
                    description: Some("Run focused crate tests".into()),
                    body: "Use cargo test -p <crate>.".into(),
                },
            ],
        };
        assert!(delta.validate().is_ok());
        assert!(delta.summary_lines().len() >= 3);
    }

    #[test]
    fn rejects_bad_skill_id() {
        let delta = HarnessDelta {
            ops: vec![HarnessOp::CreateSkill {
                id: "Bad_ID".into(),
                name: None,
                description: None,
                body: "x".into(),
            }],
            ..Default::default()
        };
        assert!(delta.validate().is_err());
    }
}
