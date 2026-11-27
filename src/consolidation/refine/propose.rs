//! Gather trajectory and propose a HarnessDelta via LLM.

use std::sync::Arc;

use chrono::Utc;
use serde::Deserialize;
use serde_json::Value;
use sqlx::PgPool;
use uuid::Uuid;

use crate::llm::LlmClient;
use crate::scope::AgentScope;
use crate::storage::TurnStore;
use crate::turn::types::TurnRecord;
use crate::PorqueError;

use super::delta::{HarnessDelta, RefineProposal};

pub const DEFAULT_REFINE_WINDOW: i64 = 32;
pub const MAX_REFINE_WINDOW: i64 = 80;

const REFINER_SYSTEM: &str = r#"You are the Continual Harness Refiner for a coding agent.
Review the recent trajectory for failure signatures (loops, repeated tool failures, stalled goals,
wrong skills, brittle shell usage). Propose SMALL evidence-backed updates to supplemental harness
state only. Never rewrite the immutable base persona or system prompt.

Return ONLY JSON matching this schema (no markdown fences):
{
  "rationale": "short why",
  "failure_signatures": ["..."],
  "ops": [
    {"upsert_lesson": {"id": "optional-slug", "text": "...", "evidence_turn_ids": [], "confidence": 0.7, "importance": 0.65}},
    {"delete_lesson": {"id": "slug"}},
    {"create_skill": {"id": "kebab-id", "name": "...", "description": "...", "body": "..."}},
    {"update_skill": {"id": "kebab-id", "name": null, "description": null, "body": "..."}},
    {"create_rule": {"id": "kebab-id", "category": "general", "description": "...", "always_apply": false, "paths": [], "body": "..."}},
    {"update_rule": {"id": "kebab-id", "category": null, "description": null, "always_apply": null, "paths": null, "body": "..."}},
    {"upsert_playbook": {"name": "scout", "when_to_use": "...", "prompt_template": "..."}},
    {"delete_playbook": {"name": "scout"}},
    {"profile_note": {"note": "stable user preference learned from trajectory"}}
  ]
}

Rules:
- Prefer 1–6 ops. Empty ops is fine if nothing evidence-backed.
- Lessons are short operating patterns for this workspace/session.
- Skills/rules/playbooks are recommendations; keep bodies concise.
- Use lowercase kebab-case ids.
- Cite evidence_turn_ids when available from the trajectory."#;

pub fn clamp_window(window: Option<i64>) -> i64 {
    window
        .unwrap_or(DEFAULT_REFINE_WINDOW)
        .clamp(4, MAX_REFINE_WINDOW)
}

pub fn format_trajectory(turns: &[TurnRecord]) -> String {
    let mut out = String::from("## Trajectory window\n\n");
    for t in turns {
        out.push_str(&format!(
            "### turn `{}` (#{})\n**User:** {}\n",
            t.id,
            t.turn_number,
            truncate(t.input.trim(), 1_200)
        ));
        if let Some(resp) = &t.response {
            out.push_str(&format!(
                "**Assistant:** {}\n",
                truncate(resp.trim(), 1_200)
            ));
        } else {
            out.push_str("**Assistant:** _(no response)_\n");
        }
        out.push('\n');
    }
    out
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    format!(
        "{}…",
        s.chars().take(max.saturating_sub(1)).collect::<String>()
    )
}

/// Parse model JSON into [`HarnessDelta`], accepting internally-tagged or externally-tagged ops.
pub fn parse_delta_json(raw: &str) -> Result<HarnessDelta, PorqueError> {
    let trimmed = raw.trim();
    let slice = if let Some(start) = trimmed.find('{') {
        let end = trimmed.rfind('}').unwrap_or(trimmed.len() - 1);
        &trimmed[start..=end]
    } else {
        trimmed
    };

    let value: Value =
        serde_json::from_str(slice).map_err(|e| PorqueError::Llm(format!("refine JSON: {e}")))?;

    let rationale = value
        .get("rationale")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let failure_signatures = value
        .get("failure_signatures")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut ops = Vec::new();
    if let Some(arr) = value.get("ops").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(op) = parse_op(item) {
                ops.push(op);
            }
        }
    }

    let delta = HarnessDelta {
        rationale,
        failure_signatures,
        ops,
    };
    delta
        .validate()
        .map_err(|e| PorqueError::Llm(format!("refine delta invalid: {e}")))?;
    Ok(delta)
}

fn parse_op(item: &Value) -> Option<super::delta::HarnessOp> {
    use super::delta::HarnessOp;

    if let Some(obj) = item.as_object() {
        if obj.len() == 1 {
            let (key, body) = obj.iter().next()?;
            return match key.as_str() {
                "upsert_lesson" => {
                    serde_json::from_value(body.clone())
                        .ok()
                        .map(|v: UpsertLessonBody| HarnessOp::UpsertLesson {
                            id: v.id,
                            text: v.text,
                            evidence_turn_ids: v.evidence_turn_ids,
                            confidence: v.confidence.unwrap_or(0.7),
                            importance: v.importance.unwrap_or(0.65),
                        })
                }
                "delete_lesson" => body
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|id| HarnessOp::DeleteLesson { id: id.into() }),
                "create_skill" => serde_json::from_value(body.clone())
                    .ok()
                    .map(|v: SkillBody| HarnessOp::CreateSkill {
                        id: v.id,
                        name: v.name,
                        description: v.description,
                        body: v.body.unwrap_or_default(),
                    }),
                "update_skill" => serde_json::from_value(body.clone())
                    .ok()
                    .map(|v: SkillBody| HarnessOp::UpdateSkill {
                        id: v.id,
                        name: v.name,
                        description: v.description,
                        body: v.body,
                    }),
                "create_rule" => serde_json::from_value(body.clone())
                    .ok()
                    .map(|v: RuleBody| HarnessOp::CreateRule {
                        id: v.id,
                        category: v.category,
                        description: v.description,
                        always_apply: v.always_apply.unwrap_or(false),
                        paths: v.paths.unwrap_or_default(),
                        body: v.body.unwrap_or_default(),
                    }),
                "update_rule" => serde_json::from_value(body.clone())
                    .ok()
                    .map(|v: RuleBody| HarnessOp::UpdateRule {
                        id: v.id,
                        category: v.category,
                        description: v.description,
                        always_apply: v.always_apply,
                        paths: v.paths,
                        body: v.body,
                    }),
                "upsert_playbook" => {
                    serde_json::from_value(body.clone())
                        .ok()
                        .map(|v: PlaybookBody| HarnessOp::UpsertPlaybook {
                            name: v.name,
                            when_to_use: v.when_to_use,
                            prompt_template: v.prompt_template,
                        })
                }
                "delete_playbook" => body
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|name| HarnessOp::DeletePlaybook { name: name.into() }),
                "profile_note" => body
                    .get("note")
                    .and_then(|v| v.as_str())
                    .map(|note| HarnessOp::ProfileNote { note: note.into() }),
                _ => None,
            };
        }
    }
    None
}

#[derive(Deserialize)]
struct UpsertLessonBody {
    id: Option<String>,
    text: String,
    #[serde(default)]
    evidence_turn_ids: Vec<Uuid>,
    confidence: Option<f32>,
    importance: Option<f32>,
}

#[derive(Deserialize)]
struct SkillBody {
    id: String,
    name: Option<String>,
    description: Option<String>,
    body: Option<String>,
}

#[derive(Deserialize)]
struct RuleBody {
    id: String,
    category: Option<String>,
    description: Option<String>,
    always_apply: Option<bool>,
    paths: Option<Vec<String>>,
    body: Option<String>,
}

#[derive(Deserialize)]
struct PlaybookBody {
    name: String,
    when_to_use: String,
    prompt_template: String,
}

pub async fn load_window(
    turn_store: &dyn TurnStore,
    scope: &AgentScope,
    session_id: Uuid,
    window: i64,
) -> Result<Vec<TurnRecord>, PorqueError> {
    let mut turns = turn_store
        .list_recent_turns(scope, session_id, window)
        .await
        .map_err(super::mem_err)?;
    turns.reverse(); // oldest -> newest
    Ok(turns)
}

pub async fn propose(
    pool: &PgPool,
    turn_store: Arc<dyn TurnStore>,
    llm: &LlmClient,
    scope: &AgentScope,
    session_id: Uuid,
    window: Option<i64>,
) -> Result<RefineProposal, PorqueError> {
    let window = clamp_window(window);
    let turns = load_window(turn_store.as_ref(), scope, session_id, window).await?;
    if turns.is_empty() {
        return Err(PorqueError::Llm(
            "no turns available to refine; complete at least one turn first".into(),
        ));
    }

    let trajectory = format_trajectory(&turns);
    let turn_ids: Vec<Uuid> = turns.iter().map(|t| t.id).collect();
    let outcome = llm.complete_turn(REFINER_SYSTEM, &[], &trajectory).await?;
    let content = outcome.content.as_deref().unwrap_or("");
    let delta = parse_delta_json(content)?;

    // Supersede prior pending proposals for this session.
    sqlx::query(
        "UPDATE harness_refine_proposals
         SET status = 'superseded'
         WHERE session_id = $1 AND status = 'pending'",
    )
    .bind(session_id)
    .execute(pool)
    .await
    .map_err(super::mem_err)?;

    let id = Uuid::new_v4();
    let summary = delta.summary_lines().join("\n");
    let delta_json = serde_json::to_value(&delta).map_err(|e| PorqueError::Memory(e.into()))?;
    sqlx::query(
        "INSERT INTO harness_refine_proposals
         (id, session_id, status, delta, trajectory_summary, window_turn_ids)
         VALUES ($1,$2,'pending',$3,$4,$5)",
    )
    .bind(id)
    .bind(session_id)
    .bind(&delta_json)
    .bind(&summary)
    .bind(&turn_ids)
    .execute(pool)
    .await
    .map_err(super::mem_err)?;

    Ok(RefineProposal {
        id,
        session_id,
        status: "pending".into(),
        delta,
        trajectory_summary: summary,
        window_turn_ids: turn_ids,
        created_at: Utc::now(),
        applied_at: None,
    })
}

pub async fn get_proposal(
    pool: &PgPool,
    scope: &AgentScope,
    proposal_id: Uuid,
) -> Result<RefineProposal, PorqueError> {
    #[derive(sqlx::FromRow)]
    struct Row {
        id: Uuid,
        session_id: Uuid,
        status: String,
        delta: Value,
        trajectory_summary: String,
        window_turn_ids: Vec<Uuid>,
        created_at: chrono::DateTime<Utc>,
        applied_at: Option<chrono::DateTime<Utc>>,
    }
    let agent_key = scope.as_db_key();
    let row: Row = sqlx::query_as(
        "SELECT p.id, p.session_id, p.status, p.delta, p.trajectory_summary,
                p.window_turn_ids, p.created_at, p.applied_at
         FROM harness_refine_proposals p
         JOIN sessions s ON s.id = p.session_id
         WHERE p.id = $1 AND s.agent_id = $2",
    )
    .bind(proposal_id)
    .bind(agent_key.as_ref())
    .fetch_optional(pool)
    .await
    .map_err(super::mem_err)?
    .ok_or_else(|| {
        PorqueError::Memory(crate::PorqueMemoryError::NotFound(format!(
            "refine proposal {proposal_id}"
        )))
    })?;

    let delta: HarnessDelta =
        serde_json::from_value(row.delta).map_err(|e| PorqueError::Llm(e.to_string()))?;
    Ok(RefineProposal {
        id: row.id,
        session_id: row.session_id,
        status: row.status,
        delta,
        trajectory_summary: row.trajectory_summary,
        window_turn_ids: row.window_turn_ids,
        created_at: row.created_at,
        applied_at: row.applied_at,
    })
}

pub async fn latest_pending(
    pool: &PgPool,
    scope: &AgentScope,
    session_id: Uuid,
) -> Result<Option<RefineProposal>, PorqueError> {
    let agent_key = scope.as_db_key();
    let id: Option<(Uuid,)> = sqlx::query_as(
        "SELECT p.id FROM harness_refine_proposals p
         JOIN sessions s ON s.id = p.session_id
         WHERE p.session_id = $1 AND s.agent_id = $2 AND p.status = 'pending'
         ORDER BY p.created_at DESC LIMIT 1",
    )
    .bind(session_id)
    .bind(agent_key.as_ref())
    .fetch_optional(pool)
    .await
    .map_err(super::mem_err)?;
    match id {
        Some((id,)) => Ok(Some(get_proposal(pool, scope, id).await?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_externally_tagged_ops() {
        let raw = r#"{
          "rationale": "shell loop",
          "failure_signatures": ["cargo test repeated"],
          "ops": [
            {"upsert_lesson": {"id": "use-p-flag", "text": "Use cargo test -p crate"}},
            {"create_skill": {"id": "crate-test", "body": "Run cargo test -p <crate>"}}
          ]
        }"#;
        let delta = parse_delta_json(raw).expect("parse");
        assert_eq!(delta.ops.len(), 2);
        assert!(delta.validate().is_ok());
    }
}
