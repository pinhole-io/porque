//! Apply a pending HarnessDelta into Porque memories / artifacts / profile.

use chrono::Utc;
use sqlx::PgPool;
use uuid::Uuid;

use crate::artifacts::{ArtifactStore, CreateArtifactRequest};
use crate::memory::{ContextCondition, MemoryType};
use crate::storage::{InsertProfileVersion, PorqueMemoryStore, PostgresMemoryStore, UpsertMemory};
use crate::PorqueError;

use super::delta::{
    HarnessOp, RefineApplyResult, RefineStatus, HARNESS_DOMAIN, HARNESS_PREFERENCE_GROUP,
};
use super::propose::{get_proposal, latest_pending};
use super::snapshot::{insert_snapshot, latest_snapshot, undo_latest, SnapshotBundle};

pub async fn status(pool: &PgPool, session_id: Uuid) -> Result<RefineStatus, PorqueError> {
    let pending = latest_pending(pool, session_id).await?;
    let snap = latest_snapshot(pool, session_id).await?;
    let harness_lesson_count: (i64,) = sqlx::query_as(
        "SELECT COUNT(*) FROM memories
         WHERE domain = $1 AND memory_type = 'pattern'
           AND (valid_until IS NULL OR valid_until > NOW())
           AND state = 'stable'",
    )
    .bind(HARNESS_DOMAIN)
    .fetch_one(pool)
    .await
    .map_err(super::mem_err)?;

    let harness_playbook_count: (i64,) = sqlx::query_as(
        "SELECT COUNT(*) FROM artifacts
         WHERE artifact_type = 'harness_playbook' AND domain = $1",
    )
    .bind(HARNESS_DOMAIN)
    .fetch_one(pool)
    .await
    .map_err(super::mem_err)?;

    Ok(RefineStatus {
        session_id,
        pending_proposal: pending,
        last_snapshot_id: snap.as_ref().map(|s| s.id),
        last_snapshot_at: snap.map(|s| s.created_at),
        harness_lesson_count: harness_lesson_count.0,
        harness_playbook_count: harness_playbook_count.0,
    })
}

pub async fn apply_pending(
    store: &PostgresMemoryStore,
    pool: &PgPool,
    session_id: Uuid,
    proposal_id: Option<Uuid>,
) -> Result<RefineApplyResult, PorqueError> {
    let proposal = match proposal_id {
        Some(id) => get_proposal(pool, id).await?,
        None => latest_pending(pool, session_id)
            .await?
            .ok_or_else(|| {
                PorqueError::Memory(crate::PorqueMemoryError::NotFound(
                    "no pending refine proposal".into(),
                ))
            })?,
    };

    if proposal.session_id != session_id {
        return Err(PorqueError::Memory(crate::PorqueMemoryError::InvalidState(
            "proposal session mismatch".into(),
        )));
    }
    if proposal.status != "pending" {
        return Err(PorqueError::Memory(crate::PorqueMemoryError::InvalidState(
            format!("proposal {} is {}", proposal.id, proposal.status),
        )));
    }

    proposal
        .delta
        .validate()
        .map_err(|e| PorqueError::Memory(crate::PorqueMemoryError::InvalidState(e)))?;

    let profile_before = PorqueMemoryStore::fetch_latest_profile(store)
        .await?
        .map(|p| p.version);

    let mut memory_ids = Vec::new();
    let mut artifact_ids = Vec::new();
    let mut lesson_ids_by_slug = Vec::new();
    let mut disk_ops = Vec::new();
    let mut profile_notes = Vec::new();
    let artifacts = ArtifactStore::new(pool.clone());

    for op in &proposal.delta.ops {
        match op {
            HarnessOp::UpsertLesson {
                id,
                text,
                evidence_turn_ids,
                confidence,
                importance,
            } => {
                let slug = id
                    .clone()
                    .unwrap_or_else(|| slug_from_text(text));
                if let Some(existing) = find_lesson_by_slug(pool, &slug).await? {
                    sqlx::query(
                        "UPDATE memories SET valid_until = NOW(), updated_at = NOW() WHERE id = $1",
                    )
                    .bind(existing)
                    .execute(pool)
                    .await
                    .map_err(super::mem_err)?;
                }
                let applies = ContextCondition {
                    modes: vec![],
                    topic_keywords: vec![],
                    project_ids: vec![],
                    domains: vec![HARNESS_DOMAIN.into()],
                    preference_group: Some(HARNESS_PREFERENCE_GROUP.into()),
                };
                let mid = PorqueMemoryStore::upsert_memory(
                    store,
                    UpsertMemory {
                        id: None,
                        content: text.clone(),
                        summary: Some(format!("harness lesson:{slug}")),
                        memory_type: MemoryType::Pattern,
                        valid_from: Some(Utc::now()),
                        valid_until: None,
                        confidence: *confidence,
                        importance: *importance,
                        applies_when: Some(
                            serde_json::to_value(&applies).map_err(super::mem_err)?,
                        ),
                        projects: vec![],
                        domain: Some(HARNESS_DOMAIN.into()),
                        supersedes_id: None,
                        source_turn_id: None,
                        state: "stable".into(),
                        qdrant_payload: serde_json::json!({
                            "harness_lesson_id": slug,
                            "evidence_turn_ids": evidence_turn_ids,
                            "source": "harness_refine",
                        }),
                        enqueue_index: true,
                    },
                )
                .await?;
                memory_ids.push(mid);
                lesson_ids_by_slug.push((slug, mid));
            }
            HarnessOp::DeleteLesson { id } => {
                if let Some(existing) = find_lesson_by_slug(pool, id).await? {
                    sqlx::query(
                        "UPDATE memories
                         SET state = 'contested', valid_until = NOW(), updated_at = NOW()
                         WHERE id = $1",
                    )
                    .bind(existing)
                    .execute(pool)
                    .await
                    .map_err(super::mem_err)?;
                    memory_ids.push(existing);
                }
            }
            HarnessOp::CreateSkill { .. }
            | HarnessOp::UpdateSkill { .. }
            | HarnessOp::CreateRule { .. }
            | HarnessOp::UpdateRule { .. } => {
                let art = write_disk_artifact(&artifacts, op).await?;
                artifact_ids.push(art);
                disk_ops.push(op.clone());
            }
            HarnessOp::UpsertPlaybook {
                name,
                when_to_use,
                prompt_template,
            } => {
                if let Some(prev) = find_playbook_artifact(pool, name).await? {
                    sqlx::query("DELETE FROM artifact_contents WHERE artifact_id = $1")
                        .bind(prev)
                        .execute(pool)
                        .await
                        .map_err(super::mem_err)?;
                    sqlx::query("DELETE FROM artifacts WHERE id = $1")
                        .bind(prev)
                        .execute(pool)
                        .await
                        .map_err(super::mem_err)?;
                }
                let content = serde_json::json!({
                    "name": name,
                    "when_to_use": when_to_use,
                    "prompt_template": prompt_template,
                })
                .to_string();
                let rec = artifacts
                    .create(CreateArtifactRequest {
                        artifact_type: "harness_playbook".into(),
                        title: format!("Playbook: {name}"),
                        content,
                        projects: vec![],
                        domain: Some(HARNESS_DOMAIN.into()),
                        metadata: serde_json::json!({
                            "playbook_name": name,
                            "source": "harness_refine",
                        }),
                        supersedes_id: None,
                    })
                    .await?;
                artifact_ids.push(rec.id);
                disk_ops.push(op.clone());
            }
            HarnessOp::DeletePlaybook { name } => {
                if let Some(prev) = find_playbook_artifact(pool, name).await? {
                    sqlx::query("DELETE FROM artifact_contents WHERE artifact_id = $1")
                        .bind(prev)
                        .execute(pool)
                        .await
                        .map_err(super::mem_err)?;
                    sqlx::query("DELETE FROM artifacts WHERE id = $1")
                        .bind(prev)
                        .execute(pool)
                        .await
                        .map_err(super::mem_err)?;
                    artifact_ids.push(prev);
                }
                disk_ops.push(op.clone());
            }
            HarnessOp::ProfileNote { note } => {
                profile_notes.push(note.clone());
            }
        }
    }

    let mut profile_after = profile_before;
    if !profile_notes.is_empty() {
        let latest = PorqueMemoryStore::fetch_latest_profile(store).await?;
        let next_version = latest.as_ref().map(|p| p.version + 1).unwrap_or(1);
        let mut profile_data = latest
            .as_ref()
            .map(|p| p.profile_data.clone())
            .unwrap_or_else(|| serde_json::json!({}));
        let notes_arr = profile_data
            .as_object_mut()
            .map(|obj| {
                obj.entry("harness_notes")
                    .or_insert_with(|| serde_json::json!([]))
                    .clone()
            })
            .unwrap_or_else(|| serde_json::json!([]));
        let mut notes = notes_arr.as_array().cloned().unwrap_or_default();
        for note in &profile_notes {
            notes.push(serde_json::json!({
                "note": note,
                "source": "harness_refine",
                "proposal_id": proposal.id,
            }));
        }
        if let Some(obj) = profile_data.as_object_mut() {
            obj.insert("harness_notes".into(), serde_json::Value::Array(notes));
        }
        PorqueMemoryStore::insert_profile_version(
            store,
            InsertProfileVersion {
                id: None,
                version: next_version,
                profile_data,
                derived_from: memory_ids.clone(),
                supersedes_id: latest.as_ref().map(|p| p.id),
            },
        )
        .await?;
        profile_after = Some(next_version);
    }

    let snap = insert_snapshot(
        pool,
        session_id,
        Some(proposal.id),
        &memory_ids,
        &artifact_ids,
        profile_before,
        profile_after,
        &SnapshotBundle {
            delta: proposal.delta.clone(),
            lesson_ids_by_slug,
        },
    )
    .await?;

    sqlx::query(
        "UPDATE harness_refine_proposals
         SET status = 'applied', applied_at = NOW()
         WHERE id = $1",
    )
    .bind(proposal.id)
    .execute(pool)
    .await
    .map_err(super::mem_err)?;

    Ok(RefineApplyResult {
        proposal_id: proposal.id,
        snapshot_id: snap.id,
        memory_ids,
        artifact_ids,
        profile_version_after: profile_after,
        disk_ops,
    })
}

pub async fn undo(pool: &PgPool, session_id: Uuid) -> Result<Option<Uuid>, PorqueError> {
    Ok(undo_latest(pool, session_id).await?.map(|s| s.id))
}

async fn write_disk_artifact(
    artifacts: &ArtifactStore,
    op: &HarnessOp,
) -> Result<Uuid, PorqueError> {
    let (artifact_type, title, content, meta) = match op {
        HarnessOp::CreateSkill {
            id,
            name,
            description,
            body,
        } => (
            "harness_skill",
            format!("Skill: {id}"),
            serde_json::json!({
                "op": "create",
                "id": id,
                "name": name,
                "description": description,
                "body": body,
            })
            .to_string(),
            serde_json::json!({ "skill_id": id, "source": "harness_refine" }),
        ),
        HarnessOp::UpdateSkill {
            id,
            name,
            description,
            body,
        } => (
            "harness_skill",
            format!("Skill update: {id}"),
            serde_json::json!({
                "op": "update",
                "id": id,
                "name": name,
                "description": description,
                "body": body,
            })
            .to_string(),
            serde_json::json!({ "skill_id": id, "source": "harness_refine" }),
        ),
        HarnessOp::CreateRule {
            id,
            category,
            description,
            always_apply,
            paths,
            body,
        } => (
            "harness_rule",
            format!("Rule: {id}"),
            serde_json::json!({
                "op": "create",
                "id": id,
                "category": category,
                "description": description,
                "always_apply": always_apply,
                "paths": paths,
                "body": body,
            })
            .to_string(),
            serde_json::json!({ "rule_id": id, "source": "harness_refine" }),
        ),
        HarnessOp::UpdateRule {
            id,
            category,
            description,
            always_apply,
            paths,
            body,
        } => (
            "harness_rule",
            format!("Rule update: {id}"),
            serde_json::json!({
                "op": "update",
                "id": id,
                "category": category,
                "description": description,
                "always_apply": always_apply,
                "paths": paths,
                "body": body,
            })
            .to_string(),
            serde_json::json!({ "rule_id": id, "source": "harness_refine" }),
        ),
        _ => {
            return Err(PorqueError::Memory(crate::PorqueMemoryError::InvalidState(
                "not a disk artifact op".into(),
            )))
        }
    };

    let rec = artifacts
        .create(CreateArtifactRequest {
            artifact_type: artifact_type.into(),
            title,
            content,
            projects: vec![],
            domain: Some(HARNESS_DOMAIN.into()),
            metadata: meta,
            supersedes_id: None,
        })
        .await?;
    Ok(rec.id)
}

async fn find_lesson_by_slug(pool: &PgPool, slug: &str) -> Result<Option<Uuid>, PorqueError> {
    let summary = format!("harness lesson:{slug}");
    let row: Option<(Uuid,)> = sqlx::query_as(
        "SELECT id FROM memories
         WHERE domain = $1 AND summary = $2
           AND (valid_until IS NULL OR valid_until > NOW())
         ORDER BY created_at DESC LIMIT 1",
    )
    .bind(HARNESS_DOMAIN)
    .bind(summary)
    .fetch_optional(pool)
    .await
    .map_err(super::mem_err)?;
    Ok(row.map(|r| r.0))
}

async fn find_playbook_artifact(pool: &PgPool, name: &str) -> Result<Option<Uuid>, PorqueError> {
    let row: Option<(Uuid,)> = sqlx::query_as(
        "SELECT id FROM artifacts
         WHERE artifact_type = 'harness_playbook'
           AND domain = $1
           AND metadata->>'playbook_name' = $2
         ORDER BY created_at DESC LIMIT 1",
    )
    .bind(HARNESS_DOMAIN)
    .bind(name)
    .fetch_optional(pool)
    .await
    .map_err(super::mem_err)?;
    Ok(row.map(|r| r.0))
}

fn slug_from_text(text: &str) -> String {
    let mut s: String = text
        .chars()
        .take(40)
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    s.trim_matches('-').to_string()
}

/// Active harness lessons for prompt injection (newest first, budgeted).
pub async fn list_active_lessons(
    pool: &PgPool,
    max: usize,
) -> Result<Vec<(String, String)>, PorqueError> {
    let rows: Vec<(String, String)> = sqlx::query_as(
        "SELECT COALESCE(summary, ''), content FROM memories
         WHERE domain = $1 AND memory_type = 'pattern'
           AND state = 'stable'
           AND (valid_until IS NULL OR valid_until > NOW())
         ORDER BY importance DESC, created_at DESC
         LIMIT $2",
    )
    .bind(HARNESS_DOMAIN)
    .bind(max as i64)
    .fetch_all(pool)
    .await
    .map_err(super::mem_err)?;
    Ok(rows)
}

/// Active playbooks for prompt / spawn injection.
pub async fn list_active_playbooks(
    pool: &PgPool,
) -> Result<Vec<(String, String, String)>, PorqueError> {
    let rows: Vec<(String,)> = sqlx::query_as(
        "SELECT c.content FROM artifacts a
         JOIN artifact_contents c ON c.artifact_id = a.id
         WHERE a.artifact_type = 'harness_playbook' AND a.domain = $1
         ORDER BY a.created_at DESC",
    )
    .bind(HARNESS_DOMAIN)
    .fetch_all(pool)
    .await
    .map_err(super::mem_err)?;

    let mut out = Vec::new();
    for (content,) in rows {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&content) {
            let name = v
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let when = v
                .get("when_to_use")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let tmpl = v
                .get("prompt_template")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            if !name.is_empty() {
                out.push((name, when, tmpl));
            }
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub fn format_harness_prompt_section(
    lessons: &[(String, String)],
    playbooks: &[(String, String, String)],
    max_chars: usize,
) -> String {
    if lessons.is_empty() && playbooks.is_empty() {
        return String::new();
    }
    let mut body = String::new();
    if !lessons.is_empty() {
        body.push_str("### Lessons\n\n");
        for (summary, content) in lessons {
            let label = summary
                .strip_prefix("harness lesson:")
                .unwrap_or(summary.as_str());
            if !label.is_empty() {
                body.push_str(&format!("- **{label}:** {content}\n"));
            } else {
                body.push_str(&format!("- {content}\n"));
            }
        }
        body.push('\n');
    }
    if !playbooks.is_empty() {
        body.push_str("### Subagent playbooks\n\n");
        for (name, when, _) in playbooks {
            body.push_str(&format!("- **{name}** — {when}\n"));
        }
    }
    if body.chars().count() > max_chars {
        body = format!(
            "{}…",
            body.chars().take(max_chars.saturating_sub(1)).collect::<String>()
        );
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_budgeted_section() {
        let lessons = vec![("harness lesson:foo".into(), "Do foo".into())];
        let section = format_harness_prompt_section(&lessons, &[], 500);
        assert!(section.contains("Do foo"));
        assert!(section.contains("### Lessons"));
    }

    #[test]
    fn empty_section_when_no_data() {
        assert!(format_harness_prompt_section(&[], &[], 100).is_empty());
    }
}
