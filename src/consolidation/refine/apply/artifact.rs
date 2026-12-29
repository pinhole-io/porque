use super::*;

pub(crate) async fn build_lesson_index_payload(
    slug: &str,
    evidence_turn_ids: &[Uuid],
    text: &str,
    embedder: Option<&dyn PorqueEmbedder>,
) -> (serde_json::Value, bool) {
    let mut payload = serde_json::json!({
        "harness_lesson_id": slug,
        "evidence_turn_ids": evidence_turn_ids,
        "source": "harness_refine",
    });
    let Some(embedder) = embedder else {
        return (payload, false);
    };
    match embedder.embed(text).await {
        Ok(vector) if !vector.is_empty() => {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "embedding".into(),
                    serde_json::json!(vector.into_iter().map(f64::from).collect::<Vec<_>>()),
                );
            }
            (payload, true)
        }
        _ => (payload, false),
    }
}

pub(super) async fn delete_scoped_artifact(
    pool: &PgPool,
    scope: &AgentScope,
    artifact_id: Uuid,
) -> Result<(), PorqueError> {
    let agent_key = scope.as_db_key();
    sqlx::query(
        "DELETE FROM artifact_contents
         USING artifacts
         WHERE artifact_contents.artifact_id = $1
           AND artifacts.id = artifact_contents.artifact_id
           AND artifacts.agent_id = $2",
    )
    .bind(artifact_id)
    .bind(agent_key.as_ref())
    .execute(pool)
    .await
    .map_err(super::super::mem_err)?;
    sqlx::query("DELETE FROM artifacts WHERE id = $1 AND agent_id = $2")
        .bind(artifact_id)
        .bind(agent_key.as_ref())
        .execute(pool)
        .await
        .map_err(super::super::mem_err)?;
    Ok(())
}

pub async fn undo(
    pool: &PgPool,
    scope: &AgentScope,
    session_id: Uuid,
) -> Result<Option<Uuid>, PorqueError> {
    verify_session_scope(pool, scope, session_id).await?;
    Ok(undo_latest(pool, scope, session_id).await?.map(|s| s.id))
}

pub(super) async fn write_disk_artifact(
    artifacts: &ArtifactStore,
    scope: &AgentScope,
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
        .create(
            scope,
            CreateArtifactRequest {
                artifact_type: artifact_type.into(),
                title,
                content,
                projects: vec![],
                domain: Some(HARNESS_DOMAIN.into()),
                metadata: meta,
                supersedes_id: None,
            },
        )
        .await?;
    Ok(rec.id)
}

pub(super) async fn find_lesson_by_slug(
    pool: &PgPool,
    scope: &AgentScope,
    slug: &str,
) -> Result<Option<Uuid>, PorqueError> {
    let agent_key = scope.as_db_key();
    let summary = format!("harness lesson:{slug}");
    let row: Option<(Uuid,)> = sqlx::query_as(
        "SELECT id FROM memories
         WHERE agent_id = $1
           AND domain = $2
           AND summary = $3
           AND (valid_until IS NULL OR valid_until > NOW())
         ORDER BY created_at DESC LIMIT 1",
    )
    .bind(agent_key.as_ref())
    .bind(HARNESS_DOMAIN)
    .bind(summary)
    .fetch_optional(pool)
    .await
    .map_err(super::super::mem_err)?;
    Ok(row.map(|r| r.0))
}

pub(super) async fn find_playbook_artifact(
    pool: &PgPool,
    scope: &AgentScope,
    name: &str,
) -> Result<Option<Uuid>, PorqueError> {
    let agent_key = scope.as_db_key();
    let row: Option<(Uuid,)> = sqlx::query_as(
        "SELECT id FROM artifacts
         WHERE agent_id = $1
           AND artifact_type = 'harness_playbook'
           AND domain = $2
           AND metadata->>'playbook_name' = $3
         ORDER BY created_at DESC LIMIT 1",
    )
    .bind(agent_key.as_ref())
    .bind(HARNESS_DOMAIN)
    .bind(name)
    .fetch_optional(pool)
    .await
    .map_err(super::super::mem_err)?;
    Ok(row.map(|r| r.0))
}

pub(super) fn slug_from_text(text: &str) -> String {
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

/// Active harness lessons for `scope` prompt injection (newest/highest-importance first, budgeted).
pub async fn list_active_lessons(
    pool: &PgPool,
    scope: &AgentScope,
    max: usize,
) -> Result<Vec<(String, String)>, PorqueError> {
    let agent_key = scope.as_db_key();
    let rows: Vec<(String, String)> = sqlx::query_as(
        "SELECT COALESCE(summary, ''), content FROM memories
         WHERE agent_id = $1
           AND domain = $2
           AND memory_type = 'pattern'
           AND state = 'stable'
           AND (valid_until IS NULL OR valid_until > NOW())
         ORDER BY importance DESC, created_at DESC
         LIMIT $3",
    )
    .bind(agent_key.as_ref())
    .bind(HARNESS_DOMAIN)
    .bind(max as i64)
    .fetch_all(pool)
    .await
    .map_err(super::super::mem_err)?;
    Ok(rows)
}

/// Active playbooks for `scope` prompt / spawn injection.
pub async fn list_active_playbooks(
    pool: &PgPool,
    scope: &AgentScope,
) -> Result<Vec<(String, String, String)>, PorqueError> {
    let agent_key = scope.as_db_key();
    let rows: Vec<(String,)> = sqlx::query_as(
        "SELECT c.content FROM artifacts a
         JOIN artifact_contents c ON c.artifact_id = a.id
         WHERE a.agent_id = $1
           AND a.artifact_type = 'harness_playbook'
           AND a.domain = $2
         ORDER BY a.created_at DESC",
    )
    .bind(agent_key.as_ref())
    .bind(HARNESS_DOMAIN)
    .fetch_all(pool)
    .await
    .map_err(super::super::mem_err)?;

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
            body.chars()
                .take(max_chars.saturating_sub(1))
                .collect::<String>()
        );
    }
    body
}
