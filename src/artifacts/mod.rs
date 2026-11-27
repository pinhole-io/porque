//! Artifact metadata and Postgres-backed content store.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::scope::AgentScope;
use crate::PorqueMemoryError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: Uuid,
    pub agent_id: String,
    pub artifact_type: String,
    pub title: String,
    pub content_ref: String,
    pub version: i32,
    pub supersedes_id: Option<Uuid>,
    pub projects: Vec<String>,
    pub domain: Option<String>,
    pub metadata: serde_json::Value,
    pub content: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateArtifactRequest {
    pub artifact_type: String,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub projects: Vec<String>,
    pub domain: Option<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub supersedes_id: Option<Uuid>,
}

#[derive(Clone)]
pub struct ArtifactStore {
    pool: PgPool,
}

impl ArtifactStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub async fn create(
        &self,
        scope: &AgentScope,
        req: CreateArtifactRequest,
    ) -> Result<ArtifactRecord, PorqueMemoryError> {
        let id = Uuid::new_v4();
        let agent_key = scope.as_db_key();

        let mut tx = self.pool.begin().await?;

        let version = match req.supersedes_id {
            Some(sup_id) => {
                let row: Option<(String, i32)> = sqlx::query_as(
                    "SELECT agent_id, version FROM artifacts WHERE id = $1 FOR UPDATE",
                )
                .bind(sup_id)
                .fetch_optional(&mut *tx)
                .await?;
                match row {
                    Some((existing_agent, prev_version))
                        if existing_agent == agent_key.as_ref() =>
                    {
                        prev_version + 1
                    }
                    Some(_) => {
                        tx.rollback().await?;
                        return Err(PorqueMemoryError::Conflict(format!(
                            "artifact supersedes_id {sup_id} belongs to a different agent scope"
                        )));
                    }
                    None => {
                        tx.rollback().await?;
                        return Err(PorqueMemoryError::ArtifactNotFound(sup_id));
                    }
                }
            }
            None => 1,
        };

        sqlx::query(
            "INSERT INTO artifacts (
                id, agent_id, artifact_type, title, content_ref, version,
                supersedes_id, projects, domain, metadata
             )
             VALUES ($1,$2,$3,$4,'inline',$5,$6,$7,$8,$9)",
        )
        .bind(id)
        .bind(agent_key.as_ref())
        .bind(&req.artifact_type)
        .bind(&req.title)
        .bind(version)
        .bind(req.supersedes_id)
        .bind(&req.projects)
        .bind(&req.domain)
        .bind(&req.metadata)
        .execute(&mut *tx)
        .await?;

        sqlx::query("INSERT INTO artifact_contents (artifact_id, content) VALUES ($1, $2)")
            .bind(id)
            .bind(&req.content)
            .execute(&mut *tx)
            .await?;

        tx.commit().await?;

        self.get(scope, id).await
    }

    pub async fn get(
        &self,
        scope: &AgentScope,
        id: Uuid,
    ) -> Result<ArtifactRecord, PorqueMemoryError> {
        #[derive(FromRow)]
        struct Row {
            id: Uuid,
            agent_id: String,
            artifact_type: String,
            title: String,
            content_ref: String,
            version: i32,
            supersedes_id: Option<Uuid>,
            projects: Vec<String>,
            domain: Option<String>,
            metadata: serde_json::Value,
            content: String,
            created_at: DateTime<Utc>,
        }

        let row: Row = sqlx::query_as(
            "SELECT a.id, a.agent_id, a.artifact_type, a.title, a.content_ref, a.version,
                    a.supersedes_id, a.projects, a.domain, a.metadata, c.content, a.created_at
             FROM artifacts a
             JOIN artifact_contents c ON c.artifact_id = a.id
             WHERE a.id = $1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or(PorqueMemoryError::ArtifactNotFound(id))?;

        let expected = scope.as_db_key();
        if row.agent_id != expected.as_ref() {
            return Err(PorqueMemoryError::Conflict(format!(
                "artifact {id} belongs to agent '{}', not '{}'",
                row.agent_id, expected
            )));
        }

        Ok(ArtifactRecord {
            id: row.id,
            agent_id: row.agent_id,
            artifact_type: row.artifact_type,
            title: row.title,
            content_ref: row.content_ref,
            version: row.version,
            supersedes_id: row.supersedes_id,
            projects: row.projects,
            domain: row.domain,
            metadata: row.metadata,
            content: row.content,
            created_at: row.created_at,
        })
    }

    pub async fn search_by_domain(
        &self,
        scope: &AgentScope,
        domain: &str,
        limit: i64,
    ) -> Result<Vec<ArtifactRecord>, PorqueMemoryError> {
        let agent_key = scope.as_db_key();
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT id FROM artifacts
             WHERE agent_id = $1
               AND domain = $2
               AND NOT EXISTS (
                   SELECT 1 FROM artifacts child
                    WHERE child.agent_id = $1
                      AND child.supersedes_id = artifacts.id
               )
             ORDER BY created_at DESC LIMIT $3",
        )
        .bind(agent_key.as_ref())
        .bind(domain)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::new();
        for id in ids {
            out.push(self.get(scope, id).await?);
        }
        Ok(out)
    }
}
