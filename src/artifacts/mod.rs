//! Artifact metadata and Postgres-backed content store.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

use crate::JarvisMemoryError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: Uuid,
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
        req: CreateArtifactRequest,
    ) -> Result<ArtifactRecord, JarvisMemoryError> {
        let id = Uuid::new_v4();
        let version = if req.supersedes_id.is_some() { 2 } else { 1 };

        sqlx::query(
            "INSERT INTO artifacts (id, artifact_type, title, content_ref, version, supersedes_id, projects, domain, metadata)
             VALUES ($1,$2,$3,'inline',$4,$5,$6,$7,$8)",
        )
        .bind(id)
        .bind(&req.artifact_type)
        .bind(&req.title)
        .bind(version)
        .bind(req.supersedes_id)
        .bind(&req.projects)
        .bind(&req.domain)
        .bind(&req.metadata)
        .execute(&self.pool)
        .await?;

        sqlx::query("INSERT INTO artifact_contents (artifact_id, content) VALUES ($1, $2)")
            .bind(id)
            .bind(&req.content)
            .execute(&self.pool)
            .await?;

        self.get(id).await
    }

    pub async fn get(&self, id: Uuid) -> Result<ArtifactRecord, JarvisMemoryError> {
        #[derive(FromRow)]
        struct Row {
            id: Uuid,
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
            "SELECT a.id, a.artifact_type, a.title, a.content_ref, a.version, a.supersedes_id,
                    a.projects, a.domain, a.metadata, c.content, a.created_at
             FROM artifacts a
             JOIN artifact_contents c ON c.artifact_id = a.id
             WHERE a.id = $1",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await?
        .ok_or(JarvisMemoryError::ArtifactNotFound(id))?;

        Ok(ArtifactRecord {
            id: row.id,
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
        domain: &str,
        limit: i64,
    ) -> Result<Vec<ArtifactRecord>, JarvisMemoryError> {
        let ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT id FROM artifacts WHERE domain = $1 AND supersedes_id IS NULL
             ORDER BY created_at DESC LIMIT $2",
        )
        .bind(domain)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::new();
        for id in ids {
            out.push(self.get(id).await?);
        }
        Ok(out)
    }
}
