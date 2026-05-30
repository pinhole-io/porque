//! Storage traits and portable DTOs for the memory layer.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

use crate::memory::{
    ContradictionRecord, GoalRecord, MemoryEdge, MemoryEdgeType, MemoryRecord, MemoryType,
    PathwayOutcome, RetrievalLogEntry, UserProfileVersion,
};
use crate::JarvisMemoryError;

#[async_trait]
pub trait JarvisMemoryStore: Send + Sync {
    async fn upsert_memory(&self, mem: UpsertMemory) -> Result<Uuid, JarvisMemoryError>;

    async fn fetch_memories(&self, ids: &[Uuid]) -> Result<Vec<MemoryRecord>, JarvisMemoryError>;

    /// Fallback when vector search is unavailable or returns nothing useful.
    async fn fallback_candidates(
        &self,
        anchor: DateTime<Utc>,
        lexical: Option<&str>,
        limit: i64,
    ) -> Result<Vec<MemoryRecord>, JarvisMemoryError>;

    async fn append_retrieval_logs(
        &self,
        rows: &[RetrievalLogEntry],
    ) -> Result<(), JarvisMemoryError>;

    async fn apply_reinforcement(
        &self,
        memory_id: Uuid,
        outcome: PathwayOutcome,
        correction_hint: Option<InsertSuccessorHint>,
        query_correlation_id: Option<Uuid>,
        session_id: Option<Uuid>,
    ) -> Result<(), JarvisMemoryError>;

    async fn peek_index_outbox(
        &self,
        batch: i64,
    ) -> Result<Vec<IndexOutboxItem>, JarvisMemoryError>;

    async fn mark_outbox_processed_ids(
        &self,
        outbox_row_ids: &[i64],
    ) -> Result<(), JarvisMemoryError>;

    /// Latest consolidated profile snapshot (deterministic: highest `version`, then newest `created_at`).
    async fn fetch_latest_profile(&self) -> Result<Option<UserProfileVersion>, JarvisMemoryError>;

    async fn insert_profile_version(
        &self,
        row: InsertProfileVersion,
    ) -> Result<Uuid, JarvisMemoryError>;

    async fn upsert_goal(&self, row: UpsertGoal) -> Result<Uuid, JarvisMemoryError>;

    /// Rows with `status = active` intersecting `ids`; reorder with [`sort_goals_by_query_order`](crate::memory::sort_goals_by_query_order).
    async fn fetch_active_goals_by_ids(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<GoalRecord>, JarvisMemoryError>;

    /// Most recently updated **`active`** goals (no id filter); used when no session-pinned subset exists.
    async fn fetch_latest_active_goals(
        &self,
        limit: i64,
    ) -> Result<Vec<GoalRecord>, JarvisMemoryError>;

    /// Memory ids inside `ids` such that another row has `supersedes_id = that id`.
    async fn superseded_targets_among_ids(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<Uuid>, JarvisMemoryError>;

    async fn upsert_memory_edge(&self, row: UpsertMemoryEdge) -> Result<(), JarvisMemoryError>;

    async fn delete_memory_edge(
        &self,
        from_id: Uuid,
        to_id: Uuid,
        edge_type: MemoryEdgeType,
    ) -> Result<(), JarvisMemoryError>;

    async fn fetch_memory_edges_touching(
        &self,
        memory_id: Uuid,
    ) -> Result<Vec<MemoryEdge>, JarvisMemoryError>;

    async fn insert_contradiction(
        &self,
        row: UpsertContradictionEntry,
    ) -> Result<Uuid, JarvisMemoryError>;

    async fn fetch_contradictions_for_memory(
        &self,
        memory_id: Uuid,
        include_resolved: bool,
    ) -> Result<Vec<ContradictionRecord>, JarvisMemoryError>;

    /// Open contradictions overlapping `ids`: each row touches at least one id in the batch (`state != resolved`).
    async fn fetch_active_contradictions_touching_any(
        &self,
        ids: &[Uuid],
    ) -> Result<Vec<ContradictionRecord>, JarvisMemoryError>;

    async fn resolve_contradiction_record(
        &self,
        id: Uuid,
        hint: ContradictionResolve,
    ) -> Result<(), JarvisMemoryError>;
}

pub struct InsertProfileVersion {
    pub id: Option<Uuid>,
    pub version: i32,
    pub profile_data: Value,
    pub derived_from: Vec<Uuid>,
    pub supersedes_id: Option<Uuid>,
}

pub struct UpsertGoal {
    pub id: Option<Uuid>,
    pub statement: String,
    pub goal_type: String,
    pub status: String,
    pub confidence: f32,
    pub derived_from: Vec<Uuid>,
}

pub struct UpsertMemoryEdge {
    pub from_id: Uuid,
    pub to_id: Uuid,
    pub edge_type: MemoryEdgeType,
    pub weight: f32,
}

pub struct UpsertContradictionEntry {
    pub memory_a_id: Uuid,
    pub memory_b_id: Uuid,
    pub domain: String,
    pub state: String,
}

pub struct ContradictionResolve {
    pub resolution: Option<String>,
    pub state: String,
}

pub struct UpsertMemory {
    pub id: Option<Uuid>,
    pub content: String,
    pub summary: Option<String>,
    pub memory_type: MemoryType,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub confidence: f32,
    pub importance: f32,
    pub applies_when: Option<Value>,
    pub projects: Vec<String>,
    pub domain: Option<String>,
    pub supersedes_id: Option<Uuid>,
    pub state: String,
    pub qdrant_payload: Value,
    pub enqueue_index: bool,
}

pub struct InsertSuccessorHint {
    pub content: String,
    pub summary: Option<String>,
}

pub struct IndexOutboxItem {
    pub id: i64,
    pub memory_id: Uuid,
    pub op: String,
    pub payload: Value,
}

/// Vector similarity index (noop, Qdrant, etc.).
#[async_trait]
pub trait MemoryVectorIndex: Send + Sync {
    async fn search_similar(
        &self,
        vector: &[f32],
        limit: usize,
    ) -> Result<Vec<Uuid>, JarvisMemoryError>;

    async fn upsert_memory_vector(
        &self,
        id: Uuid,
        vector: Vec<f32>,
        payload: Value,
    ) -> Result<(), JarvisMemoryError>;

    async fn delete_memory_vector(&self, id: Uuid) -> Result<(), JarvisMemoryError>;

    fn dimensions(&self) -> usize;

    /// When false, callers should rely on lexical / Postgres fallback.
    fn is_real_index(&self) -> bool;
}

#[async_trait]
pub trait HotContextCache: Send + Sync {
    async fn get_hint_ids(&self, key: &str) -> Result<Option<Vec<Uuid>>, JarvisMemoryError>;

    async fn set_hint_ids(
        &self,
        key: &str,
        ids: &[Uuid],
        ttl_secs: u64,
    ) -> Result<(), JarvisMemoryError>;
}

/// Redis-style cache for profile snapshots, goal lists, session working memory (JSON blobs).
#[async_trait]
pub trait WarmPathBlobCache: Send + Sync {
    async fn get_json(&self, key: &str) -> Result<Option<Value>, JarvisMemoryError>;

    async fn set_json(
        &self,
        key: &str,
        value: Value,
        ttl_secs: u64,
    ) -> Result<(), JarvisMemoryError>;
}
