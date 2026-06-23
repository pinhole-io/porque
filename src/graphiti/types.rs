//! Graphiti HTTP DTOs and snapshot types.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphContextDegraded {
    None,
    Error { detail: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphFact {
    pub uuid: String,
    pub name: String,
    pub fact: String,
    pub valid_at: Option<DateTime<Utc>>,
    pub invalid_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
pub struct GraphContextSnapshot {
    pub facts: Vec<GraphFact>,
    pub degraded: GraphContextDegraded,
}

impl GraphContextSnapshot {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            facts: vec![],
            degraded: GraphContextDegraded::None,
        }
    }

    #[must_use]
    pub fn degraded(detail: impl Into<String>) -> Self {
        Self {
            facts: vec![],
            degraded: GraphContextDegraded::Error {
                detail: detail.into(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphMessage {
    pub content: String,
    pub role_type: GraphRoleType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub timestamp: DateTime<Utc>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub source_description: String,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphRoleType {
    User,
    Assistant,
    System,
}

#[derive(Debug, Deserialize)]
pub struct GraphFactResponse {
    pub uuid: String,
    pub name: String,
    pub fact: String,
    pub valid_at: Option<DateTime<Utc>>,
    pub invalid_at: Option<DateTime<Utc>>,
    #[allow(dead_code)]
    pub created_at: Option<DateTime<Utc>>,
    #[allow(dead_code)]
    pub expired_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Deserialize)]
pub struct GetMemoryResponse {
    pub facts: Vec<GraphFactResponse>,
}

#[derive(Debug, Serialize)]
pub(crate) struct GetMemoryRequest<'a> {
    group_id: &'a str,
    max_facts: usize,
    center_node_uuid: Option<String>,
    messages: &'a [GraphMessage],
}

#[derive(Debug, Serialize)]
pub(crate) struct AddMessagesRequest<'a> {
    group_id: &'a str,
    messages: &'a [GraphMessage],
}

impl GraphFact {
    pub(crate) fn from_response(row: GraphFactResponse) -> Self {
        Self {
            uuid: row.uuid,
            name: row.name,
            fact: row.fact,
            valid_at: row.valid_at,
            invalid_at: row.invalid_at,
        }
    }
}

pub(crate) fn build_get_memory_body<'a>(
    group_id: &'a str,
    messages: &'a [GraphMessage],
    max_facts: usize,
) -> GetMemoryRequest<'a> {
    GetMemoryRequest {
        group_id,
        max_facts,
        center_node_uuid: None,
        messages,
    }
}

pub(crate) fn build_add_messages_body<'a>(
    group_id: &'a str,
    messages: &'a [GraphMessage],
) -> AddMessagesRequest<'a> {
    AddMessagesRequest { group_id, messages }
}
