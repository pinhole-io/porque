//! Qdrant-backed [`MemoryVectorIndex`](super::traits::MemoryVectorIndex). Point IDs are memory UUIDs.

use std::sync::Arc;

use async_trait::async_trait;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{
    Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder, DeletePointsBuilder,
    Distance, FieldType, Filter, PointStruct, PointsIdsList, ScoredPoint, SearchPointsBuilder,
    SetPayloadPointsBuilder, UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::Payload;
use qdrant_client::Qdrant;
use serde_json::Value;
use uuid::Uuid;

use crate::scope::AgentScope;
use crate::storage::traits::MemoryVectorIndex;
use crate::PorqueMemoryError;

fn qdrant_err(e: impl std::fmt::Display) -> PorqueMemoryError {
    PorqueMemoryError::InvalidState(format!("qdrant: {e}"))
}

fn qdrant_create_conflict_message(msg: impl AsRef<str>) -> bool {
    let lower = msg.as_ref().to_ascii_lowercase();
    lower.contains("already exists")
        || lower.contains("already_exist")
        || lower.contains("resource exists")
}

/// Best-effort match for duplicate collection/index errors across Qdrant / tonic builds.
pub(crate) fn qdrant_create_collection_conflict(err: &qdrant_client::QdrantError) -> bool {
    let display = err.to_string();
    if qdrant_create_conflict_message(&display) {
        return true;
    }
    qdrant_create_conflict_message(format!("{err:?}"))
}

pub(crate) fn agent_scope_filter(scope: &AgentScope) -> Filter {
    Filter::must([Condition::matches(
        "agent_id",
        scope.as_db_key().into_owned(),
    )])
}

pub(crate) fn backfill_missing_agent_id_filter() -> Filter {
    Filter::must([Condition::is_empty("agent_id")])
}

fn scored_point_uuid(sp: &ScoredPoint) -> Option<Uuid> {
    let id = sp.id.as_ref()?;
    match id.point_id_options.as_ref()? {
        PointIdOptions::Uuid(s) => Uuid::parse_str(s).ok(),
        PointIdOptions::Num(_) => None,
    }
}

/// Semantic index using a Qdrant collection; point id = Postgres `memories.id`.
pub struct QdrantMemoryIndex {
    client: Arc<Qdrant>,
    collection: String,
    dims: usize,
}

impl QdrantMemoryIndex {
    pub fn new(client: Arc<Qdrant>, collection: impl Into<String>, dims: usize) -> Self {
        Self {
            client,
            collection: collection.into(),
            dims,
        }
    }

    /// Create the backing collection if missing, ensure the `"agent_id"` `Keyword` payload index,
    /// and backfill `"agent_id": "owner"` on points missing `"agent_id"`.
    pub async fn ensure_collection(&self) -> Result<(), PorqueMemoryError> {
        self.ensure_collection_with_distance(Distance::Cosine).await
    }

    /// Same as [`Self::ensure_collection`] with an explicit vector distance metric.
    pub async fn ensure_collection_with_distance(
        &self,
        distance: Distance,
    ) -> Result<(), PorqueMemoryError> {
        let dims_u64 = u64::try_from(self.dims).map_err(|_| {
            PorqueMemoryError::InvalidState(format!("qdrant vector dims {} overflow", self.dims))
        })?;
        let create = CreateCollectionBuilder::new(self.collection.as_str())
            .vectors_config(VectorParamsBuilder::new(dims_u64, distance));
        match self.client.create_collection(create).await {
            Ok(_) => {}
            Err(e) if qdrant_create_collection_conflict(&e) => {}
            Err(e) => return Err(qdrant_err(e)),
        }

        match self
            .client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    self.collection.as_str(),
                    "agent_id",
                    FieldType::Keyword,
                )
                .wait(true),
            )
            .await
        {
            Ok(_) => {}
            Err(e) if qdrant_create_collection_conflict(&e) => {}
            Err(e) => return Err(qdrant_err(e)),
        }

        let backfill_payload = Payload::try_from(serde_json::json!({
            "agent_id": AgentScope::Owner.as_db_key(),
        }))
        .map_err(qdrant_err)?;
        self.client
            .set_payload(
                SetPayloadPointsBuilder::new(self.collection.as_str(), backfill_payload)
                    .points_selector(backfill_missing_agent_id_filter())
                    .wait(true),
            )
            .await
            .map_err(qdrant_err)?;

        Ok(())
    }

    /// gRPC URL (e.g. `http://localhost:6334`).
    pub async fn connect(
        url: &str,
        api_key: Option<&str>,
        collection: impl Into<String>,
        dims: usize,
    ) -> Result<Self, PorqueMemoryError> {
        // Skip the client/server version println — it writes to stdout and punches
        // through Ratatui when harn embeds the agent in the TUI process.
        let mut b = Qdrant::from_url(url).skip_compatibility_check();
        if let Some(k) = api_key {
            if !k.is_empty() {
                b = b.api_key(k);
            }
        }
        let client = Arc::new(b.build().map_err(qdrant_err)?);
        Ok(Self::new(client, collection, dims))
    }
}

#[async_trait]
impl MemoryVectorIndex for QdrantMemoryIndex {
    async fn search_similar(
        &self,
        scope: &AgentScope,
        vector: &[f32],
        limit: usize,
    ) -> Result<Vec<Uuid>, PorqueMemoryError> {
        if vector.len() != self.dims {
            return Err(PorqueMemoryError::InvalidState(format!(
                "query vector dims {} mismatch index dims {}",
                vector.len(),
                self.dims
            )));
        }
        let lim = limit.max(1) as u64;
        let rsp = self
            .client
            .search_points(
                SearchPointsBuilder::new(&self.collection, vector.to_vec(), lim)
                    .filter(agent_scope_filter(scope)),
            )
            .await
            .map_err(qdrant_err)?;

        let mut out = Vec::with_capacity(rsp.result.len());
        for sp in rsp.result {
            if let Some(u) = scored_point_uuid(&sp) {
                out.push(u);
            }
        }
        Ok(out)
    }

    async fn upsert_memory_vector(
        &self,
        id: Uuid,
        vector: Vec<f32>,
        payload: Value,
    ) -> Result<(), PorqueMemoryError> {
        if vector.len() != self.dims {
            return Err(PorqueMemoryError::InvalidState(format!(
                "vector dims {} mismatch index dims {}",
                vector.len(),
                self.dims
            )));
        }
        let pl = Payload::try_from(payload).map_err(qdrant_err)?;
        let point = PointStruct::new(id, vector, pl);
        self.client
            .upsert_points(UpsertPointsBuilder::new(&self.collection, vec![point]).wait(true))
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    async fn delete_memory_vector(&self, id: Uuid) -> Result<(), PorqueMemoryError> {
        self.client
            .delete_points(
                DeletePointsBuilder::new(&self.collection)
                    .points(PointsIdsList {
                        ids: vec![id.into()],
                    })
                    .wait(true),
            )
            .await
            .map_err(qdrant_err)?;
        Ok(())
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn is_real_index(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use qdrant_client::qdrant::condition::ConditionOneOf;
    use qdrant_client::qdrant::r#match::MatchValue;

    use crate::scope::AgentId;

    use super::*;

    #[test]
    fn sniff_create_conflict_aliases() {
        assert!(qdrant_create_conflict_message(
            r#"already exists collection memory"#
        ));
        assert!(qdrant_create_conflict_message(r#"RESOURCE EXISTS xyz"#));
        assert!(!qdrant_create_conflict_message(r#"broken connection"#));
    }

    #[test]
    fn agent_scope_filter_matches_exact_db_keys() {
        for (scope, expected) in [
            (AgentScope::Owner, "owner"),
            (AgentScope::Chief, "chief"),
            (AgentScope::Bot(AgentId::new("alpha").unwrap()), "bot:alpha"),
        ] {
            let filter = agent_scope_filter(&scope);
            assert_eq!(filter.must.len(), 1);
            assert!(filter.should.is_empty());
            assert!(filter.must_not.is_empty());

            match filter.must[0].condition_one_of.as_ref() {
                Some(ConditionOneOf::Field(fc)) => {
                    assert_eq!(fc.key, "agent_id");
                    let mv = fc
                        .r#match
                        .as_ref()
                        .and_then(|m| m.match_value.as_ref())
                        .expect("match_value");
                    assert_eq!(mv, &MatchValue::Keyword(expected.to_string()));
                }
                other => panic!("unexpected condition {other:?}"),
            }
        }
    }

    #[test]
    fn backfill_filter_targets_missing_agent_id() {
        let filter = backfill_missing_agent_id_filter();
        assert_eq!(filter.must.len(), 1);
        match filter.must[0].condition_one_of.as_ref() {
            Some(ConditionOneOf::IsEmpty(cond)) => {
                assert_eq!(cond.key, "agent_id");
            }
            other => panic!("unexpected condition {other:?}"),
        }
    }
}
