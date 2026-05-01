//! Pathway reinforcement — thin façade over [`JarvisMemoryStore::apply_reinforcement`](crate::storage::traits::JarvisMemoryStore).

use uuid::Uuid;

use crate::memory::PathwayOutcome;
use crate::storage::traits::{InsertSuccessorHint, JarvisMemoryStore};
use crate::JarvisMemoryError;

pub async fn reinforce_pathway<S>(
    store: &S,
    memory_id: Uuid,
    outcome: PathwayOutcome,
    correction_hint: Option<InsertSuccessorHint>,
    query_correlation_id: Option<Uuid>,
    session_id: Option<Uuid>,
) -> Result<(), JarvisMemoryError>
where
    S: JarvisMemoryStore + ?Sized + Send + Sync,
{
    store
        .apply_reinforcement(
            memory_id,
            outcome,
            correction_hint,
            query_correlation_id,
            session_id,
        )
        .await
}
