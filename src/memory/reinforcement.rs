//! Pathway reinforcement — thin façade over [`PorqueMemoryStore::apply_reinforcement`](crate::storage::traits::PorqueMemoryStore).

use uuid::Uuid;

use crate::memory::PathwayOutcome;
use crate::storage::traits::{InsertSuccessorHint, PorqueMemoryStore};
use crate::PorqueMemoryError;

pub async fn reinforce_pathway<S>(
    store: &S,
    memory_id: Uuid,
    outcome: PathwayOutcome,
    correction_hint: Option<InsertSuccessorHint>,
    query_correlation_id: Option<Uuid>,
    session_id: Option<Uuid>,
) -> Result<(), PorqueMemoryError>
where
    S: PorqueMemoryStore + ?Sized + Send + Sync,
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
