use super::seed::{DemoStore, SeededMemories};
use super::*;

impl DemoStore<'_> {
    pub(crate) async fn demo_reinforcement(
        &self,
        memories: &SeededMemories,
        session: Uuid,
    ) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        let SeededMemories {
            current_fact,
            interaction_id,
            artifact_id,
            ..
        } = *memories;

        println!("=== [13] reinforce_pathway outcomes ===");
        reinforce_pathway(
            store,
            scope,
            artifact_id,
            PathwayOutcome::Ignored,
            None,
            None,
            None,
        )
        .await?;

        let miss_corr = Uuid::new_v4();
        reinforce_pathway(
            store,
            scope,
            interaction_id,
            PathwayOutcome::MissedButNeeded,
            None,
            Some(miss_corr),
            Some(session),
        )
        .await?;

        reinforce_pathway(
            store,
            scope,
            current_fact,
            PathwayOutcome::Retrieved,
            None,
            None,
            None,
        )
        .await?;

        let fix_target = store
            .upsert_memory(
                scope,
                UpsertMemory {
                    id: None,
                    content: format!("Row eligible for correction path {LEX_SNIPPET}."),
                    summary: None,
                    memory_type: MemoryType::Fact,
                    valid_from: Some(Utc::now()),
                    valid_until: None,
                    confidence: 0.93,
                    importance: 0.72,
                    applies_when: None,
                    projects: vec![],
                    domain: Some("infra".into()),
                    supersedes_id: None,
                    source_turn_id: None,
                    state: "stable".into(),
                    qdrant_payload: json!({}),
                    enqueue_index: false,
                },
            )
            .await?;

        reinforce_pathway(
            store,
            scope,
            fix_target,
            PathwayOutcome::RetrievedCorrected,
            Some(InsertSuccessorHint {
                content: "Corrective interaction successor from demo".into(),
                summary: Some("reinforcement".into()),
            }),
            None,
            None,
        )
        .await?;

        let fix_row = store.fetch_memories(scope, &[fix_target]).await?;
        println!(
            "after RetrievedCorrected, memory state={:?}",
            fix_row
                .first()
                .map(|m| m.state)
                .unwrap_or(MemoryState::Stable)
        );
        Ok(())
    }
}
