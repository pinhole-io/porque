use super::seed::{DemoStore, SeededMemories};
use super::*;

impl DemoStore<'_> {
    pub(crate) async fn demo_edges(
        &self,
        memories: &SeededMemories,
    ) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        let SeededMemories {
            fact_a,
            fact_b,
            pattern_id,
            ..
        } = *memories;

        // --- Edges ---
        println!("=== [7] Graph: upsert_memory_edge + fetch_memory_edges_touching ===");
        store
            .upsert_memory_edge(
                scope,
                UpsertMemoryEdge {
                    from_id: fact_a,
                    to_id: fact_b,
                    edge_type: MemoryEdgeType::Contradicts,
                    weight: 1.0,
                },
            )
            .await?;
        store
            .upsert_memory_edge(
                scope,
                UpsertMemoryEdge {
                    from_id: pattern_id,
                    to_id: fact_a,
                    edge_type: MemoryEdgeType::RelatesTo,
                    weight: 1.0,
                },
            )
            .await?;
        store
            .upsert_memory_edge(
                scope,
                UpsertMemoryEdge {
                    from_id: pattern_id,
                    to_id: fact_a,
                    edge_type: MemoryEdgeType::Supports,
                    weight: 0.95,
                },
            )
            .await?;

        let touching_a = store.fetch_memory_edges_touching(scope, fact_a).await?;
        println!(
            "fetch_memory_edges_touching(fact_a): {} edges",
            touching_a.len()
        );
        Ok(())
    }

    pub(crate) async fn demo_contradictions(
        &self,
        memories: &SeededMemories,
    ) -> Result<Uuid, PorqueMemoryError> {
        let Self { store, scope } = *self;

        let SeededMemories {
            fact_a,
            fact_b,
            artifact_id,
            ..
        } = *memories;

        // --- Contradictions (explicit row + retrieval pairwise filter uses active contradictions API) ---
        println!("=== [8] Contradictions: insert + fetch_* ===");
        let contra_id = store
            .insert_contradiction(
                scope,
                UpsertContradictionEntry {
                    memory_a_id: fact_a,
                    memory_b_id: fact_b,
                    domain: "infra".into(),
                    state: "active".into(),
                },
            )
            .await?;

        let open_for_a = store
            .fetch_contradictions_for_memory(scope, fact_a, false)
            .await?;
        println!(
            "fetch_contradictions_for_memory(active only) involving A: {}",
            open_for_a.len()
        );

        let batch_touch = store
            .fetch_active_contradictions_touching_any(scope, &[fact_a, fact_b, artifact_id])
            .await?;
        println!(
            "fetch_active_contradictions_touching_any batch: {}",
            batch_touch.len()
        );
        Ok(contra_id)
    }

    pub(crate) async fn demo_retrieval_log(&self) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        // --- Manual retrieval_log append ---
        println!("=== [9] append_retrieval_logs (direct) ===");
        store
            .append_retrieval_logs(
                scope,
                &[RetrievalLogEntry {
                    retrieval_query_id: Uuid::new_v4(),
                    session_id: Some(Uuid::new_v4()),
                    memory_id: None,
                    action: "demo_manual_append".into(),
                    scores_json: json!({ "note": "memory_layer_demo" }),
                }],
            )
            .await?;
        Ok(())
    }

    pub(crate) async fn demo_reads(
        &self,
        memories: &SeededMemories,
    ) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        let SeededMemories {
            legacy_fact,
            current_fact,
            fact_a,
            pattern_id,
            artifact_id,
            ..
        } = *memories;

        // --- Direct reads ---
        println!("=== [11] Reads: fetch_memories + superseded_targets + fallback_candidates ===");
        let loaded = store
            .fetch_memories(
                scope,
                &[legacy_fact, current_fact, fact_a, pattern_id, artifact_id],
            )
            .await?;
        println!("fetch_memories (5 ids) -> {}", loaded.len());

        let superseded_set = store
            .superseded_targets_among_ids(scope, &[legacy_fact, current_fact, fact_a])
            .await?;
        println!(
            "superseded_targets_among_ids includes legacy_fact? {}",
            superseded_set.contains(&legacy_fact)
        );

        let fb = store
            .fallback_candidates(scope, Utc::now(), Some(LEX_SNIPPET), 32_i64)
            .await?;
        println!("fallback_candidates({LEX_SNIPPET}) -> {} rows", fb.len());

        println!(
            "lexical_overlap sample: {:.3}",
            lexical_overlap("porque memory", "We use porque memory for durable facts",),
        );
        Ok(())
    }

    pub(crate) async fn demo_cleanup(
        &self,
        memories: &SeededMemories,
        contra_id: Uuid,
    ) -> Result<(), PorqueMemoryError> {
        let Self { store, scope } = *self;

        let SeededMemories {
            fact_a, pattern_id, ..
        } = *memories;

        println!("=== [15] delete_memory_edge (Supports pattern->fact_a) ===");
        store
            .delete_memory_edge(scope, pattern_id, fact_a, MemoryEdgeType::Supports)
            .await?;
        let edges_after = store.fetch_memory_edges_touching(scope, fact_a).await?;
        println!(
            "fetch_memory_edges_touching(fact_a) after delete: {}",
            edges_after.len()
        );

        println!("=== [16] resolve_contradiction_record ===");
        store
            .resolve_contradiction_record(
                scope,
                contra_id,
                ContradictionResolve {
                    resolution: Some("demo resolved".into()),
                    state: "resolved".into(),
                },
            )
            .await?;
        Ok(())
    }
}
