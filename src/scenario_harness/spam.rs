use super::*;

pub(super) async fn spam_indexed_batch(
    harness: &Harness,
    stress_ids: &mut Vec<Uuid>,
    batch_tag: usize,
    count: usize,
) -> Result<(), PorqueMemoryError> {
    for i in 0..count {
        let seed = format!(
            "spam_{batch_tag}_{i}_porque_throughput_noise {}",
            harness.ctx_token
        );
        let emb = fake_embedding(&seed, harness.dims);
        let emb64: Vec<f64> = emb.iter().map(|x| f64::from(*x)).collect();
        let id = harness
            .store
            .upsert_memory(
                &harness.scope,
                UpsertMemory {
                    id: None,
                    content: format!(
                        "Stress noise fact {} throughput batch snapshot {seed}.",
                        harness.ctx_token
                    ),
                    summary: Some("spam".into()),
                    memory_type: MemoryType::Fact,
                    valid_from: Some(Utc::now()),
                    valid_until: None,
                    confidence: 0.82,
                    importance: (0.4_f32 + ((i % 7) as f32) * 0.06).clamp(0.0, 1.0),
                    applies_when: None,
                    projects: vec!["porque".into()],
                    domain: Some("infra".into()),
                    supersedes_id: None,
                    source_turn_id: None,
                    state: if i % 11 == 0 {
                        "restructuring".into()
                    } else {
                        "stable".into()
                    },
                    qdrant_payload: json!({ "embedding": emb64 }),
                    enqueue_index: true,
                },
            )
            .await?;
        stress_ids.push(id);
        const POOL_CAP: usize = 384;
        if stress_ids.len() > POOL_CAP {
            let drop_n = stress_ids.len() - POOL_CAP;
            stress_ids.drain(0..drop_n);
        }
    }
    drain_memory_outbox(harness.store.as_ref(), harness.vector.as_ref(), 256).await?;
    println!(
        "    ⊗ spam indexed batch tag={batch_tag} +{} rows · pool≈{}",
        count,
        stress_ids.len(),
    );
    Ok(())
}
