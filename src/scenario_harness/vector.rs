use super::*;

pub(super) async fn build_vector_index(
    run_scope: Uuid,
) -> Result<Arc<dyn MemoryVectorIndex + Send + Sync>, PorqueMemoryError> {
    #[cfg(feature = "qdrant")]
    {
        if let Ok(url) = std::env::var("QDRANT_URL").map(|s| s.trim().to_owned()) {
            if !url.is_empty() {
                let collection = std::env::var("QDRANT_COLLECTION")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("porque_agent_demo_{:x}", run_scope.as_u128()));
                let dims: usize = std::env::var("QDRANT_DIMS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4);

                println!(
                    "Connecting QDRANT_URL={} QDRANT_COLLECTION={}",
                    url.trim(),
                    collection
                );
                let api_key = std::env::var("QDRANT_API_KEY")
                    .ok()
                    .filter(|k| !k.is_empty());

                let idx =
                    QdrantMemoryIndex::connect(url.trim(), api_key.as_deref(), collection, dims)
                        .await?;
                idx.ensure_collection().await?;
                return Ok(Arc::new(idx));
            }
        }
    }

    let _ = run_scope;

    Ok(Arc::new(NoopVectorIndex::new(
        std::env::var("QDRANT_DIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4),
    )))
}
