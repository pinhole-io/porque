use super::*;

/// Shared by rows so `RetrieveOpts::lexical_fallback_snippet` can pull a wide candidate set.
pub(crate) const LEX_SNIPPET: &str = "example_layer_demo_fb";

pub(crate) async fn build_vector_index(
) -> Result<Arc<dyn MemoryVectorIndex + Send + Sync>, PorqueMemoryError> {
    #[cfg(feature = "qdrant")]
    {
        if let Ok(url) = std::env::var("QDRANT_URL").map(|s| s.trim().to_owned()) {
            if !url.is_empty() {
                let collection =
                    std::env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "porque_mem_demo".into());
                let dims: usize = std::env::var("QDRANT_DIMS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4);

                println!("Connecting QDRANT_URL={}", url.trim());
                let api_key = std::env::var("QDRANT_API_KEY")
                    .ok()
                    .filter(|k| !k.is_empty());

                let idx =
                    QdrantMemoryIndex::connect(url.trim(), api_key.as_deref(), collection, dims)
                        .await?;
                idx.ensure_collection().await?;
                println!("Qdrant ensure_collection OK");

                return Ok(Arc::new(idx));
            }
        }
    }

    println!("Using NoopVectorIndex dims=4 (set QDRANT_URL for live Qdrant)");
    Ok(Arc::new(NoopVectorIndex::new(4)))
}
