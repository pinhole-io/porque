//! Call [`QdrantMemoryIndex::ensure_collection`] against a running Qdrant cluster.
//!
//! ```text
//! export QDRANT_URL=http://127.0.0.1:6334
//! export QDRANT_COLLECTION=porque_mem_demo
//! export QDRANT_DIMS=4
//! cargo run --example qdrant_bootstrap_demo
//! ```
//!
//! For the full memory layer (Postgres, retrieval, outbox, optional Redis/Qdrant), use
//! `memory_layer_demo` instead.
#[cfg(not(feature = "qdrant"))]
fn main() {
    eprintln!("Rebuild with default features (`qdrant` enabled): cargo run --example qdrant_bootstrap_demo");
}

#[cfg(feature = "qdrant")]
#[tokio::main]
async fn main() {
    match run().await {
        Ok(()) => {}
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

#[cfg(feature = "qdrant")]
async fn run() -> Result<(), porque::PorqueMemoryError> {
    let url = std::env::var("QDRANT_URL").map_err(|_| {
        porque::PorqueMemoryError::InvalidState(
            "set QDRANT_URL (gRPC, e.g. http://localhost:6334)".into(),
        )
    })?;

    if url.trim().is_empty() {
        return Err(porque::PorqueMemoryError::InvalidState(
            "QDRANT_URL empty".into(),
        ));
    }

    let collection =
        std::env::var("QDRANT_COLLECTION").unwrap_or_else(|_| "porque_mem_demo".into());
    let dims: usize = std::env::var("QDRANT_DIMS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let api_key = std::env::var("QDRANT_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());

    println!(
        "Connecting QDRANT_URL={} collection={} dims={}",
        url.trim(),
        collection,
        dims
    );

    let idx = porque::storage::QdrantMemoryIndex::connect(
        url.trim(),
        api_key.as_deref(),
        collection,
        dims,
    )
    .await?;

    idx.ensure_collection().await?;
    println!("ensure_collection completed successfully.");
    Ok(())
}
