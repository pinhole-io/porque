//! Application state wired for HTTP and embedded use.

use std::sync::Arc;

use sqlx::postgres::PgPoolOptions;

use crate::artifacts::ArtifactStore;
use crate::config::PorqueConfig;
use crate::consolidation::spawn_scheduler;
use crate::embedder::{build_embedder, PorqueEmbedder};
use crate::graphiti::{build_graph_context, GraphContextSource};
use crate::llm::LlmClient;
use crate::storage::{
    LocalHotCache, LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex, PostgresMemoryStore,
    PostgresTurnStore, TurnStore,
};
use crate::turn::{FeedbackHandler, TurnEngine};
use crate::PorqueError;
use crate::PorqueMemoryError;

#[cfg(feature = "qdrant")]
use crate::storage::QdrantMemoryIndex;

#[derive(Clone)]
pub struct AppState {
    pub config: PorqueConfig,
    pub pool: sqlx::PgPool,
    pub memory_store: Arc<PostgresMemoryStore>,
    pub turn_store: Arc<dyn TurnStore>,
    pub artifact_store: ArtifactStore,
    pub turn_engine: Arc<TurnEngine>,
    pub feedback_handler: Arc<FeedbackHandler>,
    pub graph_context: Arc<dyn GraphContextSource>,
}

impl AppState {
    pub async fn build(config: PorqueConfig) -> Result<Self, PorqueError> {
        let pool = PgPoolOptions::new()
            .max_connections(10)
            .connect(&config.database_url)
            .await
            .map_err(|e| PorqueError::Memory(PorqueMemoryError::Database(e)))?;

        crate::run_migrations(&pool)
            .await
            .map_err(|e| PorqueError::Memory(PorqueMemoryError::Migrate(e)))?;

        let memory_store = Arc::new(PostgresMemoryStore::new(pool.clone()));
        let turn_store: Arc<dyn TurnStore> = Arc::new(PostgresTurnStore::new(pool.clone()));
        let artifact_store = ArtifactStore::new(pool.clone());

        let vector_index: Arc<dyn MemoryVectorIndex> = build_vector_index(&config).await?;
        let (hot_cache, warm_cache) = build_caches(&config).await?;

        let embedder: Arc<dyn PorqueEmbedder> = build_embedder(
            &config.embedder_kind,
            config.qdrant_dims,
            &config.openai_base_url,
            config.openai_api_key.as_deref(),
            &config.embedding_model,
        );

        // A host can own the visible turn while Porque uses the client only for distillation.
        let llm = if should_build_llm(config.turns_enabled, config.openai_api_key.is_some()) {
            Some(LlmClient::from_config(&config)?)
        } else {
            None
        };

        let graph_context = build_graph_context(&config);

        let turn_engine = Arc::new(TurnEngine::new(
            config.clone(),
            turn_store.clone(),
            memory_store.clone(),
            vector_index,
            hot_cache,
            warm_cache,
            embedder,
            llm,
            graph_context.clone(),
        ));

        let feedback_handler = Arc::new(FeedbackHandler::new(
            turn_store.clone(),
            memory_store.clone(),
        ));

        if config.consolidation_enabled {
            let _ = spawn_scheduler(PostgresMemoryStore::new(pool.clone()), pool.clone());
        }

        Ok(Self {
            config,
            pool,
            memory_store,
            turn_store,
            artifact_store,
            turn_engine,
            feedback_handler,
            graph_context,
        })
    }

    pub async fn readiness_check(&self) -> Result<(), PorqueError> {
        sqlx::query("SELECT 1")
            .execute(&self.pool)
            .await
            .map_err(|e| PorqueError::Memory(PorqueMemoryError::Database(e)))?;

        if self.config.graphiti_url.is_some() {
            self.graph_context
                .healthcheck()
                .await
                .map_err(PorqueError::GraphContext)?;
        }

        Ok(())
    }
}

fn should_build_llm(turns_enabled: bool, has_api_key: bool) -> bool {
    turns_enabled || has_api_key
}

async fn build_vector_index(
    config: &PorqueConfig,
) -> Result<Arc<dyn MemoryVectorIndex>, PorqueError> {
    #[cfg(feature = "qdrant")]
    if let Some(url) = &config.qdrant_url {
        let api_key = std::env::var("QDRANT_API_KEY").ok();
        let idx = QdrantMemoryIndex::connect(
            url,
            api_key.as_deref(),
            &config.qdrant_collection,
            config.qdrant_dims,
        )
        .await
        .map_err(PorqueError::Memory)?;
        idx.ensure_collection().await.map_err(PorqueError::Memory)?;
        return Ok(Arc::new(idx));
    }
    let _ = config;
    Ok(Arc::new(NoopVectorIndex::new(config.qdrant_dims)))
}

async fn build_caches(
    config: &PorqueConfig,
) -> Result<
    (
        Arc<dyn crate::storage::HotContextCache>,
        Option<Arc<dyn crate::storage::WarmPathBlobCache>>,
    ),
    PorqueError,
> {
    if let Some(url) = &config.redis_url {
        let hot = RedisHotCache::connect(url)
            .await
            .map_err(PorqueError::Memory)?;
        let warm = RedisWarmBlobCache::connect(url)
            .await
            .map_err(PorqueError::Memory)?;
        Ok((Arc::new(hot), Some(Arc::new(warm))))
    } else {
        Ok((
            Arc::new(LocalHotCache::default()),
            Some(Arc::new(LocalWarmBlobCache::new())),
        ))
    }
}

use crate::storage::{RedisHotCache, RedisWarmBlobCache};

#[cfg(test)]
mod tests {
    use super::should_build_llm;

    #[test]
    fn external_agent_key_enables_distillation_llm() {
        assert!(should_build_llm(false, true));
        assert!(!should_build_llm(false, false));
        assert!(should_build_llm(true, false));
    }
}
