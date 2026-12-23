//! Application state wired for HTTP and embedded use.

use std::sync::Arc;

use sqlx::postgres::PgPoolOptions;
use tokio::task::JoinHandle;

use crate::artifacts::ArtifactStore;
use crate::config::PorqueConfig;
use crate::consolidation::spawn_scheduler;
use crate::embedder::{build_embedder, PorqueEmbedder};
use crate::graphiti::{build_graph_context, GraphContextSource};
use crate::ideas::{
    IdeaResearcher, IdeaStore, IdeaTester, IdeasEngine, IdeasEngineConfig,
    PostgresIdeaMemoryReader, PostgresIdeaStore,
};
use crate::llm::LlmClient;
use crate::storage::{
    LocalHotCache, LocalWarmBlobCache, MemoryVectorIndex, NoopVectorIndex, PostgresMemoryStore,
    PostgresTurnStore, RedisHotCache, RedisWarmBlobCache, TurnStore,
};
use crate::turn::{FeedbackHandler, TurnEngine};
use crate::PorqueError;
use crate::PorqueMemoryError;

#[cfg(feature = "qdrant")]
use crate::storage::QdrantMemoryIndex;

struct SchedulerGuard(JoinHandle<()>);

impl Drop for SchedulerGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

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
    pub idea_store: Arc<PostgresIdeaStore>,
    pub idea_memory_reader: Arc<PostgresIdeaMemoryReader>,
    embedder: Arc<dyn PorqueEmbedder>,
    idea_llm: Option<Arc<LlmClient>>,
    scheduler_guard: Option<Arc<SchedulerGuard>>,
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
        let idea_store = Arc::new(PostgresIdeaStore::new(pool.clone()));
        idea_store
            .mark_active_runs_interrupted()
            .await
            .map_err(PorqueError::Memory)?;
        let idea_memory_reader = Arc::new(PostgresIdeaMemoryReader::new(memory_store.clone()));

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
        let idea_llm = if config.openai_api_key.is_some() {
            Some(Arc::new(LlmClient::from_config(&config)?))
        } else {
            None
        };

        let graph_context = build_graph_context(&config);

        let feedback_handler = Arc::new(FeedbackHandler::new(
            turn_store.clone(),
            memory_store.clone(),
            embedder.clone(),
        ));

        let turn_engine = Arc::new(TurnEngine::new(
            config.clone(),
            turn_store.clone(),
            memory_store.clone(),
            vector_index,
            hot_cache,
            warm_cache,
            embedder.clone(),
            llm,
            graph_context.clone(),
            feedback_handler.clone(),
        ));

        let scheduler_guard = if config.consolidation_enabled {
            Some(Arc::new(SchedulerGuard(spawn_scheduler(
                PostgresMemoryStore::new(pool.clone()),
                pool.clone(),
            ))))
        } else {
            None
        };

        Ok(Self {
            config,
            pool,
            memory_store,
            turn_store,
            artifact_store,
            turn_engine,
            feedback_handler,
            graph_context,
            idea_store,
            idea_memory_reader,
            embedder,
            idea_llm,
            scheduler_guard,
        })
    }

    /// Construct an [`IdeasEngine`] wired to host-provided researcher and sandbox tester adapters.
    pub fn ideas_engine(
        &self,
        researcher: Arc<dyn IdeaResearcher>,
        tester: Arc<dyn IdeaTester>,
    ) -> Result<IdeasEngine, PorqueError> {
        let model = self.idea_llm.clone().ok_or(PorqueError::TurnsDisabled)?;
        Ok(IdeasEngine {
            store: self.idea_store.clone(),
            memory_reader: self.idea_memory_reader.clone(),
            embedder: self.embedder.clone(),
            model,
            researcher,
            tester,
            config: IdeasEngineConfig::default(),
        })
    }

    #[must_use]
    pub fn has_scheduler(&self) -> bool {
        self.scheduler_guard.is_some()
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{should_build_llm, SchedulerGuard};

    #[test]
    fn external_agent_key_enables_distillation_llm() {
        assert!(should_build_llm(false, true));
        assert!(!should_build_llm(false, false));
        assert!(should_build_llm(true, false));
    }

    #[tokio::test]
    async fn scheduler_guard_aborts_on_final_drop() {
        let (tx, mut rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _hold = tx;
            std::future::pending::<()>().await;
        });
        let guard = Arc::new(SchedulerGuard(handle));
        let clone = Arc::clone(&guard);
        drop(guard);
        tokio::task::yield_now().await;
        assert!(
            matches!(
                rx.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            ),
            "task stays alive while a clone remains"
        );

        drop(clone);
        assert!(rx.await.is_err(), "task aborts when final clone drops");
    }
}
