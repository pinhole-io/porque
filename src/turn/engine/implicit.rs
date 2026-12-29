use super::*;

impl TurnEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: PorqueConfig,
        turn_store: Arc<dyn TurnStore>,
        memory_store: Arc<PostgresMemoryStore>,
        vector_index: Arc<dyn MemoryVectorIndex>,
        hot_cache: Arc<dyn HotContextCache>,
        warm_cache: Option<Arc<dyn WarmPathBlobCache>>,
        embedder: Arc<dyn PorqueEmbedder>,
        llm: Option<LlmClient>,
        graph_context: Arc<dyn GraphContextSource>,
        feedback: Arc<FeedbackHandler>,
    ) -> Self {
        let system_one = SystemOneClient::from_config(&config);
        let idea_store: Arc<dyn IdeaStore> =
            Arc::new(PostgresIdeaStore::new(memory_store.pool().clone()));
        Self {
            config,
            turn_store,
            memory_store,
            vector_index,
            hot_cache,
            warm_cache,
            embedder,
            llm,
            system_one,
            graph_context,
            feedback,
            idea_store,
        }
    }

    /// Override the idea store (primarily for unit tests).
    #[must_use]
    pub fn with_idea_store(mut self, idea_store: Arc<dyn IdeaStore>) -> Self {
        self.idea_store = idea_store;
        self
    }

    pub(super) fn build_retriever(&self) -> MemoryRetriever {
        let retriever = if let Some(warm) = &self.warm_cache {
            MemoryRetriever::with_warm(
                self.memory_store.clone(),
                self.vector_index.clone(),
                self.hot_cache.clone(),
                warm.clone(),
            )
        } else {
            MemoryRetriever::new(
                self.memory_store.clone(),
                self.vector_index.clone(),
                self.hot_cache.clone(),
            )
        };
        retriever.with_system_one(self.system_one.clone())
    }

    pub(super) async fn implicit_signal(
        &self,
        recent: &[TurnRecord],
        input: &str,
    ) -> Option<ImplicitSignal> {
        let previous = recent
            .iter()
            .rev()
            .find_map(|turn| turn.response.as_deref());
        classify_interaction(self.system_one.as_ref(), previous.unwrap_or(""), input).await
    }

    pub(super) async fn record_implicit(
        &self,
        scope: &AgentScope,
        session_id: Uuid,
        turn_id: Uuid,
        implicit: Option<ImplicitSignal>,
    ) {
        let Some(found) = implicit else {
            return;
        };
        if let Err(error) = self
            .feedback
            .record_signal(scope, found.into_request(session_id, turn_id))
            .await
        {
            tracing::warn!(%error, "interaction signal skipped");
        }
    }
}
