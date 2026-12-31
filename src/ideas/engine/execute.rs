use super::*;

impl IdeasEngine {
    /// Run a complete ideas generation session synchronously and return the final [`IdeaRunView`].
    pub async fn run_ideas(
        &self,
        scope: &AgentScope,
        topic: &str,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<IdeaRunView, IdeaError> {
        let topic = validate_topic_and_embeddings(topic, self.embedder.as_ref()).await?;
        let run = self.store.create_run(scope, &topic, None).await?;
        self.execute_run(scope, run, cancel).await
    }

    /// Validate embeddings, create the run row immediately, and spawn the engine in the background.
    pub async fn start_background(
        &self,
        scope: AgentScope,
        topic: &str,
    ) -> Result<SpawnedIdeaRun, IdeaError> {
        let topic = validate_topic_and_embeddings(topic, self.embedder.as_ref()).await?;
        let run = self.store.create_run(&scope, &topic, None).await?;
        let run_clone = run.clone();
        let engine = self.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel);
        let handle = tokio::spawn(async move {
            engine
                .execute_run(&scope, run_clone, Some(cancel_task))
                .await
        });
        Ok(SpawnedIdeaRun {
            run,
            handle,
            cancel,
        })
    }

    /// Execute an already-created run record.
    pub async fn execute_run(
        &self,
        scope: &AgentScope,
        run: IdeaRunRecord,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<IdeaRunView, IdeaError> {
        let run_id = run.id;
        let topic = run.topic.clone();
        let started_at = Instant::now();
        let mut ctx = RunContext::new(scope.clone(), run_id, topic.clone());
        self.seed_followup_context(&mut ctx, &run).await?;
        tracing::info!(
            run_id = %run_id,
            scope = ?scope,
            topic = %topic,
            max_rounds = self.config.max_rounds,
            max_model_calls = self.config.max_model_calls,
            "ideas run started"
        );

        let outcome = self.run_stages(&mut ctx, cancel).await;
        match outcome {
            Ok(ideas) => {
                ctx.stage = IdeaRunStage::Complete;
                self.flush_progress(&ctx, true, None).await?;
                tracing::info!(
                    run_id = %run_id,
                    elapsed_ms = started_at.elapsed().as_millis(),
                    selected = ideas.len(),
                    rounds = ctx.counts.rounds_completed,
                    model_calls = ctx.counts.model_calls,
                    drafts_generated = ctx.counts.drafts_generated,
                    filtered_out = ctx.counts.filtered_out,
                    prior_work_rejected = ctx.counts.prior_work_rejected,
                    tests_run = ctx.counts.tests_run,
                    incomplete_prior_work = ctx.incomplete_prior_work,
                    "ideas run completed"
                );
                let final_run = self
                    .store
                    .get_run(scope, run_id)
                    .await?
                    .unwrap_or_else(|| ctx.snapshot_run(run.created_at));
                Ok(IdeaRunView {
                    run: final_run,
                    ideas,
                })
            }
            Err(err) => {
                let is_cancel = matches!(err, IdeaError::Cancelled);
                ctx.stage = if is_cancel {
                    IdeaRunStage::Interrupted
                } else {
                    IdeaRunStage::Failed
                };
                tracing::warn!(
                    run_id = %run_id,
                    stage = ctx.stage.as_str(),
                    elapsed_ms = started_at.elapsed().as_millis(),
                    model_calls = ctx.counts.model_calls,
                    error = %err,
                    "ideas run ended early"
                );
                let _ = self.flush_progress(&ctx, true, Some(err.to_string())).await;
                Err(err)
            }
        }
    }
}
