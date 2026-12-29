use super::*;

impl IdeasEngine {
    pub(super) async fn run_blind_drafts(
        &self,
        ctx: &mut RunContext,
        past_ideas: &[IdeaRecord],
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        ctx.stage = IdeaRunStage::BlindDrafts;
        self.flush_progress(ctx, false, None).await?;
        tracing::info!(
            run_id = %ctx.run_id,
            past_ideas = past_ideas.len(),
            "stage blind_drafts starting"
        );
        let mut blind_batches = Vec::with_capacity(3);
        let mut blind_pool = Vec::new();
        for angle in [
            "conventional practical improvements",
            "architectural or systems rethink",
            "unconventional cross-disciplinary leap",
        ] {
            if ctx.counts.model_calls >= self.config.max_model_calls {
                break;
            }
            let candidates = self.call_blind_draft(ctx, angle).await?;
            tracing::info!(
                run_id = %ctx.run_id,
                angle = angle,
                candidates = candidates.len(),
                model_calls = ctx.counts.model_calls,
                "blind draft angle complete"
            );
            blind_pool.extend(candidates.clone());
            blind_batches.push(candidates);
        }
        ctx.obvious_list = extract_obvious_list(&blind_batches);
        Ok(blind_pool)
    }

    pub(super) async fn run_memory_draft(
        &self,
        ctx: &mut RunContext,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        ctx.stage = IdeaRunStage::MemoryDraft;
        self.flush_progress(ctx, false, None).await?;
        let memory_slices = self
            .memory_reader
            .read_slices(&ctx.scope, &ctx.topic)
            .await?;
        let mut memory_pool = Vec::new();
        if (!memory_slices.related.is_empty()
            || !memory_slices.contested.is_empty()
            || !memory_slices.distant.is_empty())
            && ctx.counts.model_calls < self.config.max_model_calls
        {
            let block = memory_slices.to_untrusted_prompt_block();
            memory_pool = self.call_memory_draft(ctx, &block).await?;
        }
        tracing::info!(
            run_id = %ctx.run_id,
            obvious_phrases = ctx.obvious_list.len(),
            memory_related = memory_slices.related.len(),
            memory_contested = memory_slices.contested.len(),
            memory_distant = memory_slices.distant.len(),
            memory_drafts = memory_pool.len(),
            "stage memory_draft complete"
        );
        Ok(memory_pool)
    }

    pub(super) async fn select_final_ideas(
        &self,
        ctx: &mut RunContext,
        survivors: Vec<SurvivingCandidate>,
    ) -> Result<Vec<IdeaRecord>, IdeaError> {
        ctx.stage = IdeaRunStage::Selecting;
        self.flush_progress(ctx, false, None).await?;
        tracing::info!(
            run_id = %ctx.run_id,
            survivors = survivors.len(),
            "stage selecting final ideas"
        );

        let selected_indices = select_final_indices(
            &survivors,
            self.config.min_final_ideas,
            self.config.max_final_ideas,
        );
        let selected_set: HashSet<usize> = selected_indices.into_iter().collect();

        let mut selected_records = Vec::new();
        for (idx, item) in survivors.into_iter().enumerate() {
            if selected_set.contains(&idx) {
                let rec = self
                    .store
                    .insert_idea(
                        &ctx.scope,
                        NewIdeaRecord {
                            run_id: ctx.run_id,
                            claim: item.draft.claim,
                            mechanism: item.draft.mechanism,
                            is_wild: item.draft.is_wild,
                            is_code: item.draft.is_code,
                            novelty_rationale: item.draft.novelty_rationale,
                            sources: item.sources,
                            closest_match: item.closest_match,
                            status: IdeaStatus::Selected,
                            rejection_reason: None,
                            test_status: item.test_status,
                            evidence: item.evidence,
                            embedding: item.embedding,
                        },
                    )
                    .await?;
                selected_records.push(rec);
            } else {
                let rec = self
                    .store
                    .insert_idea(
                        &ctx.scope,
                        NewIdeaRecord {
                            run_id: ctx.run_id,
                            claim: item.draft.claim,
                            mechanism: item.draft.mechanism,
                            is_wild: item.draft.is_wild,
                            is_code: item.draft.is_code,
                            novelty_rationale: item.draft.novelty_rationale,
                            sources: item.sources,
                            closest_match: item.closest_match,
                            status: IdeaStatus::Rejected,
                            rejection_reason: Some("not selected in final 3-5".to_string()),
                            test_status: item.test_status,
                            evidence: item.evidence,
                            embedding: item.embedding,
                        },
                    )
                    .await?;
                ctx.recorded_ideas.push(rec);
            }
        }

        Ok(selected_records)
    }
}
