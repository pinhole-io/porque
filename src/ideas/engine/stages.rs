use super::pool::map_bounded;
use super::*;

const BLIND_ANGLES: [&str; 3] = [
    "conventional practical improvements",
    "architectural or systems rethink",
    "unconventional cross-disciplinary leap",
];

pub(super) struct MemoryDraftOutcome {
    pub drafts: Vec<DraftCandidate>,
    pub trace_block: String,
    pub related: usize,
    pub contested: usize,
    pub distant: usize,
    pub used_model_call: bool,
}

impl IdeasEngine {
    pub(super) async fn run_blind_drafts(
        &self,
        ctx: &mut RunContext,
        past_ideas: &[IdeaRecord],
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        ctx.stage = IdeaRunStage::BlindDrafts;
        self.flush_progress(ctx, false, None).await?;
        tracing::info!(
            run_id = %ctx.run_id,
            past_ideas = past_ideas.len(),
            "stage blind_drafts starting"
        );
        let remaining = self
            .config
            .max_model_calls
            .saturating_sub(ctx.counts.model_calls) as usize;
        let angles: Vec<String> = BLIND_ANGLES
            .iter()
            .take(remaining)
            .map(|angle| (*angle).to_string())
            .collect();
        let engine = self.clone();
        let topic = ctx.topic.clone();
        let decomposition = ctx.prompt_block();
        let batches = map_bounded(
            angles,
            self.config.max_parallel_jobs,
            cancel,
            move |angle| {
                let engine = engine.clone();
                let topic = topic.clone();
                let decomposition = decomposition.clone();
                async move {
                    let candidates = engine
                        .call_blind_draft(&topic, &decomposition, &angle)
                        .await?;
                    Ok((angle, candidates))
                }
            },
        )
        .await?;
        ctx.counts.model_calls += u32::try_from(batches.len()).unwrap_or(0);

        let mut ordered = batches;
        ordered.sort_by_key(|(angle, _)| {
            BLIND_ANGLES
                .iter()
                .position(|known| known == angle)
                .unwrap_or(usize::MAX)
        });
        let mut blind_batches = Vec::with_capacity(ordered.len());
        let mut blind_pool = Vec::new();
        for (angle, candidates) in ordered {
            tracing::info!(
                run_id = %ctx.run_id,
                angle = angle.as_str(),
                candidates = candidates.len(),
                model_calls = ctx.counts.model_calls,
                "blind draft angle complete"
            );
            for cand in &candidates {
                ctx.push_trace("blind_draft", &format!("{} {}", cand.claim, cand.mechanism));
            }
            blind_pool.extend(candidates.clone());
            blind_batches.push(candidates);
        }
        ctx.obvious_list = extract_obvious_list(&blind_batches);
        Ok(blind_pool)
    }

    pub(super) async fn draft_memory_detached(
        &self,
        scope: &AgentScope,
        topic: &str,
        decomposition_block: &str,
        allow_model_call: bool,
    ) -> Result<MemoryDraftOutcome, IdeaError> {
        let memory_slices = self.memory_reader.read_slices(scope, topic).await?;
        let block = memory_slices.to_untrusted_prompt_block();
        let mut drafts = Vec::new();
        let mut used_model_call = false;
        if allow_model_call
            && (!memory_slices.related.is_empty()
                || !memory_slices.contested.is_empty()
                || !memory_slices.distant.is_empty())
        {
            used_model_call = true;
            drafts = self
                .call_memory_draft(topic, decomposition_block, &block)
                .await?;
        }
        Ok(MemoryDraftOutcome {
            drafts,
            trace_block: block,
            related: memory_slices.related.len(),
            contested: memory_slices.contested.len(),
            distant: memory_slices.distant.len(),
            used_model_call,
        })
    }

    pub(super) fn absorb_memory_draft(
        &self,
        ctx: &mut RunContext,
        outcome: MemoryDraftOutcome,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        if !outcome.trace_block.is_empty() {
            ctx.push_trace("memory_slices", &outcome.trace_block);
        }
        if outcome.used_model_call {
            ctx.counts.model_calls += 1;
        }
        for cand in &outcome.drafts {
            ctx.push_trace(
                "memory_draft",
                &format!("{} {}", cand.claim, cand.mechanism),
            );
        }
        tracing::info!(
            run_id = %ctx.run_id,
            obvious_phrases = ctx.obvious_list.len(),
            memory_related = outcome.related,
            memory_contested = outcome.contested,
            memory_distant = outcome.distant,
            memory_drafts = outcome.drafts.len(),
            "stage memory_draft complete"
        );
        Ok(outcome.drafts)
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
                            parent_idea_id: ctx.parent_idea_id,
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
                            parent_idea_id: ctx.parent_idea_id,
                        },
                    )
                    .await?;
                ctx.recorded_ideas.push(rec);
            }
        }

        Ok(selected_records)
    }
}
