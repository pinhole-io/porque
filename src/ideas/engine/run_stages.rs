use super::pool::map_bounded;
use super::*;

struct ResearchJobResult {
    request: ResearchPassRequest,
    output: ResearchPassOutput,
}

struct ResearchWave<'a> {
    topic: &'a str,
    decomposition: &'a IdeaDecomposition,
    seed_notes: &'a str,
    covered_facets: &'a HashSet<String>,
    round: u32,
    round_feedback: &'a str,
    cancel: Option<Arc<AtomicBool>>,
    include_all_facets: bool,
}

type VerifiedCandidate = (
    DraftCandidate,
    Vec<IdeaSource>,
    Option<ClosestMatch>,
    Vec<f32>,
);

impl IdeasEngine {
    pub(super) async fn run_stages(
        &self,
        ctx: &mut RunContext,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<IdeaRecord>, IdeaError> {
        let mut past_ideas = self.store.list_recent_ideas(&ctx.scope, 100).await?;
        if let Some(parent_id) = ctx.parent_idea_id {
            if !past_ideas.iter().any(|idea| idea.id == parent_id) {
                if let Some(parent) = self.store.get_idea(&ctx.scope, parent_id).await? {
                    past_ideas.insert(0, parent);
                }
            }
        }
        let check_cancel = |cancel: &Option<Arc<AtomicBool>>| {
            if cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                Err(IdeaError::Cancelled)
            } else {
                Ok(())
            }
        };

        check_cancel(&cancel)?;
        self.run_decomposition(ctx).await?;

        check_cancel(&cancel)?;
        let research_engine = self.clone();
        let research_topic = ctx.topic.clone();
        let research_decomposition = ctx.decomposition.clone();
        let research_seed = ctx.seed_notes.clone();
        let research_cancel = cancel.clone();
        let research_task = tokio::spawn(async move {
            research_engine
                .execute_research_jobs(ResearchWave {
                    topic: &research_topic,
                    decomposition: &research_decomposition,
                    seed_notes: &research_seed,
                    covered_facets: &HashSet::new(),
                    round: 1,
                    round_feedback: "",
                    cancel: research_cancel,
                    include_all_facets: true,
                })
                .await
        });

        let (blind_pool, mut memory_pool) = self
            .run_blind_and_memory(ctx, &past_ideas, cancel.clone())
            .await?;
        let first_research = research_task
            .await
            .map_err(|err| IdeaError::Model(format!("research wave join failed: {err}")))??;
        self.absorb_research_results(ctx, &first_research);

        let mut round_feedback = String::new();
        for cand in &blind_pool {
            round_feedback.push_str(&format!(
                "- Avoid repeating unresearched blind idea: {}\n",
                cand.claim
            ));
        }
        let mut survivors: Vec<SurvivingCandidate> = Vec::new();
        let mut seen_candidates: Vec<(String, Vec<f32>)> = Vec::new();
        let max_rounds = self.config.max_rounds.max(1);
        let mut pending_research = Some(first_research);

        for round in 1..=max_rounds {
            check_cancel(&cancel)?;
            if ctx.counts.model_calls >= self.config.max_model_calls {
                break;
            }

            ctx.stage = IdeaRunStage::Research;
            self.flush_progress(ctx, false, None).await?;
            tracing::info!(
                run_id = %ctx.run_id,
                round = round,
                max_rounds = max_rounds,
                model_calls = ctx.counts.model_calls,
                "round research stage starting"
            );

            let mut round_drafts: Vec<(DraftCandidate, Vec<IdeaSource>)> = Vec::new();
            if round == 1 {
                for cand in memory_pool.drain(..) {
                    round_drafts.push((cand, Vec::new()));
                }
            }
            round_drafts.append(&mut ctx.pending_spark_drafts);

            let research_results = if let Some(existing) = pending_research.take() {
                existing
            } else {
                let results = self
                    .execute_research_jobs(ResearchWave {
                        topic: &ctx.topic,
                        decomposition: &ctx.decomposition,
                        seed_notes: &ctx.seed_notes,
                        covered_facets: &ctx.covered_facets,
                        round,
                        round_feedback: &round_feedback,
                        cancel: cancel.clone(),
                        include_all_facets: false,
                    })
                    .await?;
                self.absorb_research_results(ctx, &results);
                results
            };

            let drafted = self
                .draft_research_results(ctx, research_results, &round_feedback, cancel.clone())
                .await?;
            for (_origin, drafts, sources) in drafted {
                for draft in drafts {
                    round_drafts.push((draft, sources.clone()));
                }
            }

            let assigned_claims: Vec<String> = round_drafts
                .iter()
                .map(|(cand, _)| cand.claim.clone())
                .collect();
            let mut sparks = self
                .harvest_sparks(ctx, &assigned_claims, &past_ideas, 0)
                .await?;
            let spark_drafts = self
                .investigate_sparks(ctx, &mut sparks, round, &round_feedback, 0, cancel.clone())
                .await?;
            ctx.sparks.extend(sparks);
            round_drafts.extend(spark_drafts);
            if self.config.max_spark_depth > 0 {
                let followup_claims: Vec<String> = round_drafts
                    .iter()
                    .map(|(cand, _)| cand.claim.clone())
                    .collect();
                let mut deeper = self
                    .harvest_sparks(ctx, &followup_claims, &past_ideas, 1)
                    .await?;
                let deeper_drafts = self
                    .investigate_sparks(ctx, &mut deeper, round, &round_feedback, 1, cancel.clone())
                    .await?;
                ctx.sparks.extend(deeper);
                round_drafts.extend(deeper_drafts);
            }
            ctx.counts.drafts_generated += u32::try_from(round_drafts.len()).unwrap_or(0);

            ctx.stage = IdeaRunStage::Filtering;
            self.flush_progress(ctx, false, None).await?;
            let round_draft_count = round_drafts.len();
            let filtered_candidates = self
                .filter_round_candidates(
                    ctx,
                    round_drafts,
                    &past_ideas,
                    &mut seen_candidates,
                    &mut round_feedback,
                    cancel.clone(),
                )
                .await?;
            let structural_passed = filtered_candidates.len();

            let surviving_after_llm = if !filtered_candidates.is_empty()
                && ctx.counts.model_calls < self.config.max_model_calls
            {
                self.call_novelty_filter(ctx, filtered_candidates, &past_ideas, &mut round_feedback)
                    .await?
            } else {
                filtered_candidates
            };
            tracing::info!(
                run_id = %ctx.run_id,
                round = round,
                drafts_in = round_draft_count,
                structural_passed = structural_passed,
                novelty_survivors = surviving_after_llm.len(),
                model_calls = ctx.counts.model_calls,
                "stage filtering complete"
            );

            ctx.stage = IdeaRunStage::PriorWork;
            self.flush_progress(ctx, false, None).await?;
            let verified_round = self
                .verify_prior_work_parallel(
                    ctx,
                    surviving_after_llm,
                    &mut round_feedback,
                    cancel.clone(),
                )
                .await?;

            ctx.stage = IdeaRunStage::Testing;
            self.flush_progress(ctx, false, None).await?;
            let added_this_round = self
                .test_verified_candidates(
                    ctx,
                    verified_round,
                    &mut survivors,
                    &mut round_feedback,
                    cancel.clone(),
                )
                .await?;

            let late_claims: Vec<String> = survivors
                .iter()
                .map(|item| item.draft.claim.clone())
                .collect();
            let mut late_sparks = self
                .harvest_sparks(ctx, &late_claims, &past_ideas, 0)
                .await?;
            let late_drafts = self
                .investigate_sparks(
                    ctx,
                    &mut late_sparks,
                    round,
                    &round_feedback,
                    0,
                    cancel.clone(),
                )
                .await?;
            ctx.pending_spark_drafts.extend(late_drafts);
            ctx.sparks.extend(late_sparks);

            ctx.counts.rounds_completed = round;
            self.flush_progress(ctx, false, None).await?;
            tracing::info!(
                run_id = %ctx.run_id,
                round = round,
                added_this_round = added_this_round,
                total_survivors = survivors.len(),
                model_calls = ctx.counts.model_calls,
                "round complete"
            );

            if added_this_round == 0 || survivors.len() >= self.config.max_final_ideas * 2 {
                break;
            }
        }

        if !ctx.pending_spark_drafts.is_empty()
            && ctx.counts.model_calls < self.config.max_model_calls
        {
            check_cancel(&cancel)?;
            let leftover = std::mem::take(&mut ctx.pending_spark_drafts);
            ctx.stage = IdeaRunStage::Filtering;
            self.flush_progress(ctx, false, None).await?;
            let filtered_candidates = self
                .filter_round_candidates(
                    ctx,
                    leftover,
                    &past_ideas,
                    &mut seen_candidates,
                    &mut round_feedback,
                    cancel.clone(),
                )
                .await?;
            let surviving_after_llm = if !filtered_candidates.is_empty()
                && ctx.counts.model_calls < self.config.max_model_calls
            {
                self.call_novelty_filter(ctx, filtered_candidates, &past_ideas, &mut round_feedback)
                    .await?
            } else {
                filtered_candidates
            };
            ctx.stage = IdeaRunStage::PriorWork;
            self.flush_progress(ctx, false, None).await?;
            let verified_round = self
                .verify_prior_work_parallel(
                    ctx,
                    surviving_after_llm,
                    &mut round_feedback,
                    cancel.clone(),
                )
                .await?;
            ctx.stage = IdeaRunStage::Testing;
            self.flush_progress(ctx, false, None).await?;
            self.test_verified_candidates(
                ctx,
                verified_round,
                &mut survivors,
                &mut round_feedback,
                cancel.clone(),
            )
            .await?;
        }

        self.select_final_ideas(ctx, survivors).await
    }

    async fn run_blind_and_memory(
        &self,
        ctx: &mut RunContext,
        past_ideas: &[IdeaRecord],
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<DraftCandidate>, Vec<DraftCandidate>), IdeaError> {
        let memory_engine = self.clone();
        let memory_scope = ctx.scope.clone();
        let memory_topic = ctx.topic.clone();
        let memory_decomposition = ctx.prompt_block();
        let allow_memory_call = ctx.counts.model_calls < self.config.max_model_calls;
        let memory_task = tokio::spawn(async move {
            memory_engine
                .draft_memory_detached(
                    &memory_scope,
                    &memory_topic,
                    &memory_decomposition,
                    allow_memory_call,
                )
                .await
        });
        let blind_pool = self.run_blind_drafts(ctx, past_ideas, cancel).await?;
        let memory_outcome = memory_task
            .await
            .map_err(|err| IdeaError::Model(format!("memory draft join failed: {err}")))??;
        let memory_pool = self.absorb_memory_draft(ctx, memory_outcome)?;
        Ok((blind_pool, memory_pool))
    }

    async fn execute_research_jobs(
        &self,
        wave: ResearchWave<'_>,
    ) -> Result<Vec<ResearchJobResult>, IdeaError> {
        let mut jobs = Vec::new();
        let prior_notes = format!(
            "{}\n{}\n{}",
            wave.decomposition.to_untrusted_prompt_block(),
            wave.seed_notes,
            wave.round_feedback
        );
        for pass in ResearchPassKind::all() {
            jobs.push(ResearchPassRequest::global(
                pass,
                wave.topic.to_string(),
                wave.round,
                prior_notes.clone(),
            ));
        }
        for facet in &wave.decomposition.facets {
            if !wave.include_all_facets && wave.covered_facets.contains(&facet.id) {
                continue;
            }
            jobs.push(ResearchPassRequest {
                pass: ResearchPassKind::Topic,
                topic: wave.topic.to_string(),
                facet_id: Some(facet.id.clone()),
                facet_question: Some(facet.question.clone()),
                spark_query: None,
                round: wave.round,
                prior_notes: prior_notes.clone(),
            });
        }

        let engine = self.clone();
        map_bounded(
            jobs,
            self.config.max_parallel_research,
            wave.cancel,
            move |request| {
                let engine = engine.clone();
                async move {
                    let output = engine.researcher.research_pass(&request).await?;
                    Ok(ResearchJobResult { request, output })
                }
            },
        )
        .await
    }

    fn absorb_research_results(&self, ctx: &mut RunContext, results: &[ResearchJobResult]) {
        for result in results {
            ctx.record_query(&result.output.query);
            ctx.record_sources(&result.output.sources);
            let label = result
                .request
                .facet_id
                .as_deref()
                .map(|id| format!("research:facet:{id}"))
                .unwrap_or_else(|| format!("research:{}", result.request.pass.as_str()));
            ctx.push_trace(
                &label,
                &format!(
                    "query: {}\n{}\nsources: {}",
                    result.output.query,
                    result.output.notes,
                    result
                        .output
                        .sources
                        .iter()
                        .map(|src| format!("{} ({})", src.title, src.url))
                        .collect::<Vec<_>>()
                        .join("; ")
                ),
            );
        }
    }

    async fn draft_research_results(
        &self,
        ctx: &mut RunContext,
        results: Vec<ResearchJobResult>,
        round_feedback: &str,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<(String, Vec<DraftCandidate>, Vec<IdeaSource>)>, IdeaError> {
        let remaining = self
            .config
            .max_model_calls
            .saturating_sub(ctx.counts.model_calls) as usize;
        let jobs: Vec<ResearchJobResult> = results.into_iter().take(remaining).collect();
        let engine = self.clone();
        let topic = ctx.topic.clone();
        let decomposition = ctx.prompt_block();
        let obvious = ctx.obvious_list.clone();
        let feedback = round_feedback.to_string();
        let drafted = map_bounded(jobs, self.config.max_parallel_jobs, cancel, move |job| {
            let engine = engine.clone();
            let topic = topic.clone();
            let decomposition = decomposition.clone();
            let obvious = obvious.clone();
            let feedback = feedback.clone();
            async move {
                let mut drafts = engine
                    .call_research_draft(super::draft::ResearchDraftInput {
                        topic: &topic,
                        decomposition_block: &decomposition,
                        pass: job.request.pass,
                        notes: &job.output.notes,
                        sources: &job.output.sources,
                        obvious_list: &obvious,
                        round_feedback: &feedback,
                    })
                    .await?;
                let origin = job
                    .request
                    .facet_id
                    .as_ref()
                    .map(|id| format!("facet:{id}"))
                    .unwrap_or_else(|| job.request.pass.as_str().to_string());
                for draft in &mut drafts {
                    draft.origin = origin.clone();
                }
                Ok((origin, drafts, job.output.sources))
            }
        })
        .await?;
        ctx.counts.model_calls += u32::try_from(drafted.len()).unwrap_or(0);
        for (origin, drafts, _) in &drafted {
            for draft in drafts {
                ctx.push_trace(
                    &format!("draft:{origin}"),
                    &format!("{} {}", draft.claim, draft.mechanism),
                );
            }
        }
        Ok(drafted)
    }

    async fn filter_round_candidates(
        &self,
        ctx: &mut RunContext,
        round_drafts: Vec<(DraftCandidate, Vec<IdeaSource>)>,
        past_ideas: &[IdeaRecord],
        seen_candidates: &mut Vec<(String, Vec<f32>)>,
        round_feedback: &mut String,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)>, IdeaError> {
        let engine = self.clone();
        let embedded = map_bounded(
            round_drafts,
            self.config.max_parallel_jobs,
            cancel,
            move |(cand, sources)| {
                let engine = engine.clone();
                async move {
                    let text = format!("{} {}", cand.claim, cand.mechanism);
                    let emb = engine.embed_non_zero(&text).await?;
                    Ok((cand, sources, emb, text))
                }
            },
        )
        .await?;

        let mut filtered_candidates = Vec::new();
        for (cand, pass_sources, emb, text) in embedded {
            if ctx.parent_idea_id.is_some()
                && parent_claim_restatement(&cand.claim, &ctx.parent_claim)
            {
                let reason = format!("restates parent claim: {}", ctx.parent_claim);
                ctx.counts.filtered_out += 1;
                round_feedback.push_str(&format!("- Rejected ({reason}): {}\n", cand.claim));
                ctx.push_trace("filter_reject", &format!("{} ({reason})", cand.claim));
                self.persist_rejected(
                    ctx,
                    &cand,
                    &pass_sources,
                    None,
                    &reason,
                    IdeaTestStatus::NotRun,
                    "",
                    emb,
                )
                .await?;
                continue;
            }
            if let Some(reason) =
                structural_filter(&cand, &emb, &ctx.obvious_list, past_ideas, seen_candidates)
            {
                ctx.counts.filtered_out += 1;
                round_feedback.push_str(&format!("- Rejected ({reason}): {}\n", cand.claim));
                ctx.push_trace("filter_reject", &format!("{} ({reason})", cand.claim));
                self.persist_rejected(
                    ctx,
                    &cand,
                    &pass_sources,
                    None,
                    &reason,
                    IdeaTestStatus::NotRun,
                    "",
                    emb,
                )
                .await?;
                continue;
            }
            seen_candidates.push((text, emb.clone()));
            filtered_candidates.push((cand, pass_sources, emb));
        }
        Ok(filtered_candidates)
    }

    async fn verify_prior_work_parallel(
        &self,
        ctx: &mut RunContext,
        surviving_after_llm: Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)>,
        round_feedback: &mut String,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Vec<VerifiedCandidate>, IdeaError> {
        let jobs: Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)> = surviving_after_llm
            .into_iter()
            .take(self.config.max_prior_work_per_round.max(1))
            .collect();
        if cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            return Err(IdeaError::Cancelled);
        }
        let claim_pairs: Vec<(String, String)> = jobs
            .iter()
            .map(|(cand, _, _)| (cand.claim.clone(), cand.mechanism.clone()))
            .collect();
        let priors = self
            .researcher
            .check_prior_work_batch(&ctx.topic, &claim_pairs)
            .await?;
        if priors.len() != jobs.len() {
            return Err(IdeaError::Researcher(format!(
                "prior-work batch returned {} results for {} claims",
                priors.len(),
                jobs.len()
            )));
        }
        let checks: Vec<_> = jobs
            .into_iter()
            .zip(priors)
            .map(|((cand, sources, emb), prior)| (cand, sources, emb, prior))
            .collect();

        let mut verified_round = Vec::new();
        let mut judge_jobs = Vec::new();
        for (cand, pass_sources, emb, prior) in checks {
            for q in &prior.queries {
                ctx.record_query(q);
            }
            let prior_sources: Vec<IdeaSource> = prior
                .matches
                .iter()
                .map(|m| IdeaSource {
                    title: m.title.clone(),
                    url: m.url.clone(),
                    source: m.source.clone(),
                })
                .collect();
            ctx.record_sources(&prior_sources);
            for m in &prior.matches {
                ctx.push_trace(
                    "prior_work",
                    &format!(
                        "{} {} {}",
                        m.title,
                        m.url,
                        m.excerpt.clone().unwrap_or_default()
                    ),
                );
            }

            if prior.incomplete {
                ctx.incomplete_prior_work = true;
                let reason = format!(
                    "prior-work search incomplete (failed sources: {})",
                    prior.sources_failed.join(", ")
                );
                let grounded =
                    resolve_grounded_sources(&cand, &pass_sources, &ctx.discovered_sources);
                let rec = self
                    .store
                    .insert_idea(
                        &ctx.scope,
                        NewIdeaRecord {
                            run_id: ctx.run_id,
                            claim: cand.claim.clone(),
                            mechanism: cand.mechanism.clone(),
                            is_wild: cand.is_wild,
                            is_code: cand.is_code,
                            novelty_rationale: cand.novelty_rationale.clone(),
                            sources: grounded,
                            closest_match: top_closest_match(&prior, None),
                            status: IdeaStatus::NotFullyChecked,
                            rejection_reason: Some(reason.clone()),
                            test_status: IdeaTestStatus::NotRun,
                            evidence: cand.falsification_test.clone(),
                            embedding: emb,
                            parent_idea_id: ctx.parent_idea_id,
                        },
                    )
                    .await?;
                ctx.recorded_ideas.push(rec);
                round_feedback.push_str(&format!("- Incomplete check: {}\n", cand.claim));
                continue;
            }

            if prior.matches.is_empty() || ctx.counts.model_calls >= self.config.max_model_calls {
                let mut grounded =
                    resolve_grounded_sources(&cand, &pass_sources, &ctx.discovered_sources);
                if grounded.is_empty() {
                    grounded = pass_sources.into_iter().take(3).collect();
                }
                verified_round.push((cand, grounded, top_closest_match(&prior, None), emb));
                continue;
            }

            judge_jobs.push((cand, pass_sources, emb, prior));
        }

        let remaining = self
            .config
            .max_model_calls
            .saturating_sub(ctx.counts.model_calls) as usize;
        let judge_jobs: Vec<_> = judge_jobs.into_iter().take(remaining).collect();
        let judged_count = judge_jobs.len();
        let engine = self.clone();
        let decomposition = ctx.decomposition.clone();
        let judged = if judge_jobs.is_empty() {
            Vec::new()
        } else {
            map_bounded(
                judge_jobs,
                self.config.max_parallel_jobs,
                cancel,
                move |(cand, sources, emb, prior)| {
                    let engine = engine.clone();
                    let decomposition = decomposition.clone();
                    async move {
                        let verdict = engine
                            .judge_prior_work_detached(&cand, &prior, &decomposition)
                            .await?;
                        Ok((cand, sources, emb, prior, verdict))
                    }
                },
            )
            .await?
        };
        ctx.counts.model_calls += u32::try_from(judged_count).unwrap_or(0);

        for (cand, pass_sources, emb, _prior, verdict) in judged {
            if matches!(verdict.kind, VerdictKind::Exists) {
                ctx.counts.prior_work_rejected += 1;
                let reason = verdict
                    .rejection_reason
                    .unwrap_or_else(|| "already exists in prior work".to_string());
                round_feedback
                    .push_str(&format!("- Prior work exists ({reason}): {}\n", cand.claim));
                ctx.push_trace("prior_work_reject", &format!("{} ({reason})", cand.claim));
                self.persist_rejected(
                    ctx,
                    &cand,
                    &pass_sources,
                    verdict.closest_match,
                    &reason,
                    IdeaTestStatus::NotRun,
                    "",
                    emb,
                )
                .await?;
                continue;
            }

            if let Some(closest) = &verdict.closest_match {
                if let Some(diff) = &closest.difference {
                    ctx.push_trace("prior_work_difference", diff);
                }
            }

            let mut grounded =
                resolve_grounded_sources(&cand, &pass_sources, &ctx.discovered_sources);
            if grounded.is_empty() {
                grounded = pass_sources.into_iter().take(3).collect();
            }
            let mut updated = cand;
            if !verdict.novelty_rationale.trim().is_empty() {
                updated.novelty_rationale = verdict.novelty_rationale;
            }
            verified_round.push((updated, grounded, verdict.closest_match, emb));
        }
        Ok(verified_round)
    }

    async fn test_verified_candidates(
        &self,
        ctx: &mut RunContext,
        verified_round: Vec<VerifiedCandidate>,
        survivors: &mut Vec<SurvivingCandidate>,
        round_feedback: &mut String,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<usize, IdeaError> {
        let mut code_jobs = Vec::new();
        let mut ready = Vec::new();
        let mut tests_this_round = 0usize;
        for item in verified_round {
            if item.0.is_code && tests_this_round < self.config.max_tests_per_round {
                tests_this_round += 1;
                code_jobs.push(item);
            } else {
                let evidence = item.0.falsification_test.clone();
                ready.push((item, (IdeaTestStatus::UserTestProvided, evidence, None)));
            }
        }

        let engine = self.clone();
        let tested = if code_jobs.is_empty() {
            Vec::new()
        } else {
            ctx.counts.tests_run += u32::try_from(code_jobs.len()).unwrap_or(0);
            let model_budget = ctx.counts.model_calls < self.config.max_model_calls;
            map_bounded(
                code_jobs,
                self.config
                    .max_parallel_jobs
                    .min(self.config.max_tests_per_round.max(1)),
                cancel,
                move |item| {
                    let engine = engine.clone();
                    async move {
                        let result = if model_budget {
                            engine.run_code_test_detached(&item.0).await?
                        } else {
                            (
                                IdeaTestStatus::UserTestProvided,
                                item.0.falsification_test.clone(),
                                None,
                            )
                        };
                        Ok((item, result))
                    }
                },
            )
            .await?
        };
        if !tested.is_empty() && ctx.counts.model_calls < self.config.max_model_calls {
            ctx.counts.model_calls += u32::try_from(tested.len()).unwrap_or(0);
        }

        let mut added = 0usize;
        for (item, result) in tested.into_iter().chain(ready) {
            let (cand, sources, closest_match, emb) = item;
            let (test_status, evidence, failed_reason) = result;
            ctx.push_trace("code_test", &format!("{} {evidence}", cand.claim));
            if let Some(reason) = failed_reason {
                round_feedback
                    .push_str(&format!("- Code test failed ({reason}): {}\n", cand.claim));
                self.persist_rejected(
                    ctx,
                    &cand,
                    &sources,
                    closest_match,
                    &reason,
                    test_status,
                    &evidence,
                    emb,
                )
                .await?;
                continue;
            }
            if let Some(facet) = cand.origin.strip_prefix("facet:") {
                ctx.covered_facets.insert(facet.to_string());
            }
            survivors.push(SurvivingCandidate {
                draft: cand,
                sources,
                closest_match,
                test_status,
                evidence,
                embedding: emb,
            });
            added += 1;
        }
        Ok(added)
    }
}
