use super::*;

impl IdeasEngine {
    pub(super) async fn run_stages(
        &self,
        ctx: &mut RunContext,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<IdeaRecord>, IdeaError> {
        let past_ideas = self.store.list_recent_ideas(&ctx.scope, 100).await?;
        let check_cancel = || {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                Err(IdeaError::Cancelled)
            } else {
                Ok(())
            }
        };

        // 1. Three blind drafts see only the topic; repeats form the obvious list.
        check_cancel()?;
        let blind_pool = self.run_blind_drafts(ctx, &past_ideas).await?;

        // 2. One memory draft using related, contested, and distant slices.
        let mut memory_pool = self.run_memory_draft(ctx).await?;

        // 3. Bounded round loop (up to max_rounds, default 3).
        // Blind drafts populate obvious_list and seed negative feedback; they are never
        // promoted directly into round_drafts because they were generated without research.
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

        for round in 1..=max_rounds {
            check_cancel()?;
            if ctx.counts.model_calls >= self.config.max_model_calls {
                break;
            }

            // 3a. Three independent research passes, each feeding one isolated draft.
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

            for pass in ResearchPassKind::all() {
                if ctx.counts.model_calls >= self.config.max_model_calls {
                    break;
                }
                let pass_t0 = Instant::now();
                tracing::info!(
                    run_id = %ctx.run_id,
                    round = round,
                    pass = pass.as_str(),
                    "research pass starting"
                );
                let pass_out = self
                    .researcher
                    .research_pass(pass, &ctx.topic, round, &round_feedback)
                    .await?;
                ctx.record_query(&pass_out.query);
                ctx.record_sources(&pass_out.sources);
                let drafts = self
                    .call_research_draft(
                        ctx,
                        pass,
                        &pass_out.notes,
                        &pass_out.sources,
                        &round_feedback,
                    )
                    .await?;
                tracing::info!(
                    run_id = %ctx.run_id,
                    round = round,
                    pass = pass.as_str(),
                    elapsed_ms = pass_t0.elapsed().as_millis(),
                    sources = pass_out.sources.len(),
                    notes_chars = pass_out.notes.len(),
                    drafts = drafts.len(),
                    model_calls = ctx.counts.model_calls,
                    "research pass + draft complete"
                );
                for d in drafts {
                    round_drafts.push((d, pass_out.sources.clone()));
                }
            }
            ctx.counts.drafts_generated += u32::try_from(round_drafts.len()).unwrap_or(0);

            // 3b. Structural + model novelty filter.
            ctx.stage = IdeaRunStage::Filtering;
            self.flush_progress(ctx, false, None).await?;
            let round_draft_count = round_drafts.len();
            let mut filtered_candidates: Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)> =
                Vec::new();
            for (cand, pass_sources) in round_drafts {
                let text = format!("{} {}", cand.claim, cand.mechanism);
                let emb = self.embed_non_zero(&text).await?;
                if let Some(reason) = structural_filter(
                    &cand,
                    &emb,
                    &ctx.obvious_list,
                    &past_ideas,
                    &seen_candidates,
                ) {
                    ctx.counts.filtered_out += 1;
                    round_feedback.push_str(&format!("- Rejected ({reason}): {}\n", cand.claim));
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

            // 3c. Prior-work verification.
            ctx.stage = IdeaRunStage::PriorWork;
            self.flush_progress(ctx, false, None).await?;
            let mut verified_round = Vec::new();
            for (cand, pass_sources, emb) in surviving_after_llm
                .into_iter()
                .take(self.config.max_prior_work_per_round.max(1))
            {
                let pw_t0 = Instant::now();
                tracing::info!(
                    run_id = %ctx.run_id,
                    round = round,
                    claim = %cand.claim,
                    "prior-work check starting"
                );
                let prior = self
                    .researcher
                    .check_prior_work(&cand.claim, &cand.mechanism)
                    .await?;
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

                if prior.incomplete {
                    tracing::warn!(
                        run_id = %ctx.run_id,
                        round = round,
                        elapsed_ms = pw_t0.elapsed().as_millis(),
                        matches = prior.matches.len(),
                        failed_sources = %prior.sources_failed.join(", "),
                        "prior-work check incomplete"
                    );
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
                            },
                        )
                        .await?;
                    ctx.recorded_ideas.push(rec);
                    round_feedback.push_str(&format!("- Incomplete check: {}\n", cand.claim));
                    continue;
                }

                let verdict = if prior.matches.is_empty()
                    || ctx.counts.model_calls >= self.config.max_model_calls
                {
                    PriorWorkVerdict {
                        kind: VerdictKind::Novel,
                        closest_match: top_closest_match(&prior, None),
                        novelty_rationale: cand.novelty_rationale.clone(),
                        rejection_reason: None,
                    }
                } else {
                    self.judge_prior_work(ctx, &cand, &prior).await?
                };

                if matches!(verdict.kind, VerdictKind::Exists) {
                    ctx.counts.prior_work_rejected += 1;
                    let reason = verdict
                        .rejection_reason
                        .unwrap_or_else(|| "already exists in prior work".to_string());
                    tracing::info!(
                        run_id = %ctx.run_id,
                        round = round,
                        elapsed_ms = pw_t0.elapsed().as_millis(),
                        matches = prior.matches.len(),
                        verdict = "exists",
                        reason = %reason,
                        "prior-work check rejected candidate"
                    );
                    round_feedback
                        .push_str(&format!("- Prior work exists ({reason}): {}\n", cand.claim));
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
                tracing::info!(
                    run_id = %ctx.run_id,
                    round = round,
                    elapsed_ms = pw_t0.elapsed().as_millis(),
                    matches = prior.matches.len(),
                    verdict = "novel",
                    "prior-work check passed candidate"
                );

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

            // 3d. Automated code testing against a baseline.
            ctx.stage = IdeaRunStage::Testing;
            self.flush_progress(ctx, false, None).await?;
            tracing::info!(
                run_id = %ctx.run_id,
                round = round,
                verified_candidates = verified_round.len(),
                "stage testing starting"
            );
            let mut added_this_round = 0usize;
            let mut tests_this_round = 0usize;

            for (cand, sources, closest_match, emb) in verified_round {
                let (test_status, evidence, failed_reason) =
                    if cand.is_code && tests_this_round < self.config.max_tests_per_round {
                        tests_this_round += 1;
                        let test_t0 = Instant::now();
                        tracing::info!(
                            run_id = %ctx.run_id,
                            round = round,
                            claim = %cand.claim,
                            "running code test"
                        );
                        let res = self.run_code_test(ctx, &cand).await?;
                        tracing::info!(
                            run_id = %ctx.run_id,
                            round = round,
                            elapsed_ms = test_t0.elapsed().as_millis(),
                            test_status = res.0.as_str(),
                            failed = res.2.is_some(),
                            "code test complete"
                        );
                        res
                    } else {
                        (
                            IdeaTestStatus::UserTestProvided,
                            cand.falsification_test.clone(),
                            None,
                        )
                    };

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

                survivors.push(SurvivingCandidate {
                    draft: cand,
                    sources,
                    closest_match,
                    test_status,
                    evidence,
                    embedding: emb,
                });
                added_this_round += 1;
            }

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

        // 4. Final selection: 3 to 5 ideas, mostly practical with at least one wild idea.
        self.select_final_ideas(ctx, survivors).await
    }
}
