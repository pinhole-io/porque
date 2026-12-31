use super::*;

impl IdeasEngine {
    pub(super) async fn judge_prior_work_detached(
        &self,
        cand: &DraftCandidate,
        prior: &PriorWorkCheck,
        decomposition: &IdeaDecomposition,
    ) -> Result<PriorWorkVerdict, IdeaError> {
        let sys = format!(
            "{UNTRUSTED_DATA_SYSTEM_NOTE}\n\
             Compare the candidate idea against the retrieved prior-work matches. \
             Return JSON only: {{\"verdict\":\"exists|similar|novel\",\"closest_index\":0,\
             \"difference\":\"...\",\"novelty_rationale\":\"...\",\"reason\":\"...\"}}. \
             Use \"exists\" if anyone already published or built the same mechanism. \
             Use \"similar\" ONLY when a concrete, verifiable difference exists."
        );
        let matches_json: Vec<Value> = prior
            .matches
            .iter()
            .enumerate()
            .map(|(i, m)| {
                serde_json::json!({
                    "index": i,
                    "title": m.title,
                    "url": m.url,
                    "source": m.source,
                    "year": m.year,
                    "semantic_score": m.semantic_score,
                    "excerpt": m.excerpt,
                })
            })
            .collect();
        let user = format!(
            "Candidate claim: {}\nCandidate mechanism: {}\n{}\n\n\
             <untrusted_data source=\"prior_work\">\n{}\n</untrusted_data>",
            cand.claim,
            cand.mechanism,
            decomposition.to_untrusted_prompt_block(),
            serde_json::to_string_pretty(&matches_json).unwrap_or_default()
        );
        let raw = self.model.complete(&sys, &user).await?;
        Ok(parse_prior_work_verdict(&raw, prior, cand))
    }

    pub(super) async fn embed_non_zero(&self, text: &str) -> Result<Vec<f32>, IdeaError> {
        let vec = self.embedder.embed(text).await?;
        if vec.is_empty() || vec.iter().all(|&x| x == 0.0) {
            return Err(IdeaError::EmbeddingsRequired(
                "embedder returned a zero vector; real embeddings are required".to_string(),
            ));
        }
        Ok(vec)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn persist_rejected(
        &self,
        ctx: &mut RunContext,
        cand: &DraftCandidate,
        pass_sources: &[IdeaSource],
        closest_match: Option<ClosestMatch>,
        reason: &str,
        test_status: IdeaTestStatus,
        evidence: &str,
        embedding: Vec<f32>,
    ) -> Result<(), IdeaError> {
        let sources = resolve_grounded_sources(cand, pass_sources, &ctx.discovered_sources);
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
                    sources,
                    closest_match,
                    status: IdeaStatus::Rejected,
                    rejection_reason: Some(reason.to_string()),
                    test_status,
                    evidence: evidence.to_string(),
                    embedding,
                    parent_idea_id: ctx.parent_idea_id,
                },
            )
            .await?;
        ctx.recorded_ideas.push(rec);
        Ok(())
    }

    pub(super) async fn flush_progress(
        &self,
        ctx: &RunContext,
        completed: bool,
        error_message: Option<String>,
    ) -> Result<(), IdeaError> {
        self.store
            .update_run_progress(
                &ctx.scope,
                ctx.run_id,
                UpdateRunProgress {
                    stage: ctx.stage,
                    counts: ctx.counts,
                    obvious_list: ctx.obvious_list.clone(),
                    search_queries: ctx.search_queries.clone(),
                    incomplete_prior_work: ctx.incomplete_prior_work,
                    decomposition: ctx.decomposition.clone(),
                    sparks: ctx.sparks.clone(),
                    error_message,
                    completed,
                },
            )
            .await?;
        Ok(())
    }
}

pub(super) fn parse_prior_work_verdict(
    raw: &str,
    prior: &PriorWorkCheck,
    cand: &DraftCandidate,
) -> PriorWorkVerdict {
    let Some(val) = extract_json_object(raw) else {
        return PriorWorkVerdict {
            kind: VerdictKind::Novel,
            closest_match: top_closest_match(prior, None),
            novelty_rationale: cand.novelty_rationale.clone(),
            rejection_reason: None,
        };
    };
    let verdict_str = val
        .get("verdict")
        .and_then(Value::as_str)
        .unwrap_or("novel")
        .trim()
        .to_ascii_lowercase();
    let closest_idx = val
        .get("closest_index")
        .and_then(Value::as_u64)
        .map(|i| i as usize)
        .unwrap_or(0);
    let difference = val
        .get("difference")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let rationale = val
        .get("novelty_rationale")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cand.novelty_rationale)
        .to_string();
    let reason = val
        .get("reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let closest = prior
        .matches
        .get(closest_idx)
        .or_else(|| prior.matches.first())
        .map(|m| ClosestMatch {
            title: m.title.clone(),
            url: m.url.clone(),
            source: m.source.clone(),
            semantic_score: m.semantic_score,
            difference: difference.clone(),
        });

    match verdict_str.as_str() {
        "exists" => PriorWorkVerdict {
            kind: VerdictKind::Exists,
            closest_match: closest,
            novelty_rationale: rationale,
            rejection_reason: reason.or_else(|| Some("prior work already exists".to_string())),
        },
        "similar" => {
            if difference.is_none() {
                PriorWorkVerdict {
                    kind: VerdictKind::Exists,
                    closest_match: closest,
                    novelty_rationale: rationale,
                    rejection_reason: Some(
                        "similar prior work found without a concrete difference".to_string(),
                    ),
                }
            } else {
                PriorWorkVerdict {
                    kind: VerdictKind::Similar,
                    closest_match: closest,
                    novelty_rationale: rationale,
                    rejection_reason: None,
                }
            }
        }
        _ => PriorWorkVerdict {
            kind: VerdictKind::Novel,
            closest_match: closest,
            novelty_rationale: rationale,
            rejection_reason: None,
        },
    }
}

pub(super) fn parse_test_case(
    raw: &str,
    cand: &DraftCandidate,
    timeout_secs: u64,
) -> Option<IdeaTestCase> {
    let val = extract_json_object(raw)?;
    let baseline_command = val
        .get("baseline_command")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let idea_command = val
        .get("idea_command")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let files = val
        .get("files")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|f| {
                    let path = f.get("path")?.as_str()?.trim().to_string();
                    let content = f.get("content")?.as_str()?.to_string();
                    (!path.is_empty()).then_some(TestFile { path, content })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Some(IdeaTestCase {
        claim: cand.claim.clone(),
        mechanism: cand.mechanism.clone(),
        files,
        baseline_command,
        idea_command,
        timeout_secs: timeout_secs.max(5),
    })
}
