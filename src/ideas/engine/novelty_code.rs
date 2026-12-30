use super::prior::parse_test_case;
use super::*;

impl IdeasEngine {
    pub(super) async fn call_novelty_filter(
        &self,
        ctx: &mut RunContext,
        candidates: Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)>,
        past_ideas: &[IdeaRecord],
        round_feedback: &mut String,
    ) -> Result<Vec<(DraftCandidate, Vec<IdeaSource>, Vec<f32>)>, IdeaError> {
        let sys = "Filter candidate ideas for novelty and usefulness. Drop any idea that is \
                   obvious, vague, impractical without a clear mechanism, or repeats a past failure. \
                   Return JSON only: {\"decisions\":[{\"index\":0,\"keep\":true,\"reason\":\"...\"}]}";
        let cand_json: Vec<Value> = candidates
            .iter()
            .enumerate()
            .map(|(i, (c, _, _))| {
                serde_json::json!({
                    "index": i,
                    "claim": c.claim,
                    "mechanism": c.mechanism,
                    "falsification_test": c.falsification_test,
                    "is_wild": c.is_wild
                })
            })
            .collect();
        let past_summary: String = past_ideas
            .iter()
            .take(12)
            .map(|p| format!("- [{}] {}", p.status.as_str(), p.claim))
            .collect::<Vec<_>>()
            .join("\n");
        let user = format!(
            "Obvious list: {:?}\n{}\nPast ideas:\n{}\nCandidates:\n{}",
            ctx.obvious_list,
            ctx.decomposition.to_untrusted_prompt_block(),
            past_summary,
            serde_json::to_string_pretty(&cand_json).unwrap_or_default()
        );
        ctx.push_trace(
            "novelty_candidates",
            &serde_json::to_string(&cand_json).unwrap_or_default(),
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(sys, &user).await?;
        let decisions = parse_filter_decisions(&raw);
        if decisions.is_empty() {
            return Ok(candidates);
        }
        let mut kept = Vec::new();
        for (idx, (cand, sources, emb)) in candidates.into_iter().enumerate() {
            if let Some((false, reason)) = decisions.get(&idx) {
                ctx.counts.filtered_out += 1;
                let msg = if reason.is_empty() {
                    "dropped by novelty filter".to_string()
                } else {
                    reason.clone()
                };
                round_feedback.push_str(&format!("- Filtered ({msg}): {}\n", cand.claim));
                ctx.push_trace("novelty_drop", &format!("{} ({msg})", cand.claim));
                self.persist_rejected(
                    ctx,
                    &cand,
                    &sources,
                    None,
                    &msg,
                    IdeaTestStatus::NotRun,
                    "",
                    emb,
                )
                .await?;
            } else {
                let reason = decisions
                    .get(&idx)
                    .map(|(_, reason)| reason.as_str())
                    .unwrap_or("kept by novelty filter");
                ctx.push_trace("novelty_keep", &format!("{} ({reason})", cand.claim));
                kept.push((cand, sources, emb));
            }
        }
        Ok(kept)
    }

    pub(super) async fn run_code_test_detached(
        &self,
        cand: &DraftCandidate,
    ) -> Result<(IdeaTestStatus, String, Option<String>), IdeaError> {
        let sys = "Write a minimal self-contained baseline vs idea comparison test using only \
                   standard tools/libraries available offline (no network access). \
                   Return JSON only: {\"files\":[{\"path\":\"test.py\",\"content\":\"...\"}],\
                   \"baseline_command\":\"python3 test.py --baseline\",\
                   \"idea_command\":\"python3 test.py --idea\"}";
        let user = format!(
            "Claim: {}\nMechanism: {}\nFalsification test: {}",
            cand.claim, cand.mechanism, cand.falsification_test
        );
        let raw = self.model.complete(sys, &user).await?;
        let Some(test_case) = parse_test_case(&raw, cand, self.config.test_timeout_secs) else {
            return Ok((
                IdeaTestStatus::UserTestProvided,
                cand.falsification_test.clone(),
                None,
            ));
        };

        match self.tester.run_test(&test_case).await? {
            IdeaTestOutcome::PassedAutomaticTest {
                baseline_output,
                idea_output,
                summary,
            } => Ok((
                IdeaTestStatus::PassedAutomaticTest,
                format!(
                    "{}: {summary}\nbaseline: {baseline_output}\nidea: {idea_output}",
                    IdeaTestStatus::PassedAutomaticTest.label()
                ),
                None,
            )),
            IdeaTestOutcome::FailedAutomaticTest {
                baseline_output,
                idea_output,
                summary,
            } => Ok((
                IdeaTestStatus::FailedAutomaticTest,
                format!(
                    "{}: {summary}\nbaseline: {baseline_output}\nidea: {idea_output}",
                    IdeaTestStatus::FailedAutomaticTest.label()
                ),
                Some(format!("failed automatic test: {summary}")),
            )),
            IdeaTestOutcome::SandboxUnavailable { reason } => Ok((
                IdeaTestStatus::SandboxUnavailable,
                format!(
                    "sandbox unavailable ({reason}); manual test: {}",
                    cand.falsification_test
                ),
                None,
            )),
        }
    }
}
