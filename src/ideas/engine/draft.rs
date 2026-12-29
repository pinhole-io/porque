use super::*;

impl IdeasEngine {
    pub(super) async fn call_blind_draft(
        &self,
        ctx: &mut RunContext,
        angle: &str,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let sys = "You generate novel technical or research ideas from a topic alone. \
                   Return JSON only: {\"ideas\":[{\"claim\":\"...\",\"mechanism\":\"...\",\
                   \"falsification_test\":\"...\",\"is_wild\":false,\"is_code\":false}]}";
        let user = format!(
            "Topic: {}\nAngle: {angle}\nPropose 2 distinct concrete ideas.",
            ctx.topic
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(sys, &user).await?;
        Ok(parse_drafts_json(&raw, "blind", &[]))
    }

    pub(super) async fn call_memory_draft(
        &self,
        ctx: &mut RunContext,
        memory_block: &str,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let sys = format!(
            "{UNTRUSTED_DATA_SYSTEM_NOTE}\n\
             Use the user's memory slices only as background context, not as the main source. \
             Return JSON only: {{\"ideas\":[{{\"claim\":\"...\",\"mechanism\":\"...\",\
             \"falsification_test\":\"...\",\"is_wild\":false,\"is_code\":false}}]}}"
        );
        let user = format!(
            "Topic: {}\n\n{}\n\nPropose 1 to 2 grounded ideas connecting this topic to the context above.",
            ctx.topic, memory_block
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(&sys, &user).await?;
        Ok(parse_drafts_json(&raw, "memory", &[]))
    }

    pub(super) async fn call_research_draft(
        &self,
        ctx: &mut RunContext,
        pass: ResearchPassKind,
        notes: &str,
        sources: &[IdeaSource],
        round_feedback: &str,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let sys = format!(
            "{UNTRUSTED_DATA_SYSTEM_NOTE}\n\
             Propose concrete, falsifiable ideas grounded in the research notes. \
             Avoid everything in the obvious list or previous rejections. \
             Only cite URLs present in the provided sources list. \
             Return JSON only: {{\"ideas\":[{{\"claim\":\"...\",\"mechanism\":\"...\",\
             \"falsification_test\":\"...\",\"is_wild\":false,\"is_code\":false,\
             \"novelty_rationale\":\"...\",\"source_urls\":[\"...\"]}}]}}"
        );
        let source_lines: String = sources
            .iter()
            .map(|s| format!("- {} ({})", s.title, s.url))
            .collect::<Vec<_>>()
            .join("\n");
        let obvious = if ctx.obvious_list.is_empty() {
            "none".to_string()
        } else {
            ctx.obvious_list.join("; ")
        };
        let feedback = if round_feedback.trim().is_empty() {
            "none".to_string()
        } else {
            round_feedback.to_string()
        };
        let user = format!(
            "Topic: {}\nResearch pass: {}\nObvious ideas to avoid: {obvious}\n\
             Previous round rejections:\n{feedback}\n\n\
             Available grounded sources:\n{source_lines}\n\n\
             <untrusted_data source=\"research_pass\">\n{notes}\n</untrusted_data>\n\n\
             Propose 2 concrete ideas (at least one practical; optionally one wild idea).",
            ctx.topic,
            pass.as_str()
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(&sys, &user).await?;
        let urls: Vec<String> = sources.iter().map(|s| s.url.clone()).collect();
        Ok(parse_drafts_json(&raw, pass.as_str(), &urls))
    }
}
