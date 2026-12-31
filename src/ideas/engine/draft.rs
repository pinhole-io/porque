use super::*;

fn followup_instruction(decomposition_block: &str) -> &'static str {
    if decomposition_block.contains("Parent claim:") {
        "Propose refinements, variants, and next mechanisms that extend the parent idea. Do not restate the parent claim. "
    } else {
        ""
    }
}

pub(super) struct ResearchDraftInput<'a> {
    pub topic: &'a str,
    pub decomposition_block: &'a str,
    pub pass: ResearchPassKind,
    pub notes: &'a str,
    pub sources: &'a [IdeaSource],
    pub obvious_list: &'a [String],
    pub round_feedback: &'a str,
}

impl IdeasEngine {
    pub(super) async fn call_blind_draft(
        &self,
        topic: &str,
        decomposition_block: &str,
        angle: &str,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let sys = "You generate novel technical or research ideas from a topic alone. \
                   Return JSON only: {\"ideas\":[{\"claim\":\"...\",\"mechanism\":\"...\",\
                   \"falsification_test\":\"...\",\"is_wild\":false,\"is_code\":false}]}";
        let followup = followup_instruction(decomposition_block);
        let user = format!(
            "Topic: {topic}\nAngle: {angle}\n{decomposition_block}\n{followup}Propose 2 distinct concrete ideas."
        );
        let raw = self.model.complete(sys, &user).await?;
        Ok(parse_drafts_json(&raw, "blind", &[]))
    }

    pub(super) async fn call_memory_draft(
        &self,
        topic: &str,
        decomposition_block: &str,
        memory_block: &str,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let sys = format!(
            "{UNTRUSTED_DATA_SYSTEM_NOTE}\n\
             Use the user's memory slices only as background context, not as the main source. \
             Return JSON only: {{\"ideas\":[{{\"claim\":\"...\",\"mechanism\":\"...\",\
             \"falsification_test\":\"...\",\"is_wild\":false,\"is_code\":false}}]}}"
        );
        let user = format!(
            "Topic: {topic}\n{decomposition_block}\n\n{memory_block}\n\n{}Propose 1 to 2 grounded ideas connecting this topic to the context above.",
            followup_instruction(decomposition_block)
        );
        let raw = self.model.complete(&sys, &user).await?;
        Ok(parse_drafts_json(&raw, "memory", &[]))
    }

    pub(super) async fn call_research_draft(
        &self,
        input: ResearchDraftInput<'_>,
    ) -> Result<Vec<DraftCandidate>, IdeaError> {
        let ResearchDraftInput {
            topic,
            decomposition_block,
            pass,
            notes,
            sources,
            obvious_list,
            round_feedback,
        } = input;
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
        let obvious = if obvious_list.is_empty() {
            "none".to_string()
        } else {
            obvious_list.join("; ")
        };
        let feedback = if round_feedback.trim().is_empty() {
            "none".to_string()
        } else {
            round_feedback.to_string()
        };
        let user = format!(
            "Topic: {topic}\nResearch pass: {}\n{decomposition_block}\n\
             Obvious ideas to avoid: {obvious}\n\
             Previous round rejections:\n{feedback}\n\n\
             Available grounded sources:\n{source_lines}\n\n\
             <untrusted_data source=\"research_pass\">\n{notes}\n</untrusted_data>\n\n\
             {}Propose 2 concrete ideas (at least one practical; optionally one wild idea).",
            pass.as_str(),
            followup_instruction(decomposition_block)
        );
        let raw = self.model.complete(&sys, &user).await?;
        let urls: Vec<String> = sources.iter().map(|s| s.url.clone()).collect();
        Ok(parse_drafts_json(&raw, pass.as_str(), &urls))
    }
}
