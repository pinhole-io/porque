use serde::Deserialize;

use super::*;
use crate::ideas::types::{IdeaDecomposition, IdeaFacet};

#[derive(Deserialize)]
struct RawDecomposition {
    #[serde(default)]
    problem: String,
    #[serde(default)]
    constraints: Vec<String>,
    #[serde(default)]
    assumptions: Vec<String>,
    #[serde(default)]
    facets: Vec<RawFacet>,
    #[serde(default)]
    success_criteria: Vec<String>,
    #[serde(default)]
    out_of_scope: Vec<String>,
}

#[derive(Deserialize)]
struct RawFacet {
    #[serde(default)]
    id: String,
    #[serde(default)]
    question: String,
    #[serde(default)]
    why_it_matters: String,
}

/// Parse a decomposition payload, falling back to the original topic.
#[must_use]
pub(super) fn parse_decomposition(raw: &str, topic: &str, max_facets: usize) -> IdeaDecomposition {
    let Some(val) = extract_json_object(raw) else {
        return IdeaDecomposition::fallback(topic);
    };
    let Ok(parsed) = serde_json::from_value::<RawDecomposition>(val) else {
        return IdeaDecomposition::fallback(topic);
    };
    let mut facets = Vec::new();
    for (idx, facet) in parsed.facets.into_iter().enumerate() {
        let question = facet.question.trim();
        if question.is_empty() {
            continue;
        }
        let id = facet.id.trim();
        facets.push(IdeaFacet {
            id: if id.is_empty() {
                format!("facet_{}", idx + 1)
            } else {
                id.to_string()
            },
            question: question.to_string(),
            why_it_matters: facet.why_it_matters.trim().to_string(),
        });
    }
    if facets.is_empty() {
        return IdeaDecomposition::fallback(topic);
    }
    let mut decomposition = IdeaDecomposition {
        problem: parsed.problem.trim().to_string(),
        constraints: clean_list(parsed.constraints),
        assumptions: clean_list(parsed.assumptions),
        facets,
        success_criteria: clean_list(parsed.success_criteria),
        out_of_scope: clean_list(parsed.out_of_scope),
    };
    if decomposition.problem.is_empty() {
        decomposition.problem = topic.trim().to_string();
    }
    decomposition.cap_facets(max_facets);
    decomposition
}

fn clean_list(items: Vec<String>) -> Vec<String> {
    items
        .into_iter()
        .map(|item| item.trim().to_string())
        .filter(|item| !item.is_empty())
        .collect()
}

impl IdeasEngine {
    pub(super) async fn run_decomposition(
        &self,
        ctx: &mut RunContext,
    ) -> Result<IdeaDecomposition, IdeaError> {
        ctx.stage = IdeaRunStage::Decomposing;
        self.flush_progress(ctx, false, None).await?;
        if ctx.counts.model_calls >= self.config.max_model_calls {
            let fallback = IdeaDecomposition::fallback(&ctx.topic);
            ctx.decomposition = fallback.clone();
            return Ok(fallback);
        }
        let sys = "Decompose the topic from first principles. Name the real problem, the \
                   constraints that must hold, the assumptions that may be false, and 4 to 8 \
                   independent facets that can be researched separately. Do not propose solutions. \
                   Return JSON only: {\"problem\":\"...\",\"constraints\":[\"...\"],\
                   \"assumptions\":[\"...\"],\"facets\":[{\"id\":\"...\",\"question\":\"...\",\
                   \"why_it_matters\":\"...\"}],\"success_criteria\":[\"...\"],\
                   \"out_of_scope\":[\"...\"]}";
        let user = if ctx.seed_notes.trim().is_empty() {
            format!("Topic: {}", ctx.topic)
        } else {
            format!("Topic: {}\n{}", ctx.topic, ctx.seed_notes)
        };
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(sys, &user).await?;
        let decomposition = parse_decomposition(&raw, &ctx.topic, self.config.max_facets);
        ctx.decomposition = decomposition.clone();
        ctx.push_trace("decomposition", &decomposition.to_untrusted_prompt_block());
        self.flush_progress(ctx, false, None).await?;
        tracing::info!(
            run_id = %ctx.run_id,
            facets = decomposition.facets.len(),
            "stage decomposing complete"
        );
        Ok(decomposition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_decomposition_caps_facets_and_falls_back_when_empty() {
        let raw = r#"{
            "problem": "retrieve vectors quickly",
            "constraints": ["offline"],
            "assumptions": ["RAM is scarce"],
            "facets": [
                {"id": "index", "question": "how to index", "why_it_matters": "latency"},
                {"id": "", "question": "how to cache", "why_it_matters": "cost"},
                {"id": "empty", "question": "  ", "why_it_matters": "skip"},
                {"id": "rank", "question": "how to rank", "why_it_matters": "quality"},
                {"id": "extra", "question": "how to shard", "why_it_matters": "scale"}
            ],
            "success_criteria": ["p95 under 20ms"],
            "out_of_scope": ["ui"]
        }"#;
        let parsed = parse_decomposition(raw, "vector search", 3);
        assert_eq!(parsed.problem, "retrieve vectors quickly");
        assert_eq!(parsed.facets.len(), 3);
        assert_eq!(
            parsed.facets.get(1).map(|facet| facet.id.as_str()),
            Some("facet_2")
        );

        let fallback = parse_decomposition("not json", "vector search", 8);
        assert_eq!(fallback.facets.len(), 1);
        assert_eq!(
            fallback.facets.first().map(|facet| facet.question.as_str()),
            Some("vector search")
        );
    }
}
