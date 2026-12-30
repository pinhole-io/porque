use serde::Deserialize;

use super::pool::map_bounded;
use super::*;
use crate::ideas::novelty::{cosine_similarity, token_jaccard, DraftCandidate};

const SPARK_EMBEDDING_DUPLICATE: f32 = 0.86;
use crate::ideas::seams::ResearchPassRequest;
use crate::ideas::types::{IdeaRecord, IdeaSpark};

const MIN_CONNECTION_CHARS: usize = 8;
const SPARK_DUPLICATE_JACCARD: f32 = 0.55;

#[derive(Deserialize)]
struct SparkWrapper {
    #[serde(default)]
    sparks: Vec<RawSpark>,
}

#[derive(Deserialize)]
struct RawSpark {
    #[serde(default)]
    claim: String,
    #[serde(default)]
    mechanism: String,
    #[serde(default)]
    connection: String,
    #[serde(default)]
    origin_trace: String,
    #[serde(default)]
    falsification_test: String,
}

/// Parse harvested sparks from a model payload.
#[must_use]
pub(super) fn parse_sparks_json(raw: &str, max_sparks: usize) -> Vec<IdeaSpark> {
    let Some(val) = extract_json_object(raw) else {
        return Vec::new();
    };
    let Ok(wrapper) = serde_json::from_value::<SparkWrapper>(val) else {
        return Vec::new();
    };
    wrapper
        .sparks
        .into_iter()
        .filter(|spark| !spark.claim.trim().is_empty())
        .take(max_sparks.max(1))
        .map(|spark| IdeaSpark {
            claim: spark.claim.trim().to_string(),
            mechanism: spark.mechanism.trim().to_string(),
            connection: spark.connection.trim().to_string(),
            origin_trace: spark.origin_trace.trim().to_string(),
            falsification_test: spark.falsification_test.trim().to_string(),
            kept: false,
            drop_reason: None,
            investigated: false,
        })
        .collect()
}

/// Cheap structural and duplicate gate used before any spark research.
#[must_use]
pub(super) fn cheap_spark_gate(
    spark: &IdeaSpark,
    obvious_list: &[String],
    past_ideas: &[IdeaRecord],
    seen_claims: &[String],
) -> Option<String> {
    if spark.claim.trim().len() < 8 {
        return Some("spark claim is empty or too short".to_string());
    }
    if spark.mechanism.trim().len() < 15 {
        return Some("spark missing concrete mechanism".to_string());
    }
    if spark.connection.trim().len() < MIN_CONNECTION_CHARS {
        return Some("spark missing a cross-trace connection".to_string());
    }
    if spark.origin_trace.trim().is_empty() {
        return Some("spark missing origin trace".to_string());
    }
    if !spark_joins_traces(spark) {
        return Some("spark does not join two traces or cross a facet".to_string());
    }
    let combined = format!("{} {}", spark.claim.trim(), spark.mechanism.trim());
    for obv in obvious_list {
        if token_jaccard(&spark.claim, obv) >= 0.50 || token_jaccard(&combined, obv) >= 0.50 {
            return Some(format!("spark matches blind obvious idea: {obv}"));
        }
    }
    for past in past_ideas {
        let past_text = format!("{} {}", past.claim, past.mechanism);
        if token_jaccard(&combined, &past_text) >= SPARK_DUPLICATE_JACCARD {
            return Some(format!("spark repeats past idea: {}", past.claim));
        }
    }
    for seen in seen_claims {
        if token_jaccard(&spark.claim, seen) >= SPARK_DUPLICATE_JACCARD
            || token_jaccard(&combined, seen) >= SPARK_DUPLICATE_JACCARD
        {
            return Some("spark duplicates a candidate already in this run".to_string());
        }
    }
    None
}

fn spark_joins_traces(spark: &IdeaSpark) -> bool {
    let origin = spark.origin_trace.to_ascii_lowercase();
    let connection = spark.connection.to_ascii_lowercase();
    origin.contains('+')
        || origin.contains(',')
        || origin.contains('/')
        || origin.contains(" and ")
        || connection.contains("join")
        || connection.contains(" from ")
        || connection.contains(" with ")
        || connection.contains("facet")
        || connection.contains("trace")
}

/// True when a kept spark is concrete enough to enter the candidate pool.
#[must_use]
pub(super) fn spark_is_concrete(spark: &IdeaSpark) -> bool {
    spark.claim.trim().len() >= 8
        && spark.mechanism.trim().len() >= 15
        && spark.falsification_test.trim().len() >= 8
}

/// Convert a concrete spark into a draft candidate.
#[must_use]
pub(super) fn spark_to_draft(spark: &IdeaSpark) -> DraftCandidate {
    DraftCandidate {
        claim: spark.claim.clone(),
        mechanism: spark.mechanism.clone(),
        falsification_test: spark.falsification_test.clone(),
        is_wild: true,
        is_code: false,
        novelty_rationale: spark.connection.clone(),
        source_urls: Vec::new(),
        origin: "spark".to_string(),
    }
}

impl IdeasEngine {
    pub(super) async fn harvest_sparks(
        &self,
        ctx: &mut RunContext,
        assigned_claims: &[String],
        past_ideas: &[IdeaRecord],
        depth: u32,
    ) -> Result<Vec<IdeaSpark>, IdeaError> {
        if ctx.traces.is_empty() || ctx.counts.model_calls >= self.config.max_model_calls {
            return Ok(Vec::new());
        }
        let sys = format!(
            "{UNTRUSTED_DATA_SYSTEM_NOTE}\n\
             Extract surprising connections that assigned drafts would miss. \
             Join methods, constraints, failures, or memories from different traces. \
             Do not restate the original topic wording. \
             Return JSON only: {{\"sparks\":[{{\"claim\":\"...\",\"mechanism\":\"...\",\
             \"connection\":\"...\",\"origin_trace\":\"...\",\"falsification_test\":\"...\"}}]}}"
        );
        let assigned = if assigned_claims.is_empty() {
            "none".to_string()
        } else {
            assigned_claims.join("; ")
        };
        let user = format!(
            "Topic: {}\n{}\nAssigned draft claims to avoid restating: {assigned}\n\n{}",
            ctx.topic,
            ctx.decomposition.to_untrusted_prompt_block(),
            ctx.trace_prompt_block()
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(&sys, &user).await?;
        let mut sparks = parse_sparks_json(&raw, self.config.max_sparks_per_round);
        let mut seen = assigned_claims.to_vec();
        seen.extend(ctx.sparks.iter().map(|spark| spark.claim.clone()));
        for spark in &mut sparks {
            if let Some(reason) = cheap_spark_gate(spark, &ctx.obvious_list, past_ideas, &seen) {
                spark.kept = false;
                spark.drop_reason = Some(reason);
                continue;
            }
            spark.kept = true;
            seen.push(spark.claim.clone());
        }
        self.drop_embedding_duplicate_sparks(sparks.as_mut_slice(), past_ideas)
            .await?;

        if sparks.iter().any(|spark| spark.kept)
            && ctx.counts.model_calls < self.config.max_model_calls
        {
            self.screen_sparks(ctx, &mut sparks, assigned_claims)
                .await?;
        }

        self.flush_progress(ctx, false, None).await?;
        let _ = depth;
        Ok(sparks)
    }

    async fn drop_embedding_duplicate_sparks(
        &self,
        sparks: &mut [IdeaSpark],
        past_ideas: &[IdeaRecord],
    ) -> Result<(), IdeaError> {
        for spark in sparks.iter_mut().filter(|spark| spark.kept) {
            let text = format!("{} {}", spark.claim, spark.mechanism);
            let embedding = self.embed_non_zero(&text).await?;
            for past in past_ideas {
                if cosine_similarity(&embedding, &past.embedding) >= SPARK_EMBEDDING_DUPLICATE {
                    spark.kept = false;
                    spark.drop_reason = Some(format!("spark repeats past idea: {}", past.claim));
                    break;
                }
            }
        }
        Ok(())
    }

    async fn screen_sparks(
        &self,
        ctx: &mut RunContext,
        sparks: &mut [IdeaSpark],
        assigned_claims: &[String],
    ) -> Result<(), IdeaError> {
        let sys = "Keep only sparks that are remotely novel or a new way to connect existing pieces. \
                   Drop restatements of assigned drafts, the original topic, or known prior work. \
                   Return JSON only: {\"decisions\":[{\"index\":0,\"keep\":true,\"reason\":\"...\"}]}";
        let payload: Vec<serde_json::Value> = sparks
            .iter()
            .enumerate()
            .filter(|(_, spark)| spark.kept)
            .map(|(idx, spark)| {
                serde_json::json!({
                    "index": idx,
                    "claim": spark.claim,
                    "mechanism": spark.mechanism,
                    "connection": spark.connection,
                    "origin_trace": spark.origin_trace
                })
            })
            .collect();
        if payload.is_empty() {
            return Ok(());
        }
        let user = format!(
            "Topic: {}\nAssigned claims: {:?}\nSparks:\n{}",
            ctx.topic,
            assigned_claims,
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
        ctx.counts.model_calls += 1;
        let raw = self.model.complete(sys, &user).await?;
        let decisions = parse_filter_decisions(&raw);
        if decisions.is_empty() {
            return Ok(());
        }
        for (idx, spark) in sparks.iter_mut().enumerate() {
            if !spark.kept {
                continue;
            }
            if let Some((false, reason)) = decisions.get(&idx) {
                spark.kept = false;
                spark.drop_reason = Some(if reason.is_empty() {
                    "dropped by spark novelty screen".to_string()
                } else {
                    reason.clone()
                });
            }
        }
        Ok(())
    }

    pub(super) async fn investigate_sparks(
        &self,
        ctx: &mut RunContext,
        sparks: &mut [IdeaSpark],
        round: u32,
        round_feedback: &str,
        depth: u32,
        cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<(DraftCandidate, Vec<IdeaSource>)>, IdeaError> {
        let mut drafts = Vec::new();
        let mut followups = Vec::new();
        for (idx, spark) in sparks.iter_mut().enumerate() {
            if !spark.kept {
                continue;
            }
            if spark_is_concrete(spark) {
                drafts.push((spark_to_draft(spark), Vec::new()));
                continue;
            }
            if followups.len() < self.config.max_spark_followups_per_round
                && depth < self.config.max_spark_depth
            {
                spark.investigated = true;
                followups.push((idx, spark.claim.clone()));
            } else {
                spark.kept = false;
                spark.drop_reason = Some("spark follow-up budget exhausted".to_string());
            }
        }

        if followups.is_empty() {
            return Ok(drafts);
        }

        let engine = self.clone();
        let topic = ctx.topic.clone();
        let decomposition = ctx.decomposition.to_untrusted_prompt_block();
        let feedback = round_feedback.to_string();
        let jobs: Vec<(usize, String)> = followups;
        let results = map_bounded(
            jobs,
            self.config.max_parallel_research,
            cancel,
            move |(idx, claim)| {
                let engine = engine.clone();
                let topic = topic.clone();
                let decomposition = decomposition.clone();
                let feedback = feedback.clone();
                async move {
                    let request = ResearchPassRequest {
                        pass: ResearchPassKind::Topic,
                        topic: topic.clone(),
                        facet_id: None,
                        facet_question: None,
                        spark_query: Some(claim.clone()),
                        round,
                        prior_notes: format!("{decomposition}\n{feedback}"),
                    };
                    let pass_out = engine.researcher.research_pass(&request).await?;
                    Ok((idx, claim, pass_out))
                }
            },
        )
        .await?;

        for (idx, claim, pass_out) in results {
            ctx.record_query(&pass_out.query);
            ctx.record_sources(&pass_out.sources);
            ctx.push_trace(
                &format!("spark:{claim}"),
                &format!("{}\n{}", pass_out.query, pass_out.notes),
            );
            if ctx.counts.model_calls >= self.config.max_model_calls {
                continue;
            }
            ctx.counts.model_calls += 1;
            let decomposition_block = ctx.decomposition.to_untrusted_prompt_block();
            let drafted = self
                .call_research_draft(super::draft::ResearchDraftInput {
                    topic: &ctx.topic,
                    decomposition_block: &decomposition_block,
                    pass: ResearchPassKind::Topic,
                    notes: &pass_out.notes,
                    sources: &pass_out.sources,
                    obvious_list: &ctx.obvious_list,
                    round_feedback,
                })
                .await?;
            if let Some(spark) = sparks.get_mut(idx) {
                spark.investigated = true;
            }
            for draft in drafted {
                drafts.push((draft, pass_out.sources.clone()));
            }
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ideas::types::IdeaTestStatus;
    use chrono::Utc;
    use uuid::Uuid;

    fn spark(claim: &str, mechanism: &str, connection: &str) -> IdeaSpark {
        IdeaSpark {
            claim: claim.into(),
            mechanism: mechanism.into(),
            connection: connection.into(),
            origin_trace: "research+memory".into(),
            falsification_test: "measure recall delta".into(),
            kept: false,
            drop_reason: None,
            investigated: false,
        }
    }

    #[test]
    fn cheap_gate_drops_obvious_restatement_and_keeps_cross_trace_connection() {
        let obvious = vec!["Cache embeddings inside Redis".to_string()];
        let restatement = spark(
            "Cache embeddings inside Redis",
            "Hash query strings with sha256 into Redis cache entries",
            "repeats the blind draft cache idea",
        );
        assert!(cheap_spark_gate(&restatement, &obvious, &[], &[]).is_some());

        let connected = spark(
            "Use wavelet buckets as a Bloom prefilter",
            "Project vectors into Haar buckets before counting Bloom membership",
            "joins wavelet memory notes with Bloom research traces",
        );
        assert!(cheap_spark_gate(&connected, &obvious, &[], &[]).is_none());
        assert!(spark_is_concrete(&connected));
    }

    #[test]
    fn parse_sparks_json_caps_harvested_candidates() {
        let raw = r#"{"sparks":[
            {"claim":"one connection claim","mechanism":"mechanism text here","connection":"joins a and b traces","origin_trace":"a+b"},
            {"claim":"two connection claim","mechanism":"mechanism text here","connection":"joins c and d traces","origin_trace":"c+d"}
        ]}"#;
        let sparks = parse_sparks_json(raw, 1);
        assert_eq!(sparks.len(), 1);
    }

    #[test]
    fn duplicate_past_idea_is_rejected_by_cheap_gate() {
        let past = IdeaRecord {
            id: Uuid::new_v4(),
            run_id: Uuid::new_v4(),
            agent_id: "owner".into(),
            claim: "Wavelet sketch prefilter for memory recall".into(),
            mechanism: "Project vectors into Haar wavelet buckets before Qdrant search".into(),
            is_wild: true,
            is_code: false,
            novelty_rationale: "n".into(),
            sources: vec![],
            closest_match: None,
            status: crate::ideas::types::IdeaStatus::Rejected,
            rejection_reason: None,
            test_status: IdeaTestStatus::NotRun,
            evidence: String::new(),
            embedding: vec![0.0, 1.0],
            user_outcome: None,
            outcome_note: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        };
        let spark = spark(
            "Wavelet sketch prefilter for memory recall",
            "Project vectors into Haar wavelet buckets before Qdrant search",
            "joins memory wavelet notes with retrieval traces",
        );
        assert!(cheap_spark_gate(&spark, &[], &[past], &[]).is_some());
    }
}
