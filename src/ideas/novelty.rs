//! Novelty detection, structural filtering, deduplication, and unproven-idea memory guard.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ideas::types::{IdeaRecord, IdeaSource, IdeaStatus, IdeaUserOutcome};

const MIN_MECHANISM_CHARS: usize = 15;
const OBVIOUS_JACCARD_THRESHOLD: f32 = 0.50;
const PAST_JACCARD_THRESHOLD: f32 = 0.55;
const EMBEDDING_DUPLICATE_THRESHOLD: f32 = 0.86;
const UNPROVEN_FACT_COSINE_THRESHOLD: f32 = 0.80;
const UNPROVEN_FACT_JACCARD_THRESHOLD: f32 = 0.45;

/// Structured draft candidate parsed from a blind, research, or memory drafting call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftCandidate {
    pub claim: String,
    pub mechanism: String,
    #[serde(default)]
    pub falsification_test: String,
    #[serde(default)]
    pub is_wild: bool,
    #[serde(default)]
    pub is_code: bool,
    #[serde(default)]
    pub novelty_rationale: String,
    #[serde(default)]
    pub source_urls: Vec<String>,
    #[serde(default)]
    pub origin: String,
}

/// Grounded candidate enriched with verified sources from the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedDraft {
    pub draft: DraftCandidate,
    pub sources: Vec<IdeaSource>,
    pub embedding: Vec<f32>,
}

/// Cosine similarity in `[-1.0, 1.0]`, returning `0.0` for empty, zero, or mismatched vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let x = f64::from(x);
        let y = f64::from(y);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Symmetric Jaccard token similarity over normalized content words.
#[must_use]
pub fn token_jaccard(a: &str, b: &str) -> f32 {
    let ta = content_tokens(a);
    let tb = content_tokens(b);
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.union(&tb).count();
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// Build the obvious list from ideas that appear across at least two blind drafts.
#[must_use]
pub fn extract_obvious_list(blind_drafts: &[Vec<DraftCandidate>]) -> Vec<String> {
    let mut representatives: Vec<(String, HashSet<usize>)> = Vec::new();
    for (pass_idx, batch) in blind_drafts.iter().enumerate() {
        for cand in batch {
            let label = cand.claim.trim();
            if label.is_empty() {
                continue;
            }
            let combined = format!("{} {}", cand.claim, cand.mechanism);
            let mut matched = false;
            for (rep, passes) in representatives.iter_mut() {
                if token_jaccard(rep, &combined) >= 0.30 || token_jaccard(rep, label) >= 0.35 {
                    passes.insert(pass_idx);
                    matched = true;
                    break;
                }
            }
            if !matched {
                let mut passes = HashSet::new();
                passes.insert(pass_idx);
                representatives.push((label.to_string(), passes));
            }
        }
    }
    representatives
        .into_iter()
        .filter(|(_, passes)| passes.len() >= 2)
        .map(|(label, _)| label)
        .collect()
}

/// Deterministic structural filter before prior-work search.
///
/// Drops candidates missing a clear mechanism, missing a falsification test,
/// matching the blind obvious list, or repeating past ideas/failures or already-seen ideas.
#[must_use]
pub fn structural_filter(
    candidate: &DraftCandidate,
    candidate_embedding: &[f32],
    obvious_list: &[String],
    past_ideas: &[IdeaRecord],
    seen_candidates: &[(String, Vec<f32>)],
) -> Option<String> {
    let claim = candidate.claim.trim();
    if claim.len() < 8 {
        return Some("claim is empty or too short".to_string());
    }
    if candidate.mechanism.trim().len() < MIN_MECHANISM_CHARS {
        return Some("missing concrete mechanism".to_string());
    }
    if candidate.falsification_test.trim().len() < 8 {
        return Some("missing way to prove the idea wrong".to_string());
    }

    let combined = format!("{claim} {}", candidate.mechanism.trim());
    for obv in obvious_list {
        if token_jaccard(claim, obv) >= OBVIOUS_JACCARD_THRESHOLD
            || token_jaccard(&combined, obv) >= OBVIOUS_JACCARD_THRESHOLD
        {
            return Some(format!("matches blind obvious idea: {obv}"));
        }
    }

    for past in past_ideas {
        let past_text = format!("{} {}", past.claim, past.mechanism);
        let sim = cosine_similarity(candidate_embedding, &past.embedding);
        let jac = token_jaccard(&combined, &past_text);
        if sim >= EMBEDDING_DUPLICATE_THRESHOLD || jac >= PAST_JACCARD_THRESHOLD {
            let kind = match past.status {
                IdeaStatus::Rejected | IdeaStatus::Dismissed | IdeaStatus::Failed => "past failure",
                _ => "past idea",
            };
            return Some(format!("repeats {kind}: {}", past.claim));
        }
    }

    for (seen_text, seen_emb) in seen_candidates {
        let sim = cosine_similarity(candidate_embedding, seen_emb);
        let jac = token_jaccard(&combined, seen_text);
        if sim >= EMBEDDING_DUPLICATE_THRESHOLD || jac >= PAST_JACCARD_THRESHOLD {
            return Some("duplicate of an earlier candidate in this run".to_string());
        }
    }

    None
}

/// True when `candidate_claim` restates `parent_claim` rather than extending it.
#[must_use]
pub fn parent_claim_restatement(candidate_claim: &str, parent_claim: &str) -> bool {
    let candidate = candidate_claim.trim();
    let parent = parent_claim.trim();
    if candidate.is_empty() || parent.is_empty() {
        return false;
    }
    candidate.eq_ignore_ascii_case(parent)
        || token_jaccard(candidate, parent) >= PAST_JACCARD_THRESHOLD
}

/// Filter candidate `source_urls` down to URLs actually discovered during this run.
#[must_use]
pub fn bind_grounded_sources(
    requested_urls: &[String],
    discovered_sources: &HashMap<String, IdeaSource>,
) -> Vec<IdeaSource> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in requested_urls {
        let key = normalize_url_key(raw);
        if key.is_empty() || !seen.insert(key.clone()) {
            continue;
        }
        if let Some(src) = discovered_sources.get(&key) {
            out.push(src.clone());
        }
    }
    out
}

/// Return the matching unproven idea if `fact_content` closely resembles an unconfirmed idea.
///
/// Confirmed ideas (`status == Confirmed` or `user_outcome == Some(Confirmed)`) are ignored
/// here because the user explicitly verified them.
#[must_use]
pub fn fact_matches_unproven_idea<'a>(
    fact_content: &str,
    fact_embedding: Option<&[f32]>,
    ideas: &'a [IdeaRecord],
) -> Option<&'a IdeaRecord> {
    let trimmed = fact_content.trim();
    if trimmed.is_empty() {
        return None;
    }
    for idea in ideas {
        if idea.status == IdeaStatus::Confirmed
            || idea.user_outcome == Some(IdeaUserOutcome::Confirmed)
        {
            continue;
        }
        if let Some(fvec) = fact_embedding {
            if !idea.embedding.is_empty()
                && cosine_similarity(fvec, &idea.embedding) >= UNPROVEN_FACT_COSINE_THRESHOLD
            {
                return Some(idea);
            }
        }
        let idea_text = format!("{} {}", idea.claim, idea.mechanism);
        if token_jaccard(trimmed, &idea.claim) >= UNPROVEN_FACT_JACCARD_THRESHOLD
            || token_jaccard(trimmed, &idea_text) >= UNPROVEN_FACT_JACCARD_THRESHOLD
        {
            return Some(idea);
        }
    }
    None
}

pub(crate) fn normalize_url_key(url: &str) -> String {
    url.trim().trim_end_matches('/').to_ascii_lowercase()
}

fn content_tokens(raw: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "a", "an", "the", "and", "or", "for", "of", "to", "in", "on", "with", "by", "from", "as",
        "is", "are", "be", "that", "this", "it", "using", "use",
    ];
    let mut out = HashSet::new();
    let mut cur = String::new();
    for ch in raw.to_ascii_lowercase().chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.len() > 2 && !STOP.contains(&cur.as_str()) {
                out.insert(cur.clone());
            }
            cur.clear();
        }
    }
    if cur.len() > 2 && !STOP.contains(&cur.as_str()) {
        out.insert(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ideas::types::IdeaTestStatus;
    use chrono::Utc;
    use uuid::Uuid;

    fn sample_idea(claim: &str, status: IdeaStatus, emb: Vec<f32>) -> IdeaRecord {
        IdeaRecord {
            id: Uuid::new_v4(),
            run_id: Uuid::new_v4(),
            agent_id: "owner".into(),
            claim: claim.into(),
            mechanism: "adaptive index partitioning over hot blocks".into(),
            is_wild: false,
            is_code: false,
            novelty_rationale: "new".into(),
            sources: vec![],
            closest_match: None,
            status,
            rejection_reason: None,
            test_status: IdeaTestStatus::NotRun,
            evidence: String::new(),
            embedding: emb,
            user_outcome: None,
            outcome_note: None,
            parent_idea_id: None,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        }
    }

    #[test]
    fn obvious_list_captures_ideas_repeated_across_blind_passes() {
        let pass0 = vec![
            DraftCandidate {
                claim: "Cache frequent embeddings in Redis".into(),
                mechanism: "Store embedding vectors by sha256 key in Redis".into(),
                falsification_test: "Measure latency delta on cache hits".into(),
                is_wild: false,
                is_code: true,
                novelty_rationale: String::new(),
                source_urls: vec![],
                origin: "blind".into(),
            },
            DraftCandidate {
                claim: "Unique hyperbolic manifold quantization".into(),
                mechanism: "Embed hierarchies on Poincare disks".into(),
                falsification_test: "Compare recall at 4 bits".into(),
                is_wild: true,
                is_code: true,
                novelty_rationale: String::new(),
                source_urls: vec![],
                origin: "blind".into(),
            },
        ];
        let pass1 = vec![DraftCandidate {
            claim: "Cache frequent embeddings inside Redis".into(),
            mechanism: "Use sha256 cache keys in Redis for embeddings".into(),
            falsification_test: "Benchmark hit rate".into(),
            is_wild: false,
            is_code: true,
            novelty_rationale: String::new(),
            source_urls: vec![],
            origin: "blind".into(),
        }];
        let obvious = extract_obvious_list(&[pass0, pass1, vec![]]);
        assert_eq!(obvious.len(), 1);
        assert!(obvious[0].contains("Redis"));
    }

    #[test]
    fn structural_filter_drops_missing_mechanism_obvious_and_past_failures() {
        let past = vec![sample_idea(
            "Adaptive index partitioning",
            IdeaStatus::Rejected,
            vec![1.0, 0.0],
        )];
        let missing_mech = DraftCandidate {
            claim: "Better retrieval quality".into(),
            mechanism: "improve it".into(),
            falsification_test: "run retrieval eval".into(),
            is_wild: false,
            is_code: false,
            novelty_rationale: String::new(),
            source_urls: vec![],
            origin: "research".into(),
        };
        assert!(structural_filter(&missing_mech, &[0.0, 1.0], &[], &past, &[]).is_some());

        let repeats_past = DraftCandidate {
            claim: "Adaptive index partitioning".into(),
            mechanism: "partition hot blocks dynamically across shards".into(),
            falsification_test: "Measure p99 search latency".into(),
            is_wild: false,
            is_code: true,
            novelty_rationale: String::new(),
            source_urls: vec![],
            origin: "research".into(),
        };
        let reason = structural_filter(&repeats_past, &[1.0, 0.0], &[], &past, &[])
            .expect("must reject past failure");
        assert!(reason.contains("past failure"));
    }

    #[test]
    fn parent_claim_restatement_drops_repeats_and_keeps_extensions() {
        assert!(parent_claim_restatement(
            "Skip-list eviction for critical tokens",
            "Skip-list eviction for critical tokens"
        ));
        assert!(!parent_claim_restatement(
            "Hierarchical skip-list eviction by session",
            "Skip-list eviction for critical tokens"
        ));
    }

    #[test]
    fn fact_matches_unproven_idea_skips_unproven_but_allows_confirmed() {
        let unproven = sample_idea(
            "Hyperbolic Poincare tree quantization improves recall",
            IdeaStatus::Selected,
            vec![1.0, 0.0],
        );
        let confirmed = sample_idea(
            "Verified latency optimization",
            IdeaStatus::Confirmed,
            vec![0.0, 1.0],
        );
        let list = [unproven.clone(), confirmed];
        assert!(
            fact_matches_unproven_idea(
                "Hyperbolic Poincare tree quantization improves recall",
                Some(&[0.95, 0.05]),
                &list,
            )
            .is_some()
        );
        assert!(
            fact_matches_unproven_idea("Verified latency optimization", Some(&[0.0, 1.0]), &list,)
                .is_none()
        );
    }
}
