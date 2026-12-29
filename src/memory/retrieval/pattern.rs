use super::system_explicit::{aligns_explicit_voice, derive_explicit_voice};
use super::*;

impl MemoryRetriever {
    pub(super) async fn pattern_applies_overrides(
        &self,
        query: &RetrievalQuery,
        memories: &[MemoryRecord],
    ) -> HashMap<Uuid, f32> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_pattern_applies(system_one, query, memories).await;
        }
        let _ = (query, memories);
        HashMap::new()
    }

    pub(super) async fn pattern_cluster_system_one_winners(
        &self,
        query: &RetrievalQuery,
        ranked: &[ScoredMemory],
        applies_overrides: &HashMap<Uuid, f32>,
    ) -> HashMap<String, Uuid> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_pattern_clusters(system_one, query, ranked, applies_overrides).await;
        }
        let _ = (query, ranked, applies_overrides);
        HashMap::new()
    }
}

#[cfg(feature = "server")]
pub(super) async fn judge_pattern_clusters(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    ranked: &[ScoredMemory],
    applies_overrides: &HashMap<Uuid, f32>,
) -> HashMap<String, Uuid> {
    use superglue::judge::{JudgeInput, JudgeItem};

    let mut keyed: HashMap<String, Vec<&ScoredMemory>> = HashMap::new();
    for sm in ranked {
        if matches!(sm.memory.memory_type, MemoryType::Pattern) {
            keyed
                .entry(grouping_key_pattern(&sm.memory))
                .or_default()
                .push(sm);
        }
    }
    let mut close = Vec::new();
    for (key, mut cluster) in keyed {
        if cluster.len() < 2 {
            continue;
        }
        cluster.sort_by(|a, b| pattern_rank_cmp(a, b, None, query, applies_overrides));
        let top = applies_score_with_overrides(&cluster[0].memory, query, applies_overrides);
        let next = applies_score_with_overrides(&cluster[1].memory, query, applies_overrides);
        if (top - next).abs() < query.pattern_conflict_delta_threshold {
            close.push((key, cluster));
        }
    }
    if close.is_empty() {
        return HashMap::new();
    }

    let mut cluster_json = Vec::new();
    let mut items = Vec::new();
    for (key, cluster) in &close {
        let mut item = JudgeItem::new(key.clone());
        let mut members = Vec::new();
        for sm in cluster.iter().take(4) {
            item = item.option(sm.memory.id.to_string(), memory_line(&sm.memory));
            members.push(serde_json::json!({
                "id": sm.memory.id,
                "summary": memory_line(&sm.memory),
            }));
        }
        items.push(item);
        cluster_json.push(serde_json::json!({ "key": key, "members": members }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "clusters": cluster_json,
    });
    tracing::info!(
        model = %system_one.model(),
        clusters = close.len(),
        "retrieval: pattern cluster started"
    );
    let Ok(verdict) = system_one
        .judge(
            retrieval_judge("pattern_clusters"),
            JudgeInput::json(state).with_items(items),
        )
        .await
    else {
        return HashMap::new();
    };
    let Some(mapped) = verdict.map("winners") else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for (key, cluster) in close {
        let Some(choice) = mapped.get(&key).and_then(|value| value.as_text()) else {
            continue;
        };
        let Ok(winner) = Uuid::parse_str(choice) else {
            continue;
        };
        if cluster.iter().any(|sm| sm.memory.id == winner) {
            out.insert(key, winner);
        }
    }
    tracing::info!(winners = out.len(), "retrieval: pattern cluster finished");
    out
}

pub(super) const PATTERN_MATCH_CUTOFF: f32 = 0.12;

pub(super) const PATTERN_NOUL_CUTOFF: f32 = 0.5;

pub(super) fn applies_score(memory: &MemoryRecord, query: &RetrievalQuery) -> f32 {
    memory
        .applies_when
        .as_ref()
        .map(|c| c.match_score(query))
        .unwrap_or(1.0_f32)
}

pub(super) fn applies_score_with_overrides(
    memory: &MemoryRecord,
    query: &RetrievalQuery,
    overrides: &HashMap<Uuid, f32>,
) -> f32 {
    overrides
        .get(&memory.id)
        .copied()
        .unwrap_or_else(|| applies_score(memory, query))
}

pub fn lexical_overlap(question: &str, memory_blob: &str) -> f32 {
    let qtokens = normalize_tokens(question);
    if qtokens.is_empty() {
        return 0.0;
    }
    let corpus = normalize_tokens(memory_blob)
        .into_iter()
        .collect::<HashSet<_>>();
    if corpus.is_empty() {
        return 0.0;
    }
    let hits = qtokens.iter().filter(|t| corpus.contains(*t)).count() as f32;
    (hits / (qtokens.len() as f32).sqrt()).clamp(0.0, 1.0)
}

pub(super) fn normalize_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in raw.to_ascii_lowercase().chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(cur.clone());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub(super) fn eq_ci(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

pub(super) fn grouping_key_pattern(m: &MemoryRecord) -> String {
    let dom = m.domain.clone().unwrap_or_default();
    let pref = m
        .applies_when
        .as_ref()
        .and_then(|x| x.preference_group.clone())
        .unwrap_or_default();
    format!("{dom}:{pref}")
}

pub(super) fn recency_stamp(sm: &ScoredMemory) -> i64 {
    sm.memory
        .last_reinforced
        .map(|d| d.timestamp())
        .unwrap_or_else(|| sm.memory.updated_at.timestamp())
}

pub(super) fn pattern_rank_cmp(
    a: &ScoredMemory,
    b: &ScoredMemory,
    explicit: Option<&ExplicitVoice>,
    query: &RetrievalQuery,
    applies_overrides: &HashMap<Uuid, f32>,
) -> std::cmp::Ordering {
    let boost = |sm: &ScoredMemory| {
        explicit
            .map(|v| aligns_explicit_voice(v, sm))
            .unwrap_or(false)
    };
    boost(b)
        .cmp(&boost(a))
        .then_with(|| {
            applies_score_with_overrides(&b.memory, query, applies_overrides)
                .partial_cmp(&applies_score_with_overrides(
                    &a.memory,
                    query,
                    applies_overrides,
                ))
                .unwrap()
        })
        .then_with(|| b.relevance.partial_cmp(&a.relevance).unwrap())
        .then_with(|| recency_stamp(b).cmp(&recency_stamp(a)))
        .then_with(|| b.memory.id.cmp(&a.memory.id))
}

pub fn reconcile_pattern_preferences(
    query: &RetrievalQuery,
    prior_explicit_voice: Option<ExplicitVoice>,
    ranked: Vec<ScoredMemory>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
) -> Result<Vec<ScoredMemory>, PorqueMemoryError> {
    reconcile_pattern_preferences_inner(
        query,
        prior_explicit_voice,
        ranked,
        retrieval_query_id,
        session_id,
        logs,
        &HashMap::new(),
        &HashMap::new(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reconcile_pattern_preferences_inner(
    query: &RetrievalQuery,
    prior_explicit_voice: Option<ExplicitVoice>,
    ranked: Vec<ScoredMemory>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    logs: &mut Vec<RetrievalLogEntry>,
    applies_overrides: &HashMap<Uuid, f32>,
    cluster_winners: &HashMap<String, Uuid>,
) -> Result<Vec<ScoredMemory>, PorqueMemoryError> {
    let explicit = derive_explicit_voice(query).or(prior_explicit_voice);

    let mut patterns = Vec::<ScoredMemory>::new();
    let mut remainder = Vec::<ScoredMemory>::new();
    for sm in ranked {
        if matches!(sm.memory.memory_type, MemoryType::Pattern) {
            patterns.push(sm);
        } else {
            remainder.push(sm);
        }
    }

    let mut keyed: HashMap<String, Vec<ScoredMemory>> = HashMap::new();
    for sm in patterns {
        keyed
            .entry(grouping_key_pattern(&sm.memory))
            .or_default()
            .push(sm);
    }

    let mut winners = Vec::<ScoredMemory>::new();
    for (key, mut cluster) in keyed {
        cluster.sort_by(|a, b| pattern_rank_cmp(a, b, explicit.as_ref(), query, applies_overrides));

        let best = cluster_winners
            .get(&key)
            .and_then(|id| cluster.iter().find(|sm| sm.memory.id == *id).cloned())
            .or_else(|| cluster.first().cloned())
            .unwrap();

        winners.push(best.clone());

        for loser in cluster
            .into_iter()
            .filter(|sm| sm.memory.id != best.memory.id)
        {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(loser.memory.id),
                action: format!("filtered_pattern_conflict:{key}"),
                scores_json: serde_json::json!({"winner": best.memory.id.to_string()}),
            });
        }
    }

    remainder.extend(winners);

    remainder.sort_by(|a, b| {
        let pa = bucket_priority(&a.memory.memory_type);
        let pb = bucket_priority(&b.memory.memory_type);
        pa.cmp(&pb)
            .then_with(|| {
                b.relevance
                    .partial_cmp(&a.relevance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.similarity
                    .partial_cmp(&a.similarity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| b.memory.id.cmp(&a.memory.id))
    });

    Ok(remainder)
}
