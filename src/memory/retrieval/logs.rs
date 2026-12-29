use super::pattern::{
    applies_score_with_overrides, eq_ci, reconcile_pattern_preferences_inner, PATTERN_MATCH_CUTOFF,
    PATTERN_NOUL_CUTOFF,
};
use super::system_explicit::{active_projects_overlap, decay_from_rank, relevance_combine};
use super::*;

impl MemoryRetriever {
    pub fn new(
        store: Arc<PostgresMemoryStore>,
        vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
        hints: Arc<dyn HotContextCache + Send + Sync>,
    ) -> Self {
        Self {
            store,
            vector,
            hints,
            warm: None,
            #[cfg(feature = "server")]
            system_one: None,
        }
    }

    pub async fn retrieve(
        &self,
        scope: &AgentScope,
        query: &RetrievalQuery,
        retrieval_query_id: Uuid,
        session_id: Option<Uuid>,
        opts: RetrieveOpts,
    ) -> Result<(RetrievalOutput, Vec<RetrievalLogEntry>), PorqueMemoryError> {
        let profile_snapshot = if opts.include_latest_profile {
            Self::resolve_profile_snapshot(self.store.clone(), scope, self.warm.clone(), &opts)
                .await?
        } else {
            None
        };

        let active_goals = Self::resolve_active_goals_cached(
            self.store.clone(),
            scope,
            self.warm.clone(),
            query,
            &opts,
        )
        .await?;

        let mut degraded = RetrievalDegraded::None;
        let mut sim = HashMap::<Uuid, f32>::new();
        let mut ordered = Vec::<Uuid>::new();

        if self.vector.is_real_index() {
            match self
                .vector
                .search_similar(scope, &query.query_vector, opts.similarity_candidate_limit)
                .await
            {
                Ok(ids) => {
                    for (rank, id) in ids.into_iter().enumerate() {
                        sim.insert(id, decay_from_rank(rank));
                        ordered.push(id);
                    }
                }
                Err(e) => {
                    degraded = RetrievalDegraded::VectorError {
                        detail: format!("{e:?}"),
                    };
                }
            }
        }

        if let Some(k) = &opts.redis_hint_key {
            let hinted: Vec<Uuid> = if opts.redis_hints_degraded_ok {
                match self.hints.get_hint_ids(k).await {
                    Ok(v) => v.unwrap_or_default(),
                    Err(_) => vec![],
                }
            } else {
                self.hints.get_hint_ids(k).await?.unwrap_or_default()
            };
            for h in hinted.into_iter() {
                if !ordered.contains(&h) {
                    ordered.push(h);
                }
                sim.entry(h).or_insert(0.55_f32);
            }
        }

        let mut uniq = Vec::<Uuid>::new();
        let mut seen = HashSet::new();
        for id in ordered.iter().copied() {
            if seen.insert(id) {
                uniq.push(id);
            }
        }

        let mut memories = self.store.fetch_memories(scope, &uniq).await?;

        if memories.len() < opts.minimum_loaded_before_fallback {
            if let Some(s) = &opts.lexical_fallback_snippet {
                if s.trim().len() >= 3 {
                    let fb = self
                        .store
                        .fallback_candidates(
                            scope,
                            query.temporal_anchor,
                            Some(s.trim()),
                            opts.fallback_candidate_limit,
                        )
                        .await?;
                    for m in fb {
                        let mid = m.id;
                        if seen.insert(mid) {
                            uniq.push(mid);
                            memories.push(m);
                            sim.entry(mid).or_insert(0.4_f32);
                        }
                    }
                }
            }
        }

        memories.sort_by_key(|m| m.id);

        let mem_ids: Vec<Uuid> = memories.iter().map(|m| m.id).collect();
        let superseded: HashSet<Uuid> = if mem_ids.is_empty() {
            HashSet::new()
        } else {
            self.store
                .superseded_targets_among_ids(scope, &mem_ids)
                .await?
                .into_iter()
                .collect()
        };

        let vocal = self.explicit_voice(query).await;

        let applies_overrides = self.pattern_applies_overrides(query, &memories).await;

        let (filtered_scored, mut logs) = filter_and_precursor_logs(
            query,
            &memories,
            &sim,
            vocal,
            retrieval_query_id,
            session_id,
            &superseded,
            !opts.include_non_stable_memories,
            &applies_overrides,
        )?;

        let cluster_winners = self
            .pattern_cluster_system_one_winners(query, &filtered_scored, &applies_overrides)
            .await;

        let merged = reconcile_pattern_preferences_inner(
            query,
            vocal,
            filtered_scored,
            retrieval_query_id,
            session_id,
            &mut logs,
            &applies_overrides,
            &cluster_winners,
        )?;

        let contradiction_ids: Vec<Uuid> = merged.iter().map(|s| s.memory.id).collect();
        let active_contradictions = self
            .store
            .fetch_active_contradictions_touching_any(scope, &contradiction_ids)
            .await?;

        let system_one_winners = self
            .contradiction_system_one_winners(query, &merged, &active_contradictions)
            .await;

        let merged = apply_contradiction_resolution(
            merged,
            &active_contradictions,
            retrieval_query_id,
            session_id,
            &mut logs,
            &system_one_winners,
        );

        let merged = self.rerank_with_system_one(query, merged).await;
        let budgeted = prioritize_within_budget(&merged, opts.max_budget_items);

        for sel in budgeted.iter() {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(sel.memory.id),
                action: "selected".into(),
                scores_json: serde_json::json!({
                     "similarity": sel.similarity,
                     "relevance": sel.relevance,
                }),
            });
        }

        self.store.append_retrieval_logs(scope, &logs).await?;

        Ok((
            RetrievalOutput {
                items: budgeted.clone(),
                profile_snapshot,
                active_goals,
                degraded,
            },
            logs.clone(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn filter_and_precursor_logs(
    query: &RetrievalQuery,
    memories: &[MemoryRecord],
    sim: &HashMap<Uuid, f32>,
    _explicit_voice: Option<ExplicitVoice>,
    retrieval_query_id: Uuid,
    session_id: Option<Uuid>,
    superseded: &HashSet<Uuid>,
    hide_non_stable: bool,
    applies_overrides: &HashMap<Uuid, f32>,
) -> Result<(Vec<ScoredMemory>, Vec<RetrievalLogEntry>), PorqueMemoryError> {
    let anchor = query.temporal_anchor;

    let question = format!(
        "{} {}",
        query.embedding_source_text.trim(),
        query.explicit_instruction.clone().unwrap_or_default()
    );

    let qh: HashSet<&str> = query.active_projects.iter().map(|x| x.as_str()).collect();
    let mut logs = Vec::new();
    let mut out = Vec::new();

    for memory in memories {
        if !memory.active_at(anchor) {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_temporal".into(),
                scores_json: serde_json::json!({}),
            });
            continue;
        }

        if superseded.contains(&memory.id) {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_superseded_successor_exists".into(),
                scores_json: serde_json::json!({}),
            });
            continue;
        }

        if hide_non_stable
            && matches!(
                memory.state,
                MemoryState::Contested | MemoryState::Restructuring,
            )
        {
            logs.push(RetrievalLogEntry {
                retrieval_query_id,
                session_id,
                memory_id: Some(memory.id),
                action: "filtered_memory_state".into(),
                scores_json: serde_json::json!({"state": memory.state.as_str()}),
            });
            continue;
        }

        match memory.memory_type {
            MemoryType::Fact | MemoryType::Artifact => {
                if let Some(dm) = &query.topic_domain {
                    let dm_ok = memory
                        .domain
                        .as_deref()
                        .map(|x| eq_ci(dm, x))
                        .unwrap_or(false);
                    let pj = memory
                        .projects
                        .iter()
                        .any(|p| qh.iter().copied().any(|qp| eq_ci(qp, p)));
                    if !dm_ok && !pj {
                        logs.push(RetrievalLogEntry {
                            retrieval_query_id,
                            session_id,
                            memory_id: Some(memory.id),
                            action: "filtered_fact_domain".into(),
                            scores_json: serde_json::json!({"wanted": dm}),
                        });
                        continue;
                    }
                }
                if !active_projects_overlap(&qh, memory) && !memory.projects.is_empty() {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_fact_projects".into(),
                        scores_json: serde_json::json!({}),
                    });
                    continue;
                }
            }
            MemoryType::Interaction => {
                let blob = memory.summary.clone().unwrap_or_default() + " " + &memory.content;
                let lex = lexical_overlap(&question, &blob);
                let proj = active_projects_overlap(&qh, memory);
                if lex < 0.06 && !proj {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_interaction_signal".into(),
                        scores_json: serde_json::json!({"lex": lex}),
                    });
                    continue;
                }
            }
            MemoryType::Pattern => {
                let system_one = applies_overrides.contains_key(&memory.id);
                let ctx = applies_score_with_overrides(memory, query, applies_overrides);
                let cutoff = if system_one {
                    PATTERN_NOUL_CUTOFF
                } else {
                    PATTERN_MATCH_CUTOFF
                };
                if ctx < cutoff && (system_one || memory.applies_when.is_some()) {
                    logs.push(RetrievalLogEntry {
                        retrieval_query_id,
                        session_id,
                        memory_id: Some(memory.id),
                        action: "filtered_pattern_context".into(),
                        scores_json: serde_json::json!({
                            "match": ctx,
                            "source": if system_one { "system_one" } else { "match_score" },
                        }),
                    });
                    continue;
                }
            }
        }

        let blob = memory.summary.clone().unwrap_or_default() + " " + &memory.content;
        let lex = lexical_overlap(&question, &blob);
        let mut semantic = sim.get(&memory.id).copied().unwrap_or(lex * 0.55_f32);
        semantic = semantic.clamp(0.0, 1.0);

        let applies = applies_score_with_overrides(memory, query, applies_overrides);
        let rel = relevance_combine(
            &memory.memory_type,
            semantic,
            lex,
            applies,
            memory.importance,
        );

        out.push(ScoredMemory {
            similarity: semantic,
            relevance: rel,
            memory: memory.clone(),
        });
    }

    Ok((out, logs))
}

pub fn prioritize_within_budget(
    candidates: &[ScoredMemory],
    max_items: usize,
) -> Vec<ScoredMemory> {
    let mut v = candidates.to_vec();
    v.sort_by(|a, b| {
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
            .then_with(|| b.memory.updated_at.cmp(&a.memory.updated_at))
            .then_with(|| a.memory.id.cmp(&b.memory.id))
    });
    v.truncate(max_items);
    v
}
