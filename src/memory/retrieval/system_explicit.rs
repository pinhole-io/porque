use super::*;

impl MemoryRetriever {
    #[cfg(feature = "server")]
    #[must_use]
    pub fn with_system_one(mut self, system_one: Option<crate::llm::SystemOneClient>) -> Self {
        self.system_one = system_one;
        self
    }

    pub fn with_warm(
        store: Arc<PostgresMemoryStore>,
        vector: Arc<dyn MemoryVectorIndex + Send + Sync>,
        hints: Arc<dyn HotContextCache + Send + Sync>,
        warm: Arc<dyn WarmPathBlobCache + Send + Sync>,
    ) -> Self {
        Self {
            store,
            vector,
            hints,
            warm: Some(warm),
            #[cfg(feature = "server")]
            system_one: None,
        }
    }

    pub(super) async fn explicit_voice(&self, query: &RetrievalQuery) -> Option<ExplicitVoice> {
        let heuristic = derive_explicit_voice(query);
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            if let Some(voice) = judge_explicit_voice(system_one, query).await {
                return Some(voice);
            }
        }
        heuristic
    }

    pub(super) async fn rerank_with_system_one(
        &self,
        query: &RetrievalQuery,
        items: Vec<ScoredMemory>,
    ) -> Vec<ScoredMemory> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return rerank_memories_system_one(system_one, query, items).await;
        }
        let _ = query;
        items
    }

    pub(super) async fn contradiction_system_one_winners(
        &self,
        query: &RetrievalQuery,
        scored: &[ScoredMemory],
        contradictions: &[ContradictionRecord],
    ) -> HashMap<Uuid, Uuid> {
        #[cfg(feature = "server")]
        if let Some(system_one) = &self.system_one {
            return judge_contradiction_winners(system_one, query, scored, contradictions).await;
        }
        let _ = (query, scored, contradictions);
        HashMap::new()
    }

    pub(super) async fn resolve_profile_snapshot(
        store: Arc<PostgresMemoryStore>,
        scope: &AgentScope,
        warm: Option<Arc<dyn WarmPathBlobCache + Send + Sync>>,
        opts: &RetrieveOpts,
    ) -> Result<Option<UserProfileVersion>, PorqueMemoryError> {
        match (&warm, &opts.profile_cache_key) {
            (Some(cache), Some(key)) => {
                if let Some(v) = cache.get_json(key).await? {
                    if let Ok(p) = serde_json::from_value::<UserProfileVersion>(v.clone()) {
                        return Ok(Some(p));
                    }
                }
                let db = store.fetch_latest_profile(scope).await?;
                if let Some(ref profile) = db {
                    let json = serde_json::to_value(profile).map_err(|e| {
                        PorqueMemoryError::InvalidState(format!("profile serde: {e}"))
                    })?;
                    cache
                        .set_json(key.as_str(), json, opts.warm_cache_ttl_secs)
                        .await?;
                }
                Ok(db)
            }
            _ => store.fetch_latest_profile(scope).await,
        }
    }

    pub(super) async fn resolve_active_goals_cached(
        store: Arc<PostgresMemoryStore>,
        scope: &AgentScope,
        warm: Option<Arc<dyn WarmPathBlobCache + Send + Sync>>,
        query: &RetrievalQuery,
        opts: &RetrieveOpts,
    ) -> Result<Vec<GoalRecord>, PorqueMemoryError> {
        if query.active_goal_ids.is_empty() || opts.max_goal_items == 0 {
            return Ok(Vec::new());
        }
        match (&warm, &opts.goals_cache_key) {
            (Some(cache), Some(key)) => {
                if let Some(raw) = cache.get_json(key).await? {
                    if let Ok(env) = serde_json::from_value::<GoalsCacheEnvelope>(raw.clone()) {
                        let g = finalize_cached_goals(env.goals, query, opts.max_goal_items);
                        return Ok(g);
                    }
                }
                let mut g = store
                    .fetch_active_goals_by_ids(scope, &query.active_goal_ids)
                    .await?;
                g = sort_goals_by_query_order(g, &query.active_goal_ids);
                g.truncate(opts.max_goal_items);
                let env =
                    serde_json::to_value(GoalsCacheEnvelope { goals: g.clone() }).map_err(|e| {
                        PorqueMemoryError::InvalidState(format!("goals cache serde: {e}"))
                    })?;
                cache
                    .set_json(key.as_str(), env, opts.warm_cache_ttl_secs)
                    .await?;
                Ok(g)
            }
            _ => {
                let mut g = store
                    .fetch_active_goals_by_ids(scope, &query.active_goal_ids)
                    .await?;
                g = sort_goals_by_query_order(g, &query.active_goal_ids);
                g.truncate(opts.max_goal_items);
                Ok(g)
            }
        }
    }
}

#[cfg(feature = "server")]
pub(super) async fn judge_contradiction_winners(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    scored: &[ScoredMemory],
    contradictions: &[ContradictionRecord],
) -> HashMap<Uuid, Uuid> {
    use superglue::judge::{JudgeInput, JudgeItem};

    let mut pairs = Vec::new();
    for c in contradictions {
        let a = scored.iter().find(|s| s.memory.id == c.memory_a_id);
        let b = scored.iter().find(|s| s.memory.id == c.memory_b_id);
        if let (Some(a), Some(b)) = (a, b) {
            pairs.push((c, a, b));
        }
    }
    if pairs.is_empty() {
        return HashMap::new();
    }

    let mut pair_json = Vec::new();
    let mut items = Vec::new();
    for (c, a, b) in &pairs {
        items.push(
            JudgeItem::new(c.id.to_string())
                .option(a.memory.id.to_string(), memory_line(&a.memory))
                .option(b.memory.id.to_string(), memory_line(&b.memory)),
        );
        pair_json.push(serde_json::json!({
            "contradiction_id": c.id,
            "domain": c.domain,
            "a": { "id": a.memory.id, "summary": memory_line(&a.memory) },
            "b": { "id": b.memory.id, "summary": memory_line(&b.memory) },
        }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "pairs": pair_json,
    });
    tracing::info!(
        model = %system_one.model(),
        pairs = pairs.len(),
        "retrieval: contradiction started"
    );
    let Ok(verdict) = system_one
        .judge(
            retrieval_judge("contradiction"),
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
    for (c, a, b) in pairs {
        let Some(choice) = mapped
            .get(&c.id.to_string())
            .and_then(|value| value.as_text())
        else {
            continue;
        };
        let Ok(winner) = Uuid::parse_str(choice) else {
            continue;
        };
        if winner == a.memory.id || winner == b.memory.id {
            out.insert(c.id, winner);
        }
    }
    tracing::info!(winners = out.len(), "retrieval: contradiction finished");
    out
}

pub(super) fn decay_from_rank(rank: usize) -> f32 {
    (1.0_f32 - rank as f32 * 0.035_f32).clamp(0.08_f32, 1.0_f32)
}

#[cfg(feature = "server")]
pub(super) async fn judge_explicit_voice(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
) -> Option<ExplicitVoice> {
    use superglue::judge::JudgeInput;

    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "explicit_instruction": query
            .explicit_instruction
            .as_deref()
            .map(|s| crate::llm::clip_state(s, 160)),
    });
    tracing::info!(model = %system_one.model(), "retrieval: voice started");
    let verdict = system_one
        .judge(retrieval_judge("explicit_voice"), JudgeInput::json(state))
        .await
        .ok()?;
    let choice = verdict.text("voice")?;
    tracing::info!("retrieval: voice finished");
    match choice {
        "concise" => Some(ExplicitVoice::Concise),
        "detailed" => Some(ExplicitVoice::Detailed),
        _ => None,
    }
}

#[cfg(feature = "server")]
pub(super) async fn rerank_memories_system_one(
    system_one: &crate::llm::SystemOneClient,
    query: &RetrievalQuery,
    mut items: Vec<ScoredMemory>,
) -> Vec<ScoredMemory> {
    use superglue::judge::{JudgeInput, JudgeItem};

    if items.is_empty() {
        return items;
    }
    items.sort_by(|a, b| {
        b.relevance
            .partial_cmp(&a.relevance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cap = items.len().min(16);
    let mut mem_json = Vec::new();
    let mut judge_items = Vec::new();
    for sm in items.iter().take(cap) {
        judge_items.push(JudgeItem::new(sm.memory.id.to_string()));
        mem_json.push(serde_json::json!({
            "id": sm.memory.id,
            "type": format!("{:?}", sm.memory.memory_type),
            "summary": memory_line(&sm.memory),
        }));
    }
    let state = serde_json::json!({
        "query": crate::llm::clip_state(&query.embedding_source_text, 400),
        "mode": query.mode,
        "memories": mem_json,
    });
    tracing::info!(
        model = %system_one.model(),
        candidates = cap,
        "retrieval: rerank started"
    );
    let Ok(verdict) = system_one
        .judge(
            retrieval_judge("rerank"),
            JudgeInput::json(state).with_items(judge_items),
        )
        .await
    else {
        return items;
    };
    let Some(mapped) = verdict.map("scores") else {
        return items;
    };
    for sm in items.iter_mut().take(cap) {
        if let Some(score) = mapped
            .get(&sm.memory.id.to_string())
            .and_then(|value| value.as_number())
        {
            sm.relevance = (score / 2.0).clamp(0.0, 1.0) as f32;
        }
    }
    tracing::info!("retrieval: rerank finished");
    items
}

pub(super) fn derive_explicit_voice(q: &RetrievalQuery) -> Option<ExplicitVoice> {
    let blob = format!(
        "{} {}",
        q.explicit_instruction.clone().unwrap_or_default(),
        q.embedding_source_text
    )
    .to_ascii_lowercase();
    if blob.contains("short") || blob.contains("concise") || blob.contains("terse") {
        Some(ExplicitVoice::Concise)
    } else if blob.contains("long") || blob.contains("detailed") || blob.contains("thorough") {
        Some(ExplicitVoice::Detailed)
    } else {
        None
    }
}

pub(super) fn aligns_explicit_voice(voice: &ExplicitVoice, sm: &ScoredMemory) -> bool {
    let text = format!(
        "{} {}",
        sm.memory.summary.clone().unwrap_or_default(),
        sm.memory.content
    )
    .to_ascii_lowercase();
    match voice {
        ExplicitVoice::Concise => {
            text.contains("concise")
                || text.contains("terse")
                || text.contains("short")
                || text.contains("brief")
        }
        ExplicitVoice::Detailed => {
            text.contains("detail")
                || text.contains("long")
                || text.contains("thorough")
                || text.contains("deep")
        }
    }
}

pub(super) fn active_projects_overlap(
    query_projects: &HashSet<&str>,
    memory: &MemoryRecord,
) -> bool {
    if memory.projects.is_empty() {
        return true;
    }
    if query_projects.is_empty() {
        return true;
    }
    memory
        .projects
        .iter()
        .any(|p| query_projects.contains(p.as_str()))
}

pub(super) fn relevance_combine(
    memory_type: &MemoryType,
    semantic_like: f32,
    lexical: f32,
    applies: f32,
    importance: f32,
) -> f32 {
    let importance_norm = importance.clamp(0.0, 1.0);
    match memory_type {
        MemoryType::Pattern => {
            semantic_like * 0.35_f32
                + applies * 0.35_f32
                + importance_norm * 0.2_f32
                + lexical * 0.1_f32
        }
        MemoryType::Interaction => {
            semantic_like * 0.55_f32 + lexical * 0.25_f32 + importance_norm * 0.2_f32
        }
        MemoryType::Fact => semantic_like * 0.5_f32 + lexical * 0.2_f32 + importance_norm * 0.3_f32,
        MemoryType::Artifact => {
            semantic_like * 0.45_f32 + lexical * 0.25_f32 + importance_norm * 0.3_f32
        }
    }
}
