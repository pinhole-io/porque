use super::*;

pub(super) fn stress_hint_selection(
    base: &[Uuid],
    stress_pool: &[Uuid],
    k: usize,
    push: bool,
) -> Vec<Uuid> {
    let mut v = base.to_vec();
    if push && !stress_pool.is_empty() && k.is_multiple_of(6) {
        for id in stress_pool.iter().take(40).copied() {
            v.push(id);
        }
        v.sort();
        v.dedup();
        if v.len() > 64 {
            v.truncate(64);
        }
    }
    v
}

pub(super) fn stress_opts_mix(k: usize, push: bool, o: &mut RetrieveOpts) {
    if push {
        o.similarity_candidate_limit = match k % 5 {
            0 | 4 => 128,
            _ => 16,
        };
        o.fallback_candidate_limit = if k % 5 == 2 { 512 } else { 96 };
        o.max_budget_items = (2 + (k % 23)).clamp(1, 32);
        o.minimum_loaded_before_fallback = match k % 11 {
            0 | 1 => 2,
            2 | 3 => 32,
            _ => 14,
        };
        if k.is_multiple_of(8) {
            o.max_goal_items = 0;
            o.include_latest_profile = false;
        } else if k % 8 == 1 {
            o.max_goal_items = 8;
            o.include_latest_profile = true;
        }
        o.include_non_stable_memories = k.is_multiple_of(2);
        return;
    }
    if k.is_multiple_of(3) {
        o.include_non_stable_memories = true;
    }
    if k.is_multiple_of(4) {
        o.max_budget_items = 6;
    }
}

pub(super) async fn stress_reinforce_push(
    k: usize,
    out: &RetrievalOutput,
    ids: &SeedIds,
    store: &PostgresMemoryStore,
    scope: &AgentScope,
    sid: Option<Uuid>,
) -> Result<(), PorqueMemoryError> {
    match k % 11 {
        0 | 2 | 5 => {
            let n = out.items.len().max(1);
            if let Some(sm) = out.items.get(k % n) {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Retrieved,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Retrieved id={} (rank_ix {})",
                    short_id(sm.memory.id),
                    k % n,
                );
            }
        }
        3 | 7 => {
            let target = if k.is_multiple_of(2) {
                ids.alt_pattern
            } else {
                ids.exec_pattern
            };
            reinforce_pathway(
                store,
                scope,
                target,
                PathwayOutcome::Ignored,
                None,
                None,
                sid,
            )
            .await?;
            println!("    → push stress Ignored pattern id={}", short_id(target));
        }
        4 => {
            reinforce_pathway(
                store,
                scope,
                ids.artifact,
                PathwayOutcome::MissedButNeeded,
                None,
                Some(Uuid::new_v4()),
                sid,
            )
            .await?;
            println!(
                "    → push stress Missed artifact id={}",
                short_id(ids.artifact)
            );
        }
        10 => {
            if let Some(sm) = out.items.first() {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Ignored,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Ignored top-ranked id={}",
                    short_id(sm.memory.id)
                );
            }
        }
        _ => {
            let n = out.items.len().max(1);
            if let Some(sm) = out.items.get((k / 2) % n) {
                reinforce_pathway(
                    store,
                    scope,
                    sm.memory.id,
                    PathwayOutcome::Retrieved,
                    None,
                    None,
                    sid,
                )
                .await?;
                println!(
                    "    → push stress Retrieved fallback id={}",
                    short_id(sm.memory.id)
                );
            }
        }
    }
    Ok(())
}

pub(super) const SCRIPTED_TURNS: usize = 35;

pub(super) fn retrieval_opts_defaults(lexical_scope: &str) -> RetrieveOpts {
    RetrieveOpts {
        redis_hint_key: None,
        redis_hints_degraded_ok: true,
        lexical_fallback_snippet: Some(lexical_scope.into()),
        similarity_candidate_limit: 32,
        fallback_candidate_limit: 48,
        minimum_loaded_before_fallback: 6,
        max_budget_items: 12,
        include_latest_profile: true,
        max_goal_items: 4,
        include_non_stable_memories: false,
        profile_cache_key: Some(format!("agent_scenario/profile:{lexical_scope}")),
        goals_cache_key: Some(format!("agent_scenario/goals:{lexical_scope}")),
        warm_cache_ttl_secs: 180,
    }
}

pub(super) fn print_turn_summary(title: &str, items: &[ScoredMemory], log_count: usize) {
    println!(
        "{title}: {} item(s) in ranked bundle · {} retrieval_log row(s) for this retrieve()",
        items.len(),
        log_count,
    );

    const CLIP_CHARS: usize = 180;
    println!(
        "Detail · prompt-shaped lines (trimmed ~{CLIP_CHARS} chars; run hook kept when present):"
    );
    for (i, sm) in items.iter().enumerate().take(8) {
        let body = format!(
            "{} {}",
            sm.memory.summary.clone().unwrap_or_default(),
            sm.memory.content,
        )
        .replace('\n', " ");
        let clip = clip_prompt_line(&body, CLIP_CHARS);
        println!(
            "  {:>2}. [{}] relevance={:.2} id={} {}",
            i + 1,
            variant_label(&sm.memory.memory_type),
            sm.relevance,
            short_id(sm.memory.id),
            clip
        );
    }
}

pub(super) fn variant_label(mt: &MemoryType) -> &'static str {
    match mt {
        MemoryType::Fact => "Fact",
        MemoryType::Interaction => "Interaction",
        MemoryType::Pattern => "Pattern",
        MemoryType::Artifact => "Artifact",
    }
}

pub(super) fn short_id(u: Uuid) -> String {
    let s = u.to_string();
    s.chars().take(8).collect()
}

pub(super) fn clip_prompt_line(s: &str, max_len: usize) -> String {
    let n = s.chars().count();
    if n <= max_len {
        return s.to_string();
    }

    const HOOK_NEEDLE: &str = "agent_ctx_";
    if let Some(ix) = s.find(HOOK_NEEDLE) {
        let hook_start = ix;
        let tail: String = s[hook_start..].chars().take(96).collect();
        let tail_n = tail.chars().count();
        let sep = 1usize;
        let head_budget = max_len.saturating_sub(tail_n).saturating_sub(sep);
        if head_budget >= 24 {
            let head = truncate_head_word_aware(&s[..hook_start], head_budget);
            return format!("{head}…{tail}");
        }
    }

    let budget = max_len.saturating_sub(1);
    if budget == 0 {
        return "…".into();
    }
    let mut prefix: Vec<char> = s.chars().take(budget).collect();
    if let Some(sp) = prefix.iter().rposition(|c| c.is_whitespace()) {
        let min_kept = (budget * 2).saturating_div(3);
        if sp >= min_kept {
            prefix.truncate(sp);
        }
    }
    format!("{}…", prefix.into_iter().collect::<String>())
}

pub(super) fn truncate_head_word_aware(s: &str, max_len: usize) -> String {
    let cs: Vec<char> = s.chars().collect();
    if cs.len() <= max_len {
        return cs.into_iter().collect();
    }
    let mut prefix: Vec<char> = cs.iter().take(max_len).copied().collect();
    if let Some(sp) = prefix.iter().rposition(|c| c.is_whitespace()) {
        let min_kept = (max_len * 2).saturating_div(3);
        if sp >= min_kept {
            prefix.truncate(sp);
        }
    }
    prefix.into_iter().collect()
}

pub(super) fn fake_embedding(seed: &str, dims: usize) -> Vec<f32> {
    let b = seed.as_bytes();
    (0..dims)
        .map(|i| {
            let v = if b.is_empty() { 0_u8 } else { b[i % b.len()] };
            (v as f32 / 260.0) + ((i % 7) as f32 * 0.02)
        })
        .collect()
}
