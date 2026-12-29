use super::*;

#[test]
fn lexical_overlap_scoring() {
    let s = lexical_overlap(
        "rust porque memory architecture",
        "we discussed porque memory rust",
    );
    assert!(s > 0.35);
}

#[test]
fn pattern_conflict_prefers_explicit_alignment() {
    let qid = Uuid::new_v4();

    let p1 = MemoryRecord {
        id: Uuid::new_v4(),
        content: "User prefers terse answers in execution mode".into(),
        summary: None,
        memory_type: MemoryType::Pattern,
        valid_from: Utc::now(),
        valid_until: None,
        confidence: 0.9,
        importance: 0.7,
        applies_when: None,
        projects: vec![],
        domain: Some("style".into()),
        supersedes_id: None,
        source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state: crate::memory::MemoryState::Stable,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };

    let p2 = MemoryRecord {
        id: Uuid::new_v4(),
        content: "User prefers long detailed explorations".into(),
        summary: None,
        memory_type: MemoryType::Pattern,
        valid_from: Utc::now(),
        valid_until: None,
        confidence: 0.88,
        importance: 0.72,
        applies_when: None,
        projects: vec![],
        domain: Some("style".into()),
        supersedes_id: None,
        source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state: crate::memory::MemoryState::Stable,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };

    let sm1 = ScoredMemory {
        memory: p1.clone(),
        similarity: 0.9,
        relevance: 0.8,
    };
    let sm2 = ScoredMemory {
        memory: p2,
        similarity: 0.9,
        relevance: 0.8,
    };

    let qr = RetrievalQuery {
        query_vector: vec![],
        embedding_source_text: "porque".into(),
        temporal_anchor: Utc::now(),
        mode: None,
        topic_domain: None,
        active_projects: vec![],
        active_goal_ids: vec![],
        explicit_instruction: Some("give me something concise".into()),
        pattern_conflict_delta_threshold: 0.08,
    };

    let mut logs = vec![];
    let merged =
        reconcile_pattern_preferences(&qr, None, vec![sm1, sm2], qid, None, &mut logs).unwrap();
    assert_eq!(merged.len(), 1);
    assert!(merged[0].memory.content.contains("terse"));

    assert!(logs
        .iter()
        .any(|l| l.action.starts_with("filtered_pattern_conflict")));
}

#[test]
fn budget_orders_pattern_before_fact() {
    use chrono::Utc;

    let fact = MemoryRecord {
        id: Uuid::new_v4(),
        content: "Postgres stores memories".into(),
        summary: None,
        memory_type: MemoryType::Fact,
        valid_from: Utc::now(),
        valid_until: None,
        confidence: 1.0,
        importance: 0.9,
        applies_when: None,
        projects: vec![],
        domain: Some("infra".into()),
        supersedes_id: None,
        source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state: crate::memory::MemoryState::Stable,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };

    let pat = MemoryRecord {
        id: Uuid::new_v4(),
        content: "Prefer concise summaries".into(),
        summary: None,
        memory_type: MemoryType::Pattern,
        valid_from: Utc::now(),
        valid_until: None,
        confidence: 0.85,
        importance: 0.65,
        applies_when: None,
        projects: vec![],
        domain: Some("style".into()),
        supersedes_id: None,
        source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state: crate::memory::MemoryState::Stable,
        created_at: Utc::now(),
        updated_at: Utc::now(),
    };

    let sm_fact = ScoredMemory {
        memory: fact,
        similarity: 0.9,
        relevance: 0.95,
    };
    let sm_pat = ScoredMemory {
        memory: pat,
        similarity: 0.8,
        relevance: 0.5,
    };

    let out = prioritize_within_budget(&[sm_fact, sm_pat], 16);
    assert_eq!(out[0].memory.memory_type, MemoryType::Pattern);
}

#[test]
fn sorts_goals_to_match_query_order() {
    let a = Uuid::new_v4();
    let b = Uuid::new_v4();
    let c = Uuid::new_v4();
    let now = Utc::now();
    let mk = |id: Uuid| GoalRecord {
        id,
        statement: String::new(),
        goal_type: "task".into(),
        status: "active".into(),
        confidence: 1.0,
        derived_from: vec![],
        created_at: now,
        updated_at: now,
    };
    let shuffled = vec![mk(b), mk(a), mk(c)];
    let order = &[a, c, b];
    let sorted = sort_goals_by_query_order(shuffled, order);
    assert_eq!(sorted[0].id, a);
    assert_eq!(sorted[1].id, c);
    assert_eq!(sorted[2].id, b);
}

#[test]
fn filter_drops_superseded_candidate() {
    let old_id = Uuid::new_v4();
    let rec = stub_memory(old_id, MemoryType::Fact, MemoryState::Stable);
    let mut superseded = HashSet::new();
    superseded.insert(old_id);
    let qr = stub_retrieval_query();
    let (_out, logs) = filter_and_precursor_logs(
        &qr,
        &[rec],
        &HashMap::new(),
        None,
        Uuid::new_v4(),
        None,
        &superseded,
        false,
        &HashMap::new(),
    )
    .unwrap();
    assert!(_out.is_empty());
    assert!(logs
        .iter()
        .any(|l| l.action == "filtered_superseded_successor_exists"),);
}

#[test]
fn filter_drops_non_stable_when_hiding_enabled() {
    let mid = Uuid::new_v4();
    let contested = stub_memory(mid, MemoryType::Fact, MemoryState::Contested);
    let qr = stub_retrieval_query();
    let (out_hide, _) = filter_and_precursor_logs(
        &qr,
        std::slice::from_ref(&contested),
        &HashMap::new(),
        None,
        Uuid::new_v4(),
        None,
        &HashSet::new(),
        true,
        &HashMap::new(),
    )
    .unwrap();
    assert!(out_hide.is_empty());

    let (out_show, _) = filter_and_precursor_logs(
        &qr,
        &[contested],
        &HashMap::new(),
        None,
        Uuid::new_v4(),
        None,
        &HashSet::new(),
        false,
        &HashMap::new(),
    )
    .unwrap();
    assert_eq!(out_show.len(), 1);
}

#[test]
fn goals_cache_envelope_roundtrip() {
    let now = Utc::now();
    let gid = Uuid::new_v4();
    let g = GoalRecord {
        id: gid,
        statement: "x".into(),
        goal_type: "task".into(),
        status: "active".into(),
        confidence: 1.0,
        derived_from: vec![],
        created_at: now,
        updated_at: now,
    };
    let env = GoalsCacheEnvelope {
        goals: vec![g.clone()],
    };
    let v = serde_json::to_value(&env).unwrap();
    let back: GoalsCacheEnvelope = serde_json::from_value(v).unwrap();
    assert_eq!(back.goals[0].id, g.id);
}

#[test]
fn pick_contradiction_winner_prefers_higher_relevance() {
    let now = Utc::now();
    let ma = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    let mut mb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    mb.updated_at = now;
    let sm_high = ScoredMemory {
        memory: ma.clone(),
        similarity: 0.5,
        relevance: 0.9,
    };
    let sm_low = ScoredMemory {
        memory: mb.clone(),
        similarity: 0.95,
        relevance: 0.2,
    };
    let (w, _) = pick_contradiction_winner_pair(&sm_high, &sm_low);
    assert_eq!(w.memory.id, ma.id);
}

#[test]
fn apply_contradiction_pair_drops_inferior_candidate() {
    let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    let sm_a = ScoredMemory {
        memory: qa.clone(),
        similarity: 0.5,
        relevance: 0.99,
    };
    let sm_b = ScoredMemory {
        memory: qb.clone(),
        similarity: 0.5,
        relevance: 0.1,
    };

    let c = ContradictionRecord {
        id: Uuid::new_v4(),
        memory_a_id: qa.id,
        memory_b_id: qb.id,
        domain: "test".into(),
        state: "active".into(),
        resolution: None,
        detected_at: Utc::now(),
        resolved_at: None,
    };
    let mut logs = vec![];
    let merged = apply_active_contradiction_resolution(
        vec![sm_a.clone(), sm_b],
        std::slice::from_ref(&c),
        Uuid::new_v4(),
        None,
        &mut logs,
    );
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].memory.id, qa.id);
    assert!(logs
        .iter()
        .any(|l| l.action == "filtered_active_contradiction" && l.memory_id == Some(qb.id)),);

    let mut logs_partial = vec![];
    apply_active_contradiction_resolution(
        vec![sm_a],
        &[c],
        Uuid::new_v4(),
        None,
        &mut logs_partial,
    );
    assert!(logs_partial
        .iter()
        .any(|l| l.action == "contradiction_tension_single_side"),);
}

#[test]
fn filter_drops_pattern_when_system_one_noul_low() {
    let id = Uuid::new_v4();
    let mut memory = stub_memory(id, MemoryType::Pattern, MemoryState::Stable);
    memory.applies_when = Some(crate::memory::ContextCondition {
        modes: vec!["execution".into()],
        topic_keywords: vec!["deploy".into()],
        ..crate::memory::ContextCondition::default()
    });
    let qr = stub_retrieval_query();
    let mut overrides = HashMap::new();
    overrides.insert(id, 0.2);
    let (out, logs) = filter_and_precursor_logs(
        &qr,
        &[memory],
        &HashMap::new(),
        None,
        Uuid::new_v4(),
        None,
        &HashSet::new(),
        false,
        &overrides,
    )
    .unwrap();
    assert!(out.is_empty());
    assert!(logs.iter().any(|l| l.action == "filtered_pattern_context"));
}

#[test]
fn apply_uses_system_one_winner_over_relevance() {
    let qa = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    let qb = stub_memory(Uuid::new_v4(), MemoryType::Fact, MemoryState::Stable);
    let sm_a = ScoredMemory {
        memory: qa.clone(),
        similarity: 0.5,
        relevance: 0.99,
    };
    let sm_b = ScoredMemory {
        memory: qb.clone(),
        similarity: 0.5,
        relevance: 0.1,
    };
    let c = ContradictionRecord {
        id: Uuid::new_v4(),
        memory_a_id: qa.id,
        memory_b_id: qb.id,
        domain: "test".into(),
        state: "active".into(),
        resolution: None,
        detected_at: Utc::now(),
        resolved_at: None,
    };
    let mut winners = HashMap::new();
    winners.insert(c.id, qb.id);
    let mut logs = vec![];
    let merged = apply_contradiction_resolution(
        vec![sm_a, sm_b],
        &[c],
        Uuid::new_v4(),
        None,
        &mut logs,
        &winners,
    );
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].memory.id, qb.id);
    assert_eq!(logs[0].scores_json["source"], "system_one");
}
