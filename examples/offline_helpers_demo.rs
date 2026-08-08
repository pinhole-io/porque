//! Exercise pure-memory helpers without Postgres, Redis, or Qdrant.
//!
//! In-process only (no Postgres). For full **store + retrieval + reinforcement**, run
//! `memory_layer_demo` with `DATABASE_URL`.

use chrono::Utc;
use uuid::Uuid;

use porque::memory::{
    apply_active_contradiction_resolution, bucket_priority, lexical_overlap,
    pick_contradiction_winner_pair, prioritize_within_budget, reconcile_pattern_preferences,
    ContradictionRecord, GoalRecord, MemoryRecord, MemoryState, MemoryType, RetrievalQuery,
    ScoredMemory,
};

fn main() {
    println!(
        "lexical_overlap {:.3}",
        lexical_overlap(
            "rust vector memory retrieval",
            "vector retrieval semantics in Rust memory pipelines",
        )
    );

    let now = Utc::now();
    let qa = uuid_fact(
        Uuid::new_v4(),
        MemoryType::Fact,
        MemoryState::Stable,
        0.9,
        now,
        "infra",
    );
    let qb = uuid_fact(
        Uuid::new_v4(),
        MemoryType::Fact,
        MemoryState::Stable,
        0.5,
        now,
        "infra",
    );

    let sm_hi = scored(qa.clone(), 0.4, 0.95);
    let sm_lo = scored(qb.clone(), 0.4, 0.2);

    let (winner, loser) = pick_contradiction_winner_pair(&sm_hi, &sm_lo);
    println!(
        "contradiction winner={} loser={}",
        winner.memory.id, loser.memory.id
    );

    let c = ContradictionRecord {
        id: Uuid::new_v4(),
        memory_a_id: qa.id,
        memory_b_id: qb.id,
        domain: "demo".into(),
        state: "active".into(),
        resolution: None,
        detected_at: now,
        resolved_at: None,
    };

    let mut logs = Vec::new();
    let trimmed = apply_active_contradiction_resolution(
        vec![sm_hi.clone(), sm_lo.clone()],
        &[c.clone()],
        Uuid::new_v4(),
        None,
        &mut logs,
    );
    println!(
        "pairwise contradiction: kept {} log_events {}",
        trimmed.len(),
        logs.len()
    );

    let tension_survivors =
        apply_active_contradiction_resolution(vec![sm_hi], &[c], Uuid::new_v4(), None, &mut logs);
    println!(
        "single-side tension survivors {} (extra_log_events {})",
        tension_survivors.len(),
        logs.len()
    );

    println!(
        "bucket_priority Fact={} Pattern={}",
        bucket_priority(&MemoryType::Fact),
        bucket_priority(&MemoryType::Pattern),
    );

    let p1 = pattern_record("Prefer terse answers.", "style");
    let p2 = pattern_record("Prefer long-form detail.", "style");

    let mut plogs = Vec::new();

    let qr = RetrievalQuery {
        query_vector: vec![],
        embedding_source_text: "anything".into(),
        temporal_anchor: now,
        mode: None,
        topic_domain: None,
        active_projects: vec![],
        active_goal_ids: vec![],
        explicit_instruction: Some("keep it concise please".into()),
        pattern_conflict_delta_threshold: 0.08,
    };
    let merged = reconcile_pattern_preferences(
        &qr,
        None,
        vec![scored(p1, 0.8, 0.77), scored(p2, 0.8, 0.77)],
        Uuid::new_v4(),
        None,
        &mut plogs,
    )
    .expect("pattern reconcile");

    println!(
        "pattern_conflict survivors {} log_events {}",
        merged.len(),
        plogs.len()
    );

    let budget_out = prioritize_within_budget(
        &[scored(
            uuid_fact(
                Uuid::new_v4(),
                MemoryType::Fact,
                MemoryState::Stable,
                0.9,
                now,
                "x",
            ),
            1.0,
            1.0,
        )],
        4,
    );
    println!("prioritize_within_budget len {}", budget_out.len());

    let g = GoalRecord {
        id: Uuid::new_v4(),
        statement: "".into(),
        goal_type: "task".into(),
        status: "active".into(),
        confidence: 1.0,
        derived_from: vec![],
        created_at: now,
        updated_at: now,
    };
    println!("sample GoalRecord id {}", g.id);
}

fn scored(memory: MemoryRecord, similarity: f32, relevance: f32) -> ScoredMemory {
    ScoredMemory {
        memory,
        similarity,
        relevance,
    }
}

fn uuid_fact(
    id: Uuid,
    memory_type: MemoryType,
    state: MemoryState,
    importance: f32,
    stamp: chrono::DateTime<Utc>,
    domain_label: &'static str,
) -> MemoryRecord {
    MemoryRecord {
        id,
        content: format!("fact body {domain_label}"),
        summary: None,
        memory_type,
        valid_from: stamp,
        valid_until: None,
        confidence: 0.9,
        importance,
        applies_when: None,
        projects: vec![],
        domain: Some(domain_label.into()),
        supersedes_id: None,
                source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state,
        created_at: stamp,
        updated_at: stamp,
    }
}

fn pattern_record(content: &str, domain: &str) -> MemoryRecord {
    let id = Uuid::new_v4();
    let now = Utc::now();
    MemoryRecord {
        id,
        content: content.into(),
        summary: None,
        memory_type: MemoryType::Pattern,
        valid_from: now,
        valid_until: None,
        confidence: 0.88,
        importance: 0.7,
        applies_when: None,
        projects: vec![],
        domain: Some(domain.into()),
        supersedes_id: None,
                source_turn_id: None,
        retrieval_count: 0,
        last_reinforced: None,
        state: MemoryState::Stable,
        created_at: now,
        updated_at: now,
    }
}
