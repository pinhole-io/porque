//! Explicit instruction should override conflicting pattern preferences in retrieval.

use porque::memory::{
    reconcile_pattern_preferences, ContextCondition, ExplicitVoice, MemoryRecord, MemoryState,
    MemoryType, RetrievalQuery, ScoredMemory,
};
use uuid::Uuid;

fn pattern(content: &str, modes: Vec<&str>) -> ScoredMemory {
    ScoredMemory {
        memory: MemoryRecord {
            id: Uuid::new_v4(),
            content: content.into(),
            summary: None,
            memory_type: MemoryType::Pattern,
            valid_from: chrono::Utc::now(),
            valid_until: None,
            confidence: 0.8,
            importance: 0.6,
            applies_when: Some(ContextCondition {
                modes: modes.into_iter().map(String::from).collect(),
                topic_keywords: vec![],
                project_ids: vec![],
                domains: vec![],
                preference_group: None,
            }),
            projects: vec![],
            domain: Some("style".into()),
            supersedes_id: None,
                source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: MemoryState::Stable,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        },
        similarity: 0.5,
        relevance: 0.5,
    }
}

#[test]
fn explicit_instruction_wins_over_pattern_conflict() {
    let concise = pattern("be concise", vec!["execution"]);
    let detailed = pattern("be detailed", vec!["exploration"]);
    let query = RetrievalQuery {
        query_vector: vec![],
        embedding_source_text: "give me the short version".into(),
        temporal_anchor: chrono::Utc::now(),
        mode: Some("execution".into()),
        topic_domain: None,
        active_projects: vec![],
        active_goal_ids: vec![],
        explicit_instruction: Some("give me the short version".into()),
        pattern_conflict_delta_threshold: 0.08,
    };
    let mut logs = Vec::new();
    let picked = reconcile_pattern_preferences(
        &query,
        Some(ExplicitVoice::Concise),
        vec![concise, detailed],
        Uuid::new_v4(),
        None,
        &mut logs,
    )
    .expect("reconcile");
    assert_eq!(picked.len(), 1);
    assert!(picked[0].memory.content.contains("concise"));
}
