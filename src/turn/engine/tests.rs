use uuid::Uuid;

use super::{
    fact_matches_any_unproven_idea, session_goals_cache_key, session_hint_cache_key,
    session_profile_cache_key,
};
use crate::embedder::LexicalNoopEmbedder;
use crate::ideas::{
    IdeaStatus, IdeaStore, IdeaTestStatus, IdeaUserOutcome, InMemoryIdeaStore, NewIdeaRecord,
};
use crate::memory::DistilledFact;
use crate::scope::{AgentId, AgentScope};

#[tokio::test]
async fn persist_fact_wall_skips_unproven_ideas_across_owner_and_chief_until_confirmed() {
    let store = InMemoryIdeaStore::new();
    let run = store
        .create_run(&AgentScope::Owner, "caching", None)
        .await
        .unwrap();
    let idea = store
        .insert_idea(
            &AgentScope::Owner,
            NewIdeaRecord {
                run_id: run.id,
                claim: "Count-min sketch pruning reduces redundant search rounds".into(),
                mechanism: "Maintain a count-min sketch of visited concepts".into(),
                is_wild: false,
                is_code: false,
                novelty_rationale: "novel".into(),
                sources: vec![],
                closest_match: None,
                status: IdeaStatus::Selected,
                rejection_reason: None,
                test_status: IdeaTestStatus::UserTestProvided,
                evidence: "run benchmark".into(),
                embedding: vec![1.0, 0.0, 0.0, 0.0],
                parent_idea_id: None,
            },
        )
        .await
        .unwrap();

    let embedder = LexicalNoopEmbedder::new(4);
    let chief_fact = DistilledFact {
        content: "Count-min sketch pruning reduces redundant search rounds".into(),
        summary: None,
        domain: Some("search".into()),
        confidence: 0.7,
        importance: 0.6,
    };

    // Chief reply echoing an unproven Owner idea must be blocked from memory facts.
    assert!(
        fact_matches_any_unproven_idea(&store, &embedder, None, &AgentScope::Chief, &chief_fact)
            .await
    );

    // Bots do not read Owner ideas.
    let bot = AgentScope::Bot(AgentId::new("scout-1").unwrap());
    assert!(!fact_matches_any_unproven_idea(&store, &embedder, None, &bot, &chief_fact).await);

    // Once the user confirms the idea, it is no longer unproven.
    store
        .record_outcome(
            &AgentScope::Owner,
            idea.id,
            IdeaUserOutcome::Confirmed,
            None,
        )
        .await
        .unwrap();
    assert!(
        !fact_matches_any_unproven_idea(&store, &embedder, None, &AgentScope::Chief, &chief_fact)
            .await
    );
}

#[test]
fn redis_cache_keys_are_scoped_disjoint_and_lack_double_porque_prefix() {
    let sid = Uuid::nil();
    let owner = AgentScope::Owner;
    let chief = AgentScope::Chief;
    let bot = AgentScope::Bot(AgentId::new("scout-1").unwrap());

    for scope in [&owner, &chief, &bot] {
        let hint = session_hint_cache_key(scope, sid);
        let profile = session_profile_cache_key(scope, sid);
        let goals = session_goals_cache_key(scope, sid);

        assert!(!hint.starts_with("porque:"));
        assert!(!profile.starts_with("porque:"));
        assert!(!goals.starts_with("porque:"));
        assert!(hint.starts_with(scope.as_db_key().as_ref()));
        assert!(profile.starts_with(scope.as_db_key().as_ref()));
        assert!(goals.starts_with(scope.as_db_key().as_ref()));
    }

    assert_ne!(
        session_hint_cache_key(&owner, sid),
        session_hint_cache_key(&chief, sid)
    );
    assert_ne!(
        session_hint_cache_key(&owner, sid),
        session_hint_cache_key(&bot, sid)
    );
    assert_ne!(
        session_profile_cache_key(&chief, sid),
        session_profile_cache_key(&bot, sid)
    );
}
