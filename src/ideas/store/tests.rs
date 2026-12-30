use super::*;
use crate::scope::AgentId;

#[tokio::test]
async fn in_memory_store_enforces_scope_isolation_and_restart_interruption() {
    let store = InMemoryIdeaStore::new();
    let owner = AgentScope::Owner;
    let bot = AgentScope::Bot(AgentId::new("scout").unwrap());

    let run = store.create_run(&owner, "rust memory").await.unwrap();
    assert!(store.get_run(&bot, run.id).await.unwrap().is_none());
    assert!(store.get_run(&owner, run.id).await.unwrap().is_some());

    let err = store
        .update_run_progress(
            &bot,
            run.id,
            UpdateRunProgress {
                stage: IdeaRunStage::Research,
                counts: IdeaRunCounts::default(),
                obvious_list: vec![],
                search_queries: vec![],
                incomplete_prior_work: false,
                decomposition: crate::ideas::types::IdeaDecomposition::default(),
                sparks: Vec::new(),
                error_message: None,
                completed: false,
            },
        )
        .await
        .expect_err("cross-scope update must fail");
    assert!(err.to_string().contains("not found"));

    let idea = store
        .insert_idea(
            &owner,
            NewIdeaRecord {
                run_id: run.id,
                claim: "test claim".into(),
                mechanism: "test mechanism".into(),
                is_wild: false,
                is_code: false,
                novelty_rationale: "because".into(),
                sources: vec![],
                closest_match: None,
                status: IdeaStatus::Selected,
                rejection_reason: None,
                test_status: IdeaTestStatus::UserTestProvided,
                evidence: "run cargo test".into(),
                embedding: vec![1.0, 0.0],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        store.list_unproven_ideas(&owner, 10).await.unwrap().len(),
        1
    );
    assert_eq!(store.list_unproven_ideas(&bot, 10).await.unwrap().len(), 0);

    store
        .record_outcome(
            &owner,
            idea.id,
            IdeaUserOutcome::Confirmed,
            Some("verified"),
        )
        .await
        .unwrap();
    assert!(store
        .list_unproven_ideas(&owner, 10)
        .await
        .unwrap()
        .is_empty());

    let interrupted = store.mark_active_runs_interrupted().await.unwrap();
    assert_eq!(interrupted, 1);
    let after = store.get_run(&owner, run.id).await.unwrap().unwrap();
    assert_eq!(after.stage, IdeaRunStage::Interrupted);
}
