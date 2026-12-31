use super::*;
use crate::scope::AgentId;

#[tokio::test]
async fn in_memory_store_enforces_scope_isolation_and_restart_interruption() {
    let store = InMemoryIdeaStore::new();
    let owner = AgentScope::Owner;
    let bot = AgentScope::Bot(AgentId::new("scout").unwrap());

    let run = store.create_run(&owner, "rust memory", None).await.unwrap();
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
                parent_idea_id: None,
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
    assert!(
        store
            .list_unproven_ideas(&owner, 10)
            .await
            .unwrap()
            .is_empty()
    );

    let interrupted = store.mark_active_runs_interrupted().await.unwrap();
    assert_eq!(interrupted, 1);
    let after = store.get_run(&owner, run.id).await.unwrap().unwrap();
    assert_eq!(after.stage, IdeaRunStage::Interrupted);
}

#[tokio::test]
async fn store_fetches_idea_merges_sources_and_keeps_expansion_history() {
    let store = InMemoryIdeaStore::new();
    let owner = AgentScope::Owner;
    let bot = AgentScope::Bot(AgentId::new("scout").unwrap());
    let parent_run = store
        .create_run(&owner, "parent topic", None)
        .await
        .unwrap();
    let parent = store
        .insert_idea(
            &owner,
            NewIdeaRecord {
                run_id: parent_run.id,
                claim: "Skip-list eviction for critical tokens".into(),
                mechanism: "Keep a skip list of user-marked tokens during cache eviction".into(),
                is_wild: false,
                is_code: true,
                novelty_rationale: "token-aware".into(),
                sources: vec![IdeaSource {
                    title: "Old source".into(),
                    url: "https://example.org/old".into(),
                    source: "web".into(),
                }],
                closest_match: None,
                status: IdeaStatus::Selected,
                rejection_reason: None,
                test_status: IdeaTestStatus::UserTestProvided,
                evidence: "run eviction bench".into(),
                embedding: vec![1.0, 0.0],
                parent_idea_id: None,
            },
        )
        .await
        .unwrap();

    assert!(store.get_idea(&bot, parent.id).await.unwrap().is_none());
    let loaded = store.get_idea(&owner, parent.id).await.unwrap().unwrap();
    assert_eq!(loaded.claim, parent.claim);

    let merged = store
        .update_idea_sources(
            &owner,
            parent.id,
            &[
                IdeaSource {
                    title: "Old source again".into(),
                    url: "https://example.org/old".into(),
                    source: "web".into(),
                },
                IdeaSource {
                    title: "New source".into(),
                    url: "https://example.org/new".into(),
                    source: "paper".into(),
                },
            ],
        )
        .await
        .unwrap();
    assert_eq!(merged.sources.len(), 2);
    assert_eq!(merged.sources[1].url, "https://example.org/new");

    let novelty = store
        .update_idea_novelty(
            &owner,
            parent.id,
            crate::ideas::IdeaNoveltyUpdate {
                closest_match: Some(crate::ideas::ClosestMatch {
                    title: "Ehcache setPinned".into(),
                    url: "https://example.org/pin".into(),
                    source: "web".into(),
                    semantic_score: 0.8,
                    difference: None,
                }),
                novelty_rationale: "cache pinning already exists".into(),
                status: Some(IdeaStatus::Rejected),
                rejection_reason: Some("prior work already exists".into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        novelty
            .closest_match
            .as_ref()
            .map(|item| item.title.as_str()),
        Some("Ehcache setPinned")
    );
    assert_eq!(novelty.status, IdeaStatus::Rejected);

    store
        .insert_expansion(
            &owner,
            NewIdeaExpansion {
                idea_id: parent.id,
                report: "first expansion".into(),
                sources: merged.sources.clone(),
            },
        )
        .await
        .unwrap();
    store
        .insert_expansion(
            &owner,
            NewIdeaExpansion {
                idea_id: parent.id,
                report: "second expansion".into(),
                sources: vec![],
            },
        )
        .await
        .unwrap();
    let expansions = store
        .list_expansions_for_idea(&owner, parent.id)
        .await
        .unwrap();
    assert_eq!(expansions.len(), 2);
    assert_eq!(expansions[0].report, "first expansion");
    assert_eq!(expansions[1].report, "second expansion");
    assert!(
        store
            .list_expansions_for_idea(&bot, parent.id)
            .await
            .unwrap()
            .is_empty()
    );

    let child_run = store
        .create_run(&owner, &parent.claim, Some(parent.id))
        .await
        .unwrap();
    assert_eq!(child_run.parent_idea_id, Some(parent.id));
    let child = store
        .insert_idea(
            &owner,
            NewIdeaRecord {
                run_id: child_run.id,
                claim: "Hierarchical skip-list eviction by session".into(),
                mechanism: "Partition the skip list by session before eviction".into(),
                is_wild: false,
                is_code: false,
                novelty_rationale: "extends parent".into(),
                sources: vec![],
                closest_match: None,
                status: IdeaStatus::Selected,
                rejection_reason: None,
                test_status: IdeaTestStatus::UserTestProvided,
                evidence: "compare hit rate".into(),
                embedding: vec![0.0, 1.0],
                parent_idea_id: Some(parent.id),
            },
        )
        .await
        .unwrap();
    assert_eq!(child.parent_idea_id, Some(parent.id));
}
