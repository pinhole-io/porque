use super::postgre::outcome_status;
use super::*;

/// In-memory [`IdeaStore`] for unit and engine tests.
#[derive(Default)]
pub struct InMemoryIdeaStore {
    pub(super) runs: RwLock<Vec<IdeaRunRecord>>,
    pub(super) ideas: RwLock<Vec<IdeaRecord>>,
    pub(super) expansions: RwLock<Vec<IdeaExpansion>>,
}

impl InMemoryIdeaStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl IdeaStore for InMemoryIdeaStore {
    async fn create_run(
        &self,
        scope: &AgentScope,
        topic: &str,
        parent_idea_id: Option<Uuid>,
    ) -> Result<IdeaRunRecord, PorqueMemoryError> {
        let now = Utc::now();
        let run = IdeaRunRecord {
            id: Uuid::new_v4(),
            agent_id: scope.as_db_key().into_owned(),
            topic: topic.trim().to_string(),
            stage: IdeaRunStage::Pending,
            counts: IdeaRunCounts::default(),
            obvious_list: Vec::new(),
            search_queries: Vec::new(),
            incomplete_prior_work: false,
            decomposition: crate::ideas::types::IdeaDecomposition::default(),
            sparks: Vec::new(),
            parent_idea_id,
            error_message: None,
            created_at: now,
            updated_at: now,
            completed_at: None,
        };
        self.runs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(run.clone());
        Ok(run)
    }

    async fn get_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Option<IdeaRunRecord>, PorqueMemoryError> {
        let key = scope.as_db_key();
        Ok(self
            .runs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|r| r.id == run_id && r.agent_id == key.as_ref())
            .cloned())
    }

    async fn list_runs(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRunRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRunRecord> = self
            .runs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|r| r.agent_id == key.as_ref())
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn update_run_progress(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
        progress: UpdateRunProgress,
    ) -> Result<(), PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut runs = self.runs.write().unwrap_or_else(|e| e.into_inner());
        let Some(run) = runs
            .iter_mut()
            .find(|r| r.id == run_id && r.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea_run {run_id} not found in scope {key}"
            )));
        };
        run.stage = progress.stage;
        run.counts = progress.counts;
        run.obvious_list = progress.obvious_list;
        run.search_queries = progress.search_queries;
        run.incomplete_prior_work = progress.incomplete_prior_work;
        run.decomposition = progress.decomposition;
        run.sparks = progress.sparks;
        run.error_message = progress.error_message;
        run.updated_at = Utc::now();
        if progress.completed && run.completed_at.is_none() {
            run.completed_at = Some(run.updated_at);
        }
        Ok(())
    }

    async fn mark_active_runs_interrupted(&self) -> Result<u64, PorqueMemoryError> {
        let now = Utc::now();
        let mut runs = self.runs.write().unwrap_or_else(|e| e.into_inner());
        let mut count = 0u64;
        for run in runs.iter_mut() {
            if !run.stage.is_terminal() {
                run.stage = IdeaRunStage::Interrupted;
                if run.error_message.is_none() {
                    run.error_message = Some("interrupted by process restart".to_string());
                }
                run.updated_at = now;
                if run.completed_at.is_none() {
                    run.completed_at = Some(now);
                }
                count += 1;
            }
        }
        Ok(count)
    }

    async fn insert_idea(
        &self,
        scope: &AgentScope,
        idea: NewIdeaRecord,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let now = Utc::now();
        let rec = IdeaRecord {
            id: Uuid::new_v4(),
            run_id: idea.run_id,
            agent_id: scope.as_db_key().into_owned(),
            claim: idea.claim,
            mechanism: idea.mechanism,
            is_wild: idea.is_wild,
            is_code: idea.is_code,
            novelty_rationale: idea.novelty_rationale,
            sources: idea.sources,
            closest_match: idea.closest_match,
            status: idea.status,
            rejection_reason: idea.rejection_reason,
            test_status: idea.test_status,
            evidence: idea.evidence,
            embedding: idea.embedding,
            user_outcome: None,
            outcome_note: None,
            parent_idea_id: idea.parent_idea_id,
            created_at: now,
            updated_at: now,
        };
        self.ideas
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(rec.clone());
        Ok(rec)
    }

    async fn list_ideas_for_run(
        &self,
        scope: &AgentScope,
        run_id: Uuid,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        let key = scope.as_db_key();
        Ok(self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| i.run_id == run_id && i.agent_id == key.as_ref())
            .cloned()
            .collect())
    }

    async fn list_recent_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRecord> = self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| i.agent_id == key.as_ref())
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn list_unproven_ideas(
        &self,
        scope: &AgentScope,
        limit: i64,
    ) -> Result<Vec<IdeaRecord>, PorqueMemoryError> {
        if limit <= 0 {
            return Ok(Vec::new());
        }
        let key = scope.as_db_key();
        let mut items: Vec<IdeaRecord> = self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|i| {
                i.agent_id == key.as_ref()
                    && i.status != IdeaStatus::Confirmed
                    && i.user_outcome != Some(IdeaUserOutcome::Confirmed)
            })
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items.truncate(limit as usize);
        Ok(items)
    }

    async fn record_outcome(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        outcome: IdeaUserOutcome,
        note: Option<&str>,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut ideas = self.ideas.write().unwrap_or_else(|e| e.into_inner());
        let Some(idea) = ideas
            .iter_mut()
            .find(|i| i.id == idea_id && i.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {key}"
            )));
        };
        idea.user_outcome = Some(outcome);
        if let Some(n) = note {
            idea.outcome_note = Some(n.to_string());
        }
        idea.status = outcome_status(outcome);
        idea.updated_at = Utc::now();
        Ok(idea.clone())
    }

    async fn get_idea(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
    ) -> Result<Option<IdeaRecord>, PorqueMemoryError> {
        let key = scope.as_db_key();
        Ok(self
            .ideas
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|i| i.id == idea_id && i.agent_id == key.as_ref())
            .cloned())
    }

    async fn update_idea_sources(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        sources: &[IdeaSource],
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut ideas = self.ideas.write().unwrap_or_else(|e| e.into_inner());
        let Some(idea) = ideas
            .iter_mut()
            .find(|i| i.id == idea_id && i.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {key}"
            )));
        };
        idea.sources = merge_idea_sources(&idea.sources, sources);
        idea.updated_at = Utc::now();
        Ok(idea.clone())
    }

    async fn update_idea_novelty(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        update: IdeaNoveltyUpdate,
    ) -> Result<IdeaRecord, PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut ideas = self.ideas.write().unwrap_or_else(|e| e.into_inner());
        let Some(idea) = ideas
            .iter_mut()
            .find(|i| i.id == idea_id && i.agent_id == key.as_ref())
        else {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {idea_id} not found in scope {key}"
            )));
        };
        idea.closest_match = update.closest_match;
        if !update.novelty_rationale.trim().is_empty() {
            idea.novelty_rationale = update.novelty_rationale;
        }
        if let Some(status) = update.status {
            idea.status = status;
        }
        if update.rejection_reason.is_some() {
            idea.rejection_reason = update.rejection_reason;
        }
        idea.updated_at = Utc::now();
        Ok(idea.clone())
    }

    async fn insert_expansion(
        &self,
        scope: &AgentScope,
        expansion: NewIdeaExpansion,
    ) -> Result<IdeaExpansion, PorqueMemoryError> {
        if self.get_idea(scope, expansion.idea_id).await?.is_none() {
            return Err(PorqueMemoryError::Conflict(format!(
                "idea {} not found in scope {}",
                expansion.idea_id,
                scope.as_db_key()
            )));
        }
        let rec = IdeaExpansion {
            id: Uuid::new_v4(),
            idea_id: expansion.idea_id,
            agent_id: scope.as_db_key().into_owned(),
            report: expansion.report,
            sources: expansion.sources,
            created_at: Utc::now(),
        };
        self.expansions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(rec.clone());
        Ok(rec)
    }

    async fn list_expansions_for_idea(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
    ) -> Result<Vec<IdeaExpansion>, PorqueMemoryError> {
        let key = scope.as_db_key();
        let mut items: Vec<IdeaExpansion> = self
            .expansions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|e| e.idea_id == idea_id && e.agent_id == key.as_ref())
            .cloned()
            .collect();
        items.sort_by_key(|a| a.created_at);
        Ok(items)
    }
}
