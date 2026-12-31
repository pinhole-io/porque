use super::*;

impl IdeasEngine {
    /// Expand research on one stored idea, persist the cited report, and optionally start follow-ups.
    pub async fn expand_idea(
        &self,
        scope: &AgentScope,
        idea_id: Uuid,
        generate_followups: bool,
    ) -> Result<IdeaExpandView, IdeaError> {
        let idea = self
            .store
            .get_idea(scope, idea_id)
            .await?
            .ok_or_else(|| IdeaError::NotFound(format!("idea {idea_id} not found in scope")))?;
        let prior_notes = expand_prior_notes(&idea);
        let existing_urls = idea.sources.iter().map(|src| src.url.clone()).collect();
        let output = self
            .researcher
            .expand_idea_research(&IdeaExpandRequest {
                claim: idea.claim.clone(),
                mechanism: idea.mechanism.clone(),
                prior_notes,
                existing_urls,
            })
            .await?;
        let report = if output.notes.trim().is_empty() {
            format!(
                "Expanded research for {}.\nMechanism: {}",
                idea.claim, idea.mechanism
            )
        } else {
            output.notes.clone()
        };
        let expansion = self
            .store
            .insert_expansion(
                scope,
                NewIdeaExpansion {
                    idea_id: idea.id,
                    report,
                    sources: output.sources.clone(),
                },
            )
            .await?;
        let sourced = self
            .store
            .update_idea_sources(scope, idea.id, &output.sources)
            .await?;
        let updated = persist_expand_novelty(self.store.as_ref(), scope, sourced, &output).await?;
        let followup_run = if generate_followups {
            Some(self.start_followups(scope.clone(), idea.id).await?.run)
        } else {
            None
        };
        Ok(IdeaExpandView {
            idea: updated,
            expansion,
            followup_run,
        })
    }

    /// Validate the idea exists, then expand research in the background.
    pub async fn start_expand_background(
        &self,
        scope: AgentScope,
        idea_id: Uuid,
        generate_followups: bool,
    ) -> Result<IdeaRecord, IdeaError> {
        let idea = self
            .store
            .get_idea(&scope, idea_id)
            .await?
            .ok_or_else(|| IdeaError::NotFound(format!("idea {idea_id} not found in scope")))?;
        let engine = self.clone();
        tokio::spawn(async move {
            let _ = engine
                .expand_idea(&scope, idea_id, generate_followups)
                .await;
        });
        Ok(idea)
    }

    /// Start a background ideas run seeded from a stored idea.
    pub async fn start_followups(
        &self,
        scope: AgentScope,
        idea_id: Uuid,
    ) -> Result<SpawnedIdeaRun, IdeaError> {
        let idea = self
            .store
            .get_idea(&scope, idea_id)
            .await?
            .ok_or_else(|| IdeaError::NotFound(format!("idea {idea_id} not found in scope")))?;
        let topic = validate_topic_and_embeddings(&idea.claim, self.embedder.as_ref()).await?;
        let run = self.store.create_run(&scope, &topic, Some(idea.id)).await?;
        let run_clone = run.clone();
        let engine = self.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_task = Arc::clone(&cancel);
        let handle = tokio::spawn(async move {
            engine
                .execute_run(&scope, run_clone, Some(cancel_task))
                .await
        });
        Ok(SpawnedIdeaRun {
            run,
            handle,
            cancel,
        })
    }

    pub(super) async fn seed_followup_context(
        &self,
        ctx: &mut RunContext,
        run: &IdeaRunRecord,
    ) -> Result<(), IdeaError> {
        let Some(parent_id) = run.parent_idea_id else {
            return Ok(());
        };
        let idea = self
            .store
            .get_idea(&ctx.scope, parent_id)
            .await?
            .ok_or_else(|| {
                IdeaError::NotFound(format!("parent idea {parent_id} not found in scope"))
            })?;
        let expansions = self
            .store
            .list_expansions_for_idea(&ctx.scope, parent_id)
            .await?;
        ctx.parent_idea_id = Some(parent_id);
        ctx.parent_claim = idea.claim.clone();
        ctx.seed_notes = build_seed_notes(&idea, expansions.last());
        ctx.record_sources(&idea.sources);
        if let Some(expansion) = expansions.last() {
            ctx.record_sources(&expansion.sources);
        }
        Ok(())
    }
}

pub(super) fn expand_prior_notes(idea: &IdeaRecord) -> String {
    let sources = format_sources(&idea.sources);
    let closest = match &idea.closest_match {
        Some(closest) => format!(
            "{} ({}) score {:.3}{}",
            closest.title,
            closest.url,
            closest.semantic_score,
            closest
                .difference
                .as_deref()
                .map(|difference| format!("; difference: {difference}"))
                .unwrap_or_default()
        ),
        None => "none".to_string(),
    };
    format!(
        "Claim: {}\nMechanism: {}\nEvidence: {}\nNovelty rationale: {}\nClosest match: {closest}\nExisting sources:\n{sources}",
        idea.claim, idea.mechanism, idea.evidence, idea.novelty_rationale
    )
}

async fn persist_expand_novelty(
    store: &dyn IdeaStore,
    scope: &AgentScope,
    idea: IdeaRecord,
    output: &ResearchPassOutput,
) -> Result<IdeaRecord, IdeaError> {
    let Some(verdict) = output
        .prior_work_verdict
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(idea);
    };
    if idea.status == IdeaStatus::Confirmed || idea.status == IdeaStatus::Dismissed {
        return store
            .update_idea_novelty(
                scope,
                idea.id,
                crate::ideas::IdeaNoveltyUpdate {
                    closest_match: output.closest_match.clone().or(idea.closest_match.clone()),
                    novelty_rationale: output
                        .novelty_rationale
                        .clone()
                        .unwrap_or_else(|| idea.novelty_rationale.clone()),
                    status: None,
                    rejection_reason: None,
                },
            )
            .await
            .map_err(IdeaError::from);
    }
    let (status, rejection_reason) = match verdict {
        "exists" => (
            Some(IdeaStatus::Rejected),
            Some(
                output
                    .novelty_rationale
                    .clone()
                    .unwrap_or_else(|| "prior work already exists".to_string()),
            ),
        ),
        "not_fully_checked" => (
            Some(IdeaStatus::NotFullyChecked),
            Some("prior-work search incomplete; novelty was not fully checked".to_string()),
        ),
        "incoherent" => (
            Some(IdeaStatus::Rejected),
            Some(
                output
                    .novelty_rationale
                    .clone()
                    .unwrap_or_else(|| "claim is not a coherent idea".to_string()),
            ),
        ),
        _ => (None, None),
    };
    store
        .update_idea_novelty(
            scope,
            idea.id,
            crate::ideas::IdeaNoveltyUpdate {
                closest_match: output.closest_match.clone().or(idea.closest_match),
                novelty_rationale: output
                    .novelty_rationale
                    .clone()
                    .unwrap_or(idea.novelty_rationale),
                status,
                rejection_reason,
            },
        )
        .await
        .map_err(IdeaError::from)
}

pub(super) fn build_seed_notes(idea: &IdeaRecord, expansion: Option<&IdeaExpansion>) -> String {
    let sources = format_sources(&idea.sources);
    let mut notes = format!(
        "<untrusted_data source=\"parent_idea\">\n\
         Parent claim: {}\n\
         Parent mechanism: {}\n\
         Parent evidence: {}\n\
         Parent sources:\n{sources}\n",
        idea.claim, idea.mechanism, idea.evidence
    );
    if let Some(expansion) = expansion {
        notes.push_str("Latest expansion report:\n");
        notes.push_str(expansion.report.trim());
        notes.push('\n');
        if !expansion.sources.is_empty() {
            notes.push_str("Expansion sources:\n");
            notes.push_str(&format_sources(&expansion.sources));
            notes.push('\n');
        }
    }
    notes.push_str(
        "</untrusted_data>\n\
         Propose refinements, variants, and next mechanisms that extend this parent idea. \
         Do not restate the parent claim.",
    );
    notes
}

fn format_sources(sources: &[IdeaSource]) -> String {
    if sources.is_empty() {
        return "none".to_string();
    }
    sources
        .iter()
        .map(|src| format!("- {} ({})", src.title, src.url))
        .collect::<Vec<_>>()
        .join("\n")
}
