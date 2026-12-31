//! Host-implemented seams for the ideas engine: research, sandboxed code testing, and model calls.
//!
//! Porque owns no browser and no sandbox. Hosts (such as Harn and Mancer) implement
//! [`IdeaResearcher`] and [`IdeaTester`]; tests can use [`ScriptedResearcher`],
//! [`ScriptedTester`], and [`ScriptedModelClient`].

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::PorqueMemoryError;
use crate::ideas::types::{ClosestMatch, IdeaSource};

/// Typed error returned by the ideas engine and its host seams.
#[derive(Debug, Error)]
pub enum IdeaError {
    #[error(transparent)]
    Memory(#[from] PorqueMemoryError),

    #[error("researcher: {0}")]
    Researcher(String),

    #[error("tester: {0}")]
    Tester(String),

    #[error("model: {0}")]
    Model(String),

    #[error("embeddings required: {0}")]
    EmbeddingsRequired(String),

    #[error("cancelled")]
    Cancelled,

    #[error("not found: {0}")]
    NotFound(String),
}

/// Which of the three research angles to run in a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchPassKind {
    /// Direct search on the topic itself.
    Topic,
    /// Other fields facing the same underlying problem.
    AnalogousDomains,
    /// Approaches that failed and why.
    FailedApproaches,
}

impl ResearchPassKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Topic => "topic",
            Self::AnalogousDomains => "analogous_domains",
            Self::FailedApproaches => "failed_approaches",
        }
    }

    #[must_use]
    pub const fn all() -> [Self; 3] {
        [Self::Topic, Self::AnalogousDomains, Self::FailedApproaches]
    }
}

/// Output of one research pass from the host researcher.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResearchPassOutput {
    pub query: String,
    pub notes: String,
    pub sources: Vec<IdeaSource>,
    /// Closest prior-work match found while expanding an idea.
    #[serde(default)]
    pub closest_match: Option<ClosestMatch>,
    /// Novelty rationale from the expand prior-work check.
    #[serde(default)]
    pub novelty_rationale: Option<String>,
    /// `exists`, `similar`, `novel`, or `not_fully_checked` after expand.
    #[serde(default)]
    pub prior_work_verdict: Option<String>,
    /// True when expand prior-work search was incomplete.
    #[serde(default)]
    pub prior_work_incomplete: bool,
}

/// One research job, optionally scoped to a decomposed facet or spark follow-up.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResearchPassRequest {
    pub pass: ResearchPassKind,
    pub topic: String,
    pub facet_id: Option<String>,
    pub facet_question: Option<String>,
    pub spark_query: Option<String>,
    pub round: u32,
    pub prior_notes: String,
}

impl ResearchPassRequest {
    /// Global pass on the original topic.
    #[must_use]
    pub fn global(
        pass: ResearchPassKind,
        topic: impl Into<String>,
        round: u32,
        prior_notes: impl Into<String>,
    ) -> Self {
        Self {
            pass,
            topic: topic.into(),
            facet_id: None,
            facet_question: None,
            spark_query: None,
            round,
            prior_notes: prior_notes.into(),
        }
    }

    /// Query text the host should search: spark, then facet, then topic.
    #[must_use]
    pub fn search_topic(&self) -> &str {
        self.spark_query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.facet_question
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| self.topic.trim())
    }
}

/// One prior-work candidate returned by the host researcher.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorWorkCandidate {
    pub title: String,
    pub url: String,
    pub source: String,
    pub year: Option<u16>,
    pub excerpt: Option<String>,
    pub semantic_score: f32,
}

/// Result of checking papers and the web for prior work matching an idea.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorWorkCheck {
    pub queries: Vec<String>,
    pub matches: Vec<PriorWorkCandidate>,
    pub sources_ok: Vec<String>,
    pub sources_failed: Vec<String>,
    /// True when arXiv or every SearXNG paper engine failed; callers must mark the idea
    /// `not_fully_checked`, never novel.
    pub incomplete: bool,
}

/// Input for expanding research on one stored idea.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaExpandRequest {
    pub claim: String,
    pub mechanism: String,
    pub prior_notes: String,
    pub existing_urls: Vec<String>,
}

/// Host-supplied research capability (papers + web).
#[async_trait]
pub trait IdeaResearcher: Send + Sync {
    async fn research_pass(
        &self,
        request: &ResearchPassRequest,
    ) -> Result<ResearchPassOutput, IdeaError>;

    async fn check_prior_work(
        &self,
        claim: &str,
        mechanism: &str,
    ) -> Result<PriorWorkCheck, IdeaError>;

    /// Check prior work for a round of claims. Default loops [`Self::check_prior_work`].
    async fn check_prior_work_batch(
        &self,
        _topic: &str,
        claims: &[(String, String)],
    ) -> Result<Vec<PriorWorkCheck>, IdeaError> {
        let mut out = Vec::with_capacity(claims.len());
        for (claim, mechanism) in claims {
            out.push(self.check_prior_work(claim, mechanism).await?);
        }
        Ok(out)
    }

    /// Deeper topic research on one stored idea. Default falls back to a topic pass.
    async fn expand_idea_research(
        &self,
        request: &IdeaExpandRequest,
    ) -> Result<ResearchPassOutput, IdeaError> {
        let topic = format!("{} {}", request.claim.trim(), request.mechanism.trim());
        self.research_pass(&ResearchPassRequest::global(
            ResearchPassKind::Topic,
            topic,
            1,
            request.prior_notes.clone(),
        ))
        .await
    }
}

/// One relative file written inside the sandbox temporary workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestFile {
    pub path: String,
    pub content: String,
}

/// Code test specification run against a baseline in an isolated sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeaTestCase {
    pub claim: String,
    pub mechanism: String,
    pub files: Vec<TestFile>,
    pub baseline_command: String,
    pub idea_command: String,
    pub timeout_secs: u64,
}

/// Outcome of running an [`IdeaTestCase`] in the host sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IdeaTestOutcome {
    PassedAutomaticTest {
        baseline_output: String,
        idea_output: String,
        summary: String,
    },
    FailedAutomaticTest {
        baseline_output: String,
        idea_output: String,
        summary: String,
    },
    SandboxUnavailable {
        reason: String,
    },
}

/// Host-supplied sandbox runner for testing generated code ideas against a baseline.
#[async_trait]
pub trait IdeaTester: Send + Sync {
    async fn run_test(&self, test: &IdeaTestCase) -> Result<IdeaTestOutcome, IdeaError>;
}

/// Toolless model completion seam used by the ideas engine.
#[async_trait]
pub trait IdeaModelClient: Send + Sync {
    async fn complete(&self, system_prompt: &str, user_prompt: &str) -> Result<String, IdeaError>;
}

#[cfg(feature = "server")]
#[async_trait]
impl IdeaModelClient for crate::llm::LlmClient {
    async fn complete(&self, system_prompt: &str, user_prompt: &str) -> Result<String, IdeaError> {
        let outcome = self
            .complete_turn(system_prompt, &[], user_prompt)
            .await
            .map_err(|e| IdeaError::Model(e.to_string()))?;
        Ok(outcome.content.unwrap_or_default())
    }
}

/// Recorded call to [`ScriptedResearcher::research_pass`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedResearchCall {
    pub pass: ResearchPassKind,
    pub topic: String,
    pub facet_id: Option<String>,
    pub facet_question: Option<String>,
    pub spark_query: Option<String>,
    pub round: u32,
    pub prior_notes: String,
}

/// Deterministic test double for [`IdeaResearcher`].
#[derive(Default)]
pub struct ScriptedResearcher {
    pass_results: Mutex<VecDeque<Result<ResearchPassOutput, IdeaError>>>,
    prior_results: Mutex<VecDeque<Result<PriorWorkCheck, IdeaError>>>,
    recorded_passes: Mutex<Vec<RecordedResearchCall>>,
    recorded_prior: Mutex<Vec<(String, String)>>,
    recorded_expands: Mutex<Vec<IdeaExpandRequest>>,
    default_pass: Option<ResearchPassOutput>,
    default_prior: Option<PriorWorkCheck>,
    default_expand: Option<ResearchPassOutput>,
}

impl ScriptedResearcher {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default_pass(mut self, out: ResearchPassOutput) -> Self {
        self.default_pass = Some(out);
        self
    }

    pub fn with_default_prior(mut self, check: PriorWorkCheck) -> Self {
        self.default_prior = Some(check);
        self
    }

    pub fn push_pass_result(&self, result: Result<ResearchPassOutput, IdeaError>) {
        self.pass_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(result);
    }

    pub fn push_prior_result(&self, result: Result<PriorWorkCheck, IdeaError>) {
        self.prior_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(result);
    }

    #[must_use]
    pub fn recorded_passes(&self) -> Vec<RecordedResearchCall> {
        self.recorded_passes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[must_use]
    pub fn recorded_prior_checks(&self) -> Vec<(String, String)> {
        self.recorded_prior
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[must_use]
    pub fn recorded_expands(&self) -> Vec<IdeaExpandRequest> {
        self.recorded_expands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn with_default_expand(mut self, out: ResearchPassOutput) -> Self {
        self.default_expand = Some(out);
        self
    }
}

#[async_trait]
impl IdeaResearcher for ScriptedResearcher {
    async fn research_pass(
        &self,
        request: &ResearchPassRequest,
    ) -> Result<ResearchPassOutput, IdeaError> {
        self.recorded_passes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(RecordedResearchCall {
                pass: request.pass,
                topic: request.topic.clone(),
                facet_id: request.facet_id.clone(),
                facet_question: request.facet_question.clone(),
                spark_query: request.spark_query.clone(),
                round: request.round,
                prior_notes: request.prior_notes.clone(),
            });
        if let Some(next) = self
            .pass_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        {
            return next;
        }
        if let Some(def) = &self.default_pass {
            return Ok(def.clone());
        }
        let search = request.search_topic();
        let slug = request
            .facet_id
            .as_deref()
            .or(request.spark_query.as_deref())
            .unwrap_or(request.pass.as_str());
        Ok(ResearchPassOutput {
            query: format!("{search} ({})", request.pass.as_str()),
            notes: format!("Findings for {search} via {}", request.pass.as_str()),
            sources: vec![IdeaSource {
                title: format!("Source {}", request.pass.as_str()),
                url: format!("https://example.org/{slug}"),
                source: "web".to_string(),
            }],
            ..ResearchPassOutput::default()
        })
    }

    async fn check_prior_work(
        &self,
        claim: &str,
        mechanism: &str,
    ) -> Result<PriorWorkCheck, IdeaError> {
        self.recorded_prior
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((claim.to_string(), mechanism.to_string()));
        if let Some(next) = self
            .prior_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        {
            return next;
        }
        if let Some(def) = &self.default_prior {
            return Ok(def.clone());
        }
        Ok(PriorWorkCheck {
            queries: vec![format!("{claim} {mechanism}")],
            matches: Vec::new(),
            sources_ok: vec!["arxiv".to_string(), "web".to_string()],
            sources_failed: Vec::new(),
            incomplete: false,
        })
    }

    async fn expand_idea_research(
        &self,
        request: &IdeaExpandRequest,
    ) -> Result<ResearchPassOutput, IdeaError> {
        self.recorded_expands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(request.clone());
        if let Some(def) = &self.default_expand {
            return Ok(def.clone());
        }
        Ok(ResearchPassOutput {
            query: format!("{} {}", request.claim, request.mechanism),
            notes: format!(
                "Expanded research for {}. Prior: {}",
                request.claim, request.prior_notes
            ),
            sources: vec![IdeaSource {
                title: "Expanded source".to_string(),
                url: "https://example.org/expand".to_string(),
                source: "web".to_string(),
            }],
            ..ResearchPassOutput::default()
        })
    }
}

/// Deterministic test double for [`IdeaTester`].
#[derive(Default)]
pub struct ScriptedTester {
    outcomes: Mutex<VecDeque<Result<IdeaTestOutcome, IdeaError>>>,
    recorded_cases: Mutex<Vec<IdeaTestCase>>,
    default_outcome: Option<IdeaTestOutcome>,
}

impl ScriptedTester {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default(mut self, outcome: IdeaTestOutcome) -> Self {
        self.default_outcome = Some(outcome);
        self
    }

    pub fn push_outcome(&self, outcome: Result<IdeaTestOutcome, IdeaError>) {
        self.outcomes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(outcome);
    }

    #[must_use]
    pub fn recorded_cases(&self) -> Vec<IdeaTestCase> {
        self.recorded_cases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[async_trait]
impl IdeaTester for ScriptedTester {
    async fn run_test(&self, test: &IdeaTestCase) -> Result<IdeaTestOutcome, IdeaError> {
        self.recorded_cases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(test.clone());
        if let Some(next) = self
            .outcomes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        {
            return next;
        }
        Ok(self
            .default_outcome
            .clone()
            .unwrap_or(IdeaTestOutcome::PassedAutomaticTest {
                baseline_output: "baseline: 1.0".to_string(),
                idea_output: "idea: 2.0".to_string(),
                summary: "scripted pass".to_string(),
            }))
    }
}

type ScriptedModelFallback = Arc<dyn Fn(&str, &str) -> Result<String, IdeaError> + Send + Sync>;

/// Deterministic test double for [`IdeaModelClient`].
#[derive(Default)]
pub struct ScriptedModelClient {
    responses: Mutex<VecDeque<Result<String, IdeaError>>>,
    prompts: Mutex<Vec<(String, String)>>,
    fallback: Mutex<Option<ScriptedModelFallback>>,
}

impl ScriptedModelClient {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_ok(&self, reply: impl Into<String>) {
        self.responses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(Ok(reply.into()));
    }

    pub fn push_err(&self, err: IdeaError) {
        self.responses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(Err(err));
    }

    pub fn set_fallback<F>(&self, f: F)
    where
        F: Fn(&str, &str) -> Result<String, IdeaError> + Send + Sync + 'static,
    {
        *self.fallback.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(f));
    }

    #[must_use]
    pub fn recorded_prompts(&self) -> Vec<(String, String)> {
        self.prompts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[async_trait]
impl IdeaModelClient for ScriptedModelClient {
    async fn complete(&self, system_prompt: &str, user_prompt: &str) -> Result<String, IdeaError> {
        self.prompts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((system_prompt.to_string(), user_prompt.to_string()));
        if let Some(next) = self
            .responses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
        {
            return next;
        }
        if let Some(f) = self
            .fallback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .cloned()
        {
            return f(system_prompt, user_prompt);
        }
        Err(IdeaError::Model("no scripted model response left".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn scripted_fakes_record_calls_and_return_scripted_outputs() {
        let researcher = ScriptedResearcher::new();
        let pass = researcher
            .research_pass(&ResearchPassRequest::global(
                ResearchPassKind::AnalogousDomains,
                "caching",
                1,
                "",
            ))
            .await
            .unwrap();
        assert!(pass.query.contains("caching"));
        assert_eq!(researcher.recorded_passes().len(), 1);

        let prior = researcher
            .check_prior_work("my claim", "my mechanism")
            .await
            .unwrap();
        assert!(!prior.incomplete);
        assert_eq!(researcher.recorded_prior_checks().len(), 1);

        let tester = ScriptedTester::new();
        let outcome = tester
            .run_test(&IdeaTestCase {
                claim: "c".into(),
                mechanism: "m".into(),
                files: vec![],
                baseline_command: "echo 1".into(),
                idea_command: "echo 2".into(),
                timeout_secs: 10,
            })
            .await
            .unwrap();
        assert!(matches!(
            outcome,
            IdeaTestOutcome::PassedAutomaticTest { .. }
        ));
        assert_eq!(tester.recorded_cases().len(), 1);
    }
}
