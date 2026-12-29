//! Turn distillation: episodic summaries, facts, and patterns from completed turns.

use async_trait::async_trait;
use serde::Deserialize;

use crate::memory::ContextCondition;
use crate::PorqueMemoryError;

#[cfg(feature = "server")]
use crate::PorqueError;

#[cfg(feature = "server")]
mod constants;
mod fact;
mod types;

#[cfg(feature = "server")]
pub use fact::fact_is_near_duplicate;
use fact::heuristic_distillation;
#[cfg(not(feature = "server"))]
pub use fact::{fact_is_near_duplicate, facts_should_persist};
#[cfg(feature = "server")]
use fact::{facts_judge, llm_distill_turn, llm_distill_window_patterns};
pub use fact::{parse_turn_distillation_json, parse_window_patterns_json};

/// Output of distilling one completed turn.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnDistillation {
    pub summary: String,
    pub importance: f32,
    pub confidence: f32,
    pub domain: Option<String>,
    pub facts: Vec<DistilledFact>,
    pub patterns: Vec<DistilledPattern>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistilledFact {
    pub content: String,
    pub summary: Option<String>,
    pub domain: Option<String>,
    pub confidence: f32,
    pub importance: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistilledPattern {
    pub content: String,
    pub summary: Option<String>,
    pub domain: Option<String>,
    pub confidence: f32,
    pub importance: f32,
    pub applies_when: ContextCondition,
}

#[async_trait]
pub trait TurnDistiller: Send + Sync {
    async fn distill(&self, input: &str, response: &str) -> TurnDistillation;

    async fn distill_window_patterns(&self, turns: &[(String, String)]) -> Vec<DistilledPattern> {
        let _ = turns;
        Vec::new()
    }
}

pub struct HeuristicDistiller;

#[async_trait]
impl TurnDistiller for HeuristicDistiller {
    async fn distill(&self, input: &str, response: &str) -> TurnDistillation {
        heuristic_distillation(input, response)
    }
}

#[cfg(feature = "server")]
pub struct LlmDistiller {
    llm: crate::llm::LlmClient,
}

#[cfg(feature = "server")]
impl LlmDistiller {
    pub fn new(llm: crate::llm::LlmClient) -> Self {
        Self { llm }
    }
}

#[cfg(feature = "server")]
pub struct FallbackDistiller {
    primary: LlmDistiller,
    fallback: HeuristicDistiller,
}

#[cfg(feature = "server")]
impl FallbackDistiller {
    pub fn new(llm: crate::llm::LlmClient) -> Self {
        Self {
            primary: LlmDistiller::new(llm),
            fallback: HeuristicDistiller,
        }
    }
}

#[cfg(feature = "server")]
#[async_trait]
impl TurnDistiller for FallbackDistiller {
    async fn distill(&self, input: &str, response: &str) -> TurnDistillation {
        let d = self.primary.distill(input, response).await;
        if is_valid_distillation(&d) {
            d
        } else {
            self.fallback.distill(input, response).await
        }
    }

    async fn distill_window_patterns(&self, turns: &[(String, String)]) -> Vec<DistilledPattern> {
        if turns.len() < 2 {
            return Vec::new();
        }
        let patterns = self.primary.distill_window_patterns(turns).await;
        if patterns.is_empty() {
            self.fallback.distill_window_patterns(turns).await
        } else {
            patterns
        }
    }
}

#[cfg(feature = "server")]
#[async_trait]
impl TurnDistiller for LlmDistiller {
    async fn distill(&self, input: &str, response: &str) -> TurnDistillation {
        match llm_distill_turn(&self.llm, input, response).await {
            Ok(d) if is_valid_distillation(&d) => d,
            Ok(_) | Err(_) => heuristic_distillation(input, response),
        }
    }

    async fn distill_window_patterns(&self, turns: &[(String, String)]) -> Vec<DistilledPattern> {
        llm_distill_window_patterns(&self.llm, turns, "")
            .await
            .unwrap_or_default()
    }
}

#[cfg(feature = "server")]
pub async fn distill_turn_with_fallback(
    llm: Option<&crate::llm::LlmClient>,
    input: &str,
    response: &str,
) -> TurnDistillation {
    if let Some(llm) = llm {
        match tokio::time::timeout(
            std::time::Duration::from_secs(15),
            llm_distill_turn(llm, input, response),
        )
        .await
        {
            Ok(Ok(d)) if is_valid_distillation(&d) => d,
            _ => heuristic_distillation(input, response),
        }
    } else {
        heuristic_distillation(input, response)
    }
}

#[cfg(not(feature = "server"))]
pub async fn distill_turn_with_fallback(
    _llm: Option<()>,
    input: &str,
    response: &str,
) -> TurnDistillation {
    heuristic_distillation(input, response)
}

#[cfg(feature = "server")]
pub async fn distill_window_patterns_with_fallback(
    llm: Option<&crate::llm::LlmClient>,
    turns: &[(String, String)],
) -> Vec<DistilledPattern> {
    distill_window_patterns_with_signals(llm, turns, "").await
}

#[cfg(feature = "server")]
pub async fn distill_window_patterns_with_signals(
    llm: Option<&crate::llm::LlmClient>,
    turns: &[(String, String)],
    signal_notes: &str,
) -> Vec<DistilledPattern> {
    if turns.len() < 2 {
        return Vec::new();
    }
    if let Some(llm) = llm {
        match tokio::time::timeout(
            std::time::Duration::from_secs(30),
            llm_distill_window_patterns(llm, turns, signal_notes),
        )
        .await
        {
            Ok(Ok(patterns)) if !patterns.is_empty() => patterns,
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    }
}

#[cfg(not(feature = "server"))]
pub async fn distill_window_patterns_with_fallback(
    _llm: Option<()>,
    _turns: &[(String, String)],
) -> Vec<DistilledPattern> {
    Vec::new()
}

#[cfg(not(feature = "server"))]
pub async fn distill_window_patterns_with_signals(
    _llm: Option<()>,
    _turns: &[(String, String)],
    _signal_notes: &str,
) -> Vec<DistilledPattern> {
    Vec::new()
}

#[cfg(feature = "server")]
pub fn build_turn_distiller(llm: Option<crate::llm::LlmClient>) -> Box<dyn TurnDistiller> {
    match llm {
        Some(client) => Box::new(FallbackDistiller::new(client)),
        None => Box::new(HeuristicDistiller),
    }
}

#[cfg(not(feature = "server"))]
pub fn build_turn_distiller(_llm: Option<()>) -> Box<dyn TurnDistiller> {
    Box::new(HeuristicDistiller)
}

pub fn clamp_score(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

pub fn is_transcript_like(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.starts_with("User:") || trimmed.starts_with("user:")
}

fn is_valid_distillation(d: &TurnDistillation) -> bool {
    !d.summary.trim().is_empty() && !is_transcript_like(&d.summary)
}

/// Return false only when System One is confident this turn is not worth storing.
#[cfg(feature = "server")]
pub async fn distill_should_persist(
    system_one: Option<&crate::llm::SystemOneClient>,
    input: &str,
    response: &str,
) -> bool {
    use crate::llm::clip_state;
    use superglue::judge::JudgeInput;

    let Some(system_one) = system_one else {
        return true;
    };
    let state = format!(
        "User: {}\nAssistant: {}",
        clip_state(input, 800),
        clip_state(response, 800)
    );
    tracing::info!(model = %system_one.model(), "distill: worth-store started");
    let Ok(verdict) = system_one
        .judge(worth_store_judge(), JudgeInput::text(state))
        .await
    else {
        return true;
    };
    let skip = verdict.bool("worth_storing") == Some(false);
    tracing::info!(skip, "distill: worth-store finished");
    !skip
}

#[cfg(feature = "server")]
fn worth_store_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.worth_store")
            .on_error(OnError::Empty)
            .noul(
                "worth_storing",
                "Is this completed turn worth storing as long-term memory?",
            )
            .criteria(
                "The turn adds a durable fact, preference, decision, or pattern.",
                "The turn is greeting, noise, or already captured with no new content.",
            )
            .done()
            .noul_output("worth_storing", "worth_storing")
            .threshold(crate::llm::NOUL_YES)
            .done()
            .build()
            .expect("worth-store judge")
    })
}

#[cfg(not(feature = "server"))]
pub async fn distill_should_persist(
    _system_one: Option<()>,
    _input: &str,
    _response: &str,
) -> bool {
    true
}

/// Facts System One is confident are durable. Empty set means keep all (System One off or failed).
#[cfg(feature = "server")]
pub async fn facts_should_persist(
    system_one: Option<&crate::llm::SystemOneClient>,
    facts: &[DistilledFact],
) -> Option<Vec<bool>> {
    use crate::llm::clip_state;
    use superglue::judge::{JudgeInput, JudgeItem, VerdictValue};

    let system_one = system_one?;
    if facts.is_empty() {
        return Some(Vec::new());
    }
    let mut fact_json = Vec::new();
    let mut items = Vec::with_capacity(facts.len());
    for (i, fact) in facts.iter().enumerate() {
        items.push(JudgeItem::new(i.to_string()));
        fact_json.push(serde_json::json!({
            "i": i,
            "content": clip_state(&fact.content, 240),
            "domain": fact.domain,
        }));
    }
    let input = JudgeInput::json(serde_json::json!({ "facts": fact_json })).with_items(items);
    tracing::info!(model = %system_one.model(), facts = facts.len(), "distill: facts started");
    let Ok(verdict) = system_one.judge(facts_judge(), input).await else {
        return None;
    };
    let mapped = verdict.map("keep")?;
    let mut keep = Vec::with_capacity(facts.len());
    for i in 0..facts.len() {
        let flag = mapped
            .get(&i.to_string())
            .and_then(VerdictValue::as_bool)
            .unwrap_or(true);
        keep.push(flag);
    }
    tracing::info!("distill: facts finished");
    Some(keep)
}

#[cfg(test)]
mod tests;
