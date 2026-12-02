//! Turn distillation: episodic summaries, facts, and patterns from completed turns.

use async_trait::async_trait;
use serde::Deserialize;

use crate::memory::ContextCondition;
use crate::PorqueMemoryError;

#[cfg(feature = "server")]
use crate::PorqueError;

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

#[cfg(feature = "server")]
fn facts_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.facts")
            .on_error(OnError::Empty)
            .repeat_noul("keep", "Is this a durable fact worth storing?")
            .criteria(
                "A lasting preference, decision, identity, or world fact.",
                "Noise, greeting, or turn-only chatter.",
            )
            .id_prefix("fact:")
            .threshold(crate::llm::NOUL_YES)
            .done()
            .build()
            .expect("facts judge")
    })
}

#[cfg(not(feature = "server"))]
pub async fn facts_should_persist(
    _system_one: Option<()>,
    facts: &[DistilledFact],
) -> Option<Vec<bool>> {
    let _ = facts;
    None
}

/// True when System One is confident `fact` restates `existing`.
#[cfg(feature = "server")]
pub async fn fact_is_near_duplicate(
    system_one: Option<&crate::llm::SystemOneClient>,
    fact: &DistilledFact,
    existing_content: &str,
) -> bool {
    use crate::llm::clip_state;
    use superglue::judge::JudgeInput;

    let Some(system_one) = system_one else {
        return false;
    };
    let state = serde_json::json!({
        "new": clip_state(&fact.content, 240),
        "existing": clip_state(existing_content, 240),
    });
    let Ok(verdict) = system_one
        .judge(near_duplicate_judge(), JudgeInput::json(state))
        .await
    else {
        return false;
    };
    verdict.bool("same") == Some(true)
}

#[cfg(feature = "server")]
fn near_duplicate_judge() -> &'static superglue::judge::JudgeConfig {
    use std::sync::OnceLock;

    use superglue::judge::{JudgeBuilder, OnError};

    static JUDGE: OnceLock<superglue::judge::JudgeConfig> = OnceLock::new();
    JUDGE.get_or_init(|| {
        JudgeBuilder::new("porque.near_duplicate")
            .on_error(OnError::Empty)
            .noul(
                "same",
                "Is the new fact the same as the stored fact, only reworded?",
            )
            .criteria(
                "Same claim. Skip insert.",
                "New or updated information. Store it.",
            )
            .done()
            .noul_output("same", "same")
            .threshold(crate::llm::NOUL_YES)
            .done()
            .build()
            .expect("near-duplicate judge")
    })
}

#[cfg(not(feature = "server"))]
pub async fn fact_is_near_duplicate(
    _system_one: Option<()>,
    _fact: &DistilledFact,
    _existing: &str,
) -> bool {
    false
}

fn heuristic_distillation(input: &str, response: &str) -> TurnDistillation {
    let input_trim = input.trim();
    let response_trim = response.trim();
    let topic = first_sentence_or_truncated(input_trim, 120);
    let summary = if response_trim.is_empty() {
        format!("The user discussed {topic}.")
    } else {
        format!("The user discussed {topic}; the assistant responded.")
    };

    let combined_len = input_trim.len() + response_trim.len();
    let importance = clamp_score(0.25 + (combined_len as f32 / 2000.0).min(0.45));
    let confidence = clamp_score(if response_trim.is_empty() { 0.35 } else { 0.45 });

    TurnDistillation {
        summary,
        importance,
        confidence,
        domain: infer_domain(input_trim),
        facts: Vec::new(),
        patterns: Vec::new(),
    }
}

fn first_sentence_or_truncated(text: &str, max: usize) -> String {
    let sentence = text.split(['.', '!', '?']).next().unwrap_or(text).trim();
    truncate_chars(sentence, max)
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    text.chars().take(max).collect::<String>() + "…"
}

fn infer_domain(input: &str) -> Option<String> {
    let lower = input.to_ascii_lowercase();
    if lower.contains("memory") || lower.contains("porque") {
        Some("memory".into())
    } else if lower.contains("auth") || lower.contains("login") {
        Some("identity".into())
    } else if lower.contains("deploy") || lower.contains("infra") {
        Some("operations".into())
    } else {
        None
    }
}

#[derive(Debug, Deserialize)]
struct RawTurnDistillation {
    summary: String,
    #[serde(default = "default_importance")]
    importance: f32,
    #[serde(default = "default_confidence")]
    confidence: f32,
    domain: Option<String>,
    #[serde(default)]
    facts: Vec<RawDistilledFact>,
    #[serde(default)]
    patterns: Vec<RawDistilledPattern>,
}

#[derive(Debug, Deserialize)]
struct RawDistilledFact {
    content: String,
    summary: Option<String>,
    domain: Option<String>,
    #[serde(default = "default_fact_confidence")]
    confidence: f32,
    #[serde(default = "default_fact_importance")]
    importance: f32,
}

#[derive(Debug, Deserialize)]
struct RawDistilledPattern {
    content: String,
    summary: Option<String>,
    domain: Option<String>,
    #[serde(default = "default_pattern_confidence")]
    confidence: f32,
    #[serde(default = "default_pattern_importance")]
    importance: f32,
    #[serde(default)]
    applies_when: RawAppliesWhen,
}

#[derive(Debug, Default, Deserialize)]
struct RawAppliesWhen {
    #[serde(default)]
    modes: Vec<String>,
    #[serde(default)]
    topic_keywords: Vec<String>,
    #[serde(default)]
    project_ids: Vec<String>,
    #[serde(default)]
    domains: Vec<String>,
    preference_group: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawWindowPatterns {
    #[serde(default)]
    patterns: Vec<RawDistilledPattern>,
}

fn default_importance() -> f32 {
    0.5
}
fn default_confidence() -> f32 {
    0.6
}
fn default_fact_confidence() -> f32 {
    0.85
}
fn default_fact_importance() -> f32 {
    0.75
}
fn default_pattern_confidence() -> f32 {
    0.65
}
fn default_pattern_importance() -> f32 {
    0.55
}

pub fn parse_turn_distillation_json(raw: &str) -> Result<TurnDistillation, PorqueMemoryError> {
    let json_text = extract_json_object(raw);
    let parsed: RawTurnDistillation = serde_json::from_str(&json_text)?;
    Ok(normalize_turn_distillation(parsed))
}

pub fn parse_window_patterns_json(raw: &str) -> Result<Vec<DistilledPattern>, PorqueMemoryError> {
    let json_text = extract_json_object(raw);
    let parsed: RawWindowPatterns = serde_json::from_str(&json_text)?;
    Ok(parsed.patterns.into_iter().map(normalize_pattern).collect())
}

fn normalize_turn_distillation(raw: RawTurnDistillation) -> TurnDistillation {
    TurnDistillation {
        summary: raw.summary.trim().to_string(),
        importance: clamp_score(raw.importance),
        confidence: clamp_score(raw.confidence),
        domain: raw
            .domain
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty()),
        facts: raw.facts.into_iter().filter_map(normalize_fact).collect(),
        patterns: raw.patterns.into_iter().map(normalize_pattern).collect(),
    }
}

fn normalize_fact(raw: RawDistilledFact) -> Option<DistilledFact> {
    let content = raw.content.trim();
    if content.is_empty() || is_transcript_like(content) {
        return None;
    }
    Some(DistilledFact {
        content: content.to_string(),
        summary: raw
            .summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        domain: raw
            .domain
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty()),
        confidence: clamp_score(raw.confidence),
        importance: clamp_score(raw.importance),
    })
}

fn normalize_pattern(raw: RawDistilledPattern) -> DistilledPattern {
    let content = raw.content.trim();
    DistilledPattern {
        content: if content.is_empty() {
            "Recurring preference observed across recent turns.".into()
        } else {
            content.to_string()
        },
        summary: raw
            .summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        domain: raw
            .domain
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty()),
        confidence: clamp_score(raw.confidence),
        importance: clamp_score(raw.importance),
        applies_when: ContextCondition {
            modes: raw.applies_when.modes,
            topic_keywords: raw.applies_when.topic_keywords,
            project_ids: raw.applies_when.project_ids,
            domains: raw.applies_when.domains,
            preference_group: raw
                .applies_when
                .preference_group
                .or_else(|| Some("consolidation".into())),
        },
    }
}

fn extract_json_object(text: &str) -> String {
    if let Some(start) = text.find('{') {
        if let Some(end) = text.rfind('}') {
            return text[start..=end].to_string();
        }
    }
    text.trim().to_string()
}

#[cfg(feature = "server")]
const TURN_DISTILL_SYSTEM: &str = r#"You distill completed assistant turns into durable memory artifacts.
Respond with a single JSON object only (no markdown fences).

Schema:
{
  "summary": "1-3 sentence episodic summary in third person. Never use User:/Assistant: transcript format.",
  "importance": 0.0-1.0,
  "confidence": 0.0-1.0,
  "domain": "optional short topic domain or null",
  "facts": [
    {
      "content": "durable claim about the user, project, or decision",
      "summary": "short label",
      "domain": "optional domain",
      "confidence": 0.0-1.0,
      "importance": 0.0-1.0
    }
  ],
  "patterns": [
    {
      "content": "behavioural preference inferred from this turn",
      "summary": "short label",
      "domain": "optional domain",
      "confidence": 0.0-1.0,
      "importance": 0.0-1.0,
      "applies_when": {
        "modes": ["exploration"],
        "topic_keywords": ["keyword"],
        "project_ids": [],
        "domains": [],
        "preference_group": "optional"
      }
    }
  ]
}

Only include facts that are likely to remain true. Only include patterns when a clear preference is visible.
Omit facts/patterns arrays when none apply."#;

#[cfg(feature = "server")]
const WINDOW_PATTERN_SYSTEM: &str = r#"You analyze a batch of recent assistant turns and extract recurring behavioural patterns.
Respond with a single JSON object only (no markdown fences).

Schema:
{
  "patterns": [
    {
      "content": "generalized preference or recurring behaviour",
      "summary": "short label",
      "domain": "optional domain",
      "confidence": 0.0-1.0,
      "importance": 0.0-1.0,
      "applies_when": {
        "modes": ["exploration", "execution"],
        "topic_keywords": ["keyword"],
        "project_ids": [],
        "domains": [],
        "preference_group": "consolidation"
      }
    }
  ]
}

Return at most 5 patterns. Never copy transcript text. Only include patterns supported by multiple turns or by repeated interaction signals (corrections, denials, approvals, ignored prompts)."#;

#[cfg(feature = "server")]
async fn llm_distill_turn(
    llm: &crate::llm::LlmClient,
    input: &str,
    response: &str,
) -> Result<TurnDistillation, PorqueError> {
    let user_prompt = format!(
        "Distill this completed turn.\n\nUser input:\n{input}\n\nAssistant response:\n{response}"
    );
    let outcome = llm
        .complete_turn(TURN_DISTILL_SYSTEM, &[], &user_prompt)
        .await?;
    let content = outcome.content.unwrap_or_default();
    parse_turn_distillation_json(&content).map_err(|e| PorqueError::Llm(e.to_string()))
}

#[cfg(feature = "server")]
async fn llm_distill_window_patterns(
    llm: &crate::llm::LlmClient,
    turns: &[(String, String)],
    signal_notes: &str,
) -> Result<Vec<DistilledPattern>, PorqueError> {
    let mut body = String::from("Recent turns:\n");
    for (idx, (input, response)) in turns.iter().enumerate().take(40) {
        body.push_str(&format!(
            "\n--- Turn {} ---\nUser: {}\nAssistant: {}\n",
            idx + 1,
            truncate_chars(input, 400),
            truncate_chars(response, 400),
        ));
    }
    if !signal_notes.trim().is_empty() {
        body.push_str("\n## Interaction signals\n");
        body.push_str(signal_notes);
    }
    let outcome = llm.complete_turn(WINDOW_PATTERN_SYSTEM, &[], &body).await?;
    let content = outcome.content.unwrap_or_default();
    parse_window_patterns_json(&content).map_err(|e| PorqueError::Llm(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_distillation_json() {
        let raw = r#"{
          "summary": "The user asked about memory distillation and received an architecture review.",
          "importance": 1.2,
          "confidence": -0.1,
          "domain": "memory",
          "facts": [{"content": "The user prefers distilled summaries over raw transcripts.", "summary": "summary preference", "domain": "memory", "confidence": 0.9, "importance": 0.8}],
          "patterns": []
        }"#;
        let parsed = parse_turn_distillation_json(raw).unwrap();
        assert_eq!(parsed.importance, 1.0);
        assert_eq!(parsed.confidence, 0.0);
        assert_eq!(parsed.facts.len(), 1);
        assert!(!is_transcript_like(&parsed.summary));
    }

    #[test]
    fn rejects_transcript_like_facts() {
        let raw = r#"{
          "summary": "Discussed authentication.",
          "importance": 0.5,
          "confidence": 0.5,
          "facts": [{"content": "User: fix auth\nAssistant: done", "confidence": 0.8, "importance": 0.8}]
        }"#;
        let parsed = parse_turn_distillation_json(raw).unwrap();
        assert!(parsed.facts.is_empty());
    }

    #[test]
    fn heuristic_never_uses_transcript_format() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let distiller = HeuristicDistiller;
        let out = rt.block_on(async {
            distiller
                .distill("How does memory work?", "It stores summaries.")
                .await
        });
        assert!(!is_transcript_like(&out.summary));
        assert!(out.importance > 0.0);
        assert!(out.confidence > 0.0);
    }

    #[test]
    fn parses_window_patterns_json() {
        let raw = r#"{"patterns":[{"content":"Prefers detailed architecture discussion.","summary":"architecture depth","confidence":0.7,"importance":0.6,"applies_when":{"modes":["exploration"],"topic_keywords":["architecture"]}}]}"#;
        let patterns = super::parse_window_patterns_json(raw).unwrap();
        assert_eq!(patterns.len(), 1);
        assert_eq!(patterns[0].applies_when.modes, vec!["exploration"]);
    }

    #[cfg(feature = "server")]
    mod system_one {
        use super::*;
        use crate::llm::system_one::test_client_for;
        use serde_json::json;
        use std::time::Duration;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        fn noul_body(noul: f64) -> serde_json::Value {
            json!({
                "model": "jev-latest",
                "answers": { "worth_storing": { "type": "noul", "noul": noul } },
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })
        }

        #[tokio::test]
        async fn confident_no_skips_persist() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(noul_body(0.1)))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            assert!(!distill_should_persist(Some(&system_one), "hi", "hello").await);
        }

        #[tokio::test]
        async fn failure_still_persists() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                    "error": { "message": "upstream exploded" }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            assert!(distill_should_persist(Some(&system_one), "remember this", "ok").await);
        }

        #[tokio::test]
        async fn timeout_still_persists() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(noul_body(0.1))
                        .set_delay(Duration::from_secs(2)),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri()).with_timeout(Duration::from_millis(40));
            assert!(distill_should_persist(Some(&system_one), "remember this", "ok").await);
        }

        fn fact(content: &str) -> DistilledFact {
            DistilledFact {
                content: content.into(),
                summary: None,
                domain: Some("general".into()),
                confidence: 0.8,
                importance: 0.7,
            }
        }

        fn fact_noul_body(pairs: &[(&str, f64)]) -> serde_json::Value {
            let mut answers = serde_json::Map::new();
            for (key, noul) in pairs {
                answers.insert((*key).to_string(), json!({ "type": "noul", "noul": noul }));
            }
            json!({
                "model": "jev-latest",
                "answers": answers,
                "usage": { "input_tokens": 4, "output_tokens": 1 }
            })
        }

        #[tokio::test]
        async fn fact_noul_skips_noise() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(fact_noul_body(&[("fact:0", 0.1), ("fact:1", 0.9)])),
                )
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let keep =
                facts_should_persist(Some(&system_one), &[fact("hi"), fact("uses rust")]).await;
            assert_eq!(keep, Some(vec![false, true]));
        }

        #[tokio::test]
        async fn fact_noul_failure_keeps_all() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                    "error": { "message": "upstream exploded" }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            let keep = facts_should_persist(Some(&system_one), &[fact("uses rust")]).await;
            assert!(keep.is_none());
        }

        #[tokio::test]
        async fn near_duplicate_confident_yes_skips() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "model": "jev-latest",
                    "answers": { "same": { "type": "noul", "noul": 0.9 } },
                    "usage": { "input_tokens": 4, "output_tokens": 1 }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            assert!(
                fact_is_near_duplicate(Some(&system_one), &fact("prefers rust"), "likes rust")
                    .await
            );
        }

        #[tokio::test]
        async fn near_duplicate_failure_inserts() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                    "error": { "message": "upstream exploded" }
                })))
                .mount(&server)
                .await;
            let system_one = test_client_for(&server.uri());
            assert!(
                !fact_is_near_duplicate(Some(&system_one), &fact("prefers rust"), "likes rust")
                    .await
            );
        }
    }
}
