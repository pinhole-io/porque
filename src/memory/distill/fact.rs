#[cfg(feature = "server")]
use super::constants::{TURN_DISTILL_SYSTEM, WINDOW_PATTERN_SYSTEM};
use super::types::{RawDistilledFact, RawDistilledPattern, RawTurnDistillation, RawWindowPatterns};
use super::*;

#[cfg(feature = "server")]
pub(super) fn facts_judge() -> &'static superglue::judge::JudgeConfig {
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
pub(super) fn near_duplicate_judge() -> &'static superglue::judge::JudgeConfig {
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

pub(super) fn heuristic_distillation(input: &str, response: &str) -> TurnDistillation {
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

pub(super) fn first_sentence_or_truncated(text: &str, max: usize) -> String {
    let sentence = text.split(['.', '!', '?']).next().unwrap_or(text).trim();
    truncate_chars(sentence, max)
}

pub(super) fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    text.chars().take(max).collect::<String>() + "…"
}

pub(super) fn infer_domain(input: &str) -> Option<String> {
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

pub(super) fn default_importance() -> f32 {
    0.5
}

pub(super) fn default_confidence() -> f32 {
    0.6
}

pub(super) fn default_fact_confidence() -> f32 {
    0.85
}

pub(super) fn default_fact_importance() -> f32 {
    0.75
}

pub(super) fn default_pattern_confidence() -> f32 {
    0.65
}

pub(super) fn default_pattern_importance() -> f32 {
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

pub(super) fn normalize_turn_distillation(raw: RawTurnDistillation) -> TurnDistillation {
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

pub(super) fn normalize_fact(raw: RawDistilledFact) -> Option<DistilledFact> {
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

pub(super) fn normalize_pattern(raw: RawDistilledPattern) -> DistilledPattern {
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

pub(super) fn extract_json_object(text: &str) -> String {
    if let Some(start) = text.find('{') {
        if let Some(end) = text.rfind('}') {
            return text[start..=end].to_string();
        }
    }
    text.trim().to_string()
}

#[cfg(feature = "server")]
pub(super) async fn llm_distill_turn(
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
pub(super) async fn llm_distill_window_patterns(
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
