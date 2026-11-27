//! Markdown bundle for LLM preamble / tool payloads from [`crate::memory::RetrievalOutput`].
//!
//! Surfaces degraded path, hydrated **active_goals**, **profile_snapshot**, and ranked **items**
//! (`docs/personality-and-turns.md` step “retrieved memories and active goals”).

use super::domain::{GoalRecord, MemoryType, ScoredMemory, UserProfileVersion};
use super::{RetrievalDegraded, RetrievalOutput};

/// Tunables for [`format_retrieval_output_markdown`].
#[derive(Clone, Debug)]
pub struct RetrievalMarkdownConfig {
    /// Leading markdown heading (single line).
    pub section_heading: &'static str,
    /// Characters kept per ranked memory summary+content line (word-ish trim at end).
    pub memory_line_char_cap: usize,
    /// Emit `### Active goals …` when `active_goals` is non-empty.
    pub include_goals: bool,
    /// Emit `### User profile …` when `profile_snapshot` is `Some`.
    pub include_profile: bool,
    /// Max JSON chars for serialized `profile_data` (remainder truncated with `…`).
    pub profile_json_max_chars: usize,
}

impl Default for RetrievalMarkdownConfig {
    fn default() -> Self {
        Self {
            section_heading: "### Porque memory (retrieved)",
            memory_line_char_cap: 220,
            include_goals: true,
            include_profile: true,
            profile_json_max_chars: 4_096,
        }
    }
}

/// Human-readable degraded status for prompting.
#[must_use]
pub fn format_retrieval_degraded(d: &RetrievalDegraded) -> String {
    match d {
        RetrievalDegraded::None => "none".into(),
        RetrievalDegraded::VectorError { detail } => format!("vector_error ({detail})"),
    }
}

#[must_use]
fn memory_kind_label(mt: &MemoryType) -> &'static str {
    match mt {
        MemoryType::Fact => "fact",
        MemoryType::Interaction => "interaction",
        MemoryType::Pattern => "pattern",
        MemoryType::Artifact => "artifact",
    }
}

fn clip_text(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.replace('\n', " ");
    }
    let collapsed = s.replace('\n', " ");
    let chars: Vec<char> = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    let mut cut = chars.len();
    if let Some(ix) = chars.iter().rposition(|c| c.is_whitespace()) {
        let min_kept = (max_chars * 2 / 3).max(48);
        if ix >= min_kept {
            cut = ix;
        }
    }
    format!(
        "{}…",
        chars[..cut.min(chars.len())]
            .iter()
            .collect::<String>()
            .trim_end()
    )
}

fn format_goals(goals: &[GoalRecord]) -> String {
    let mut s = String::from("### Active goals (hydrated)\n\n");
    for g in goals {
        s.push_str(&format!(
            "- {}\n  - id `{}` · type `{}` · status `{}` · confidence {:.2}\n",
            g.statement, g.id, g.goal_type, g.status, g.confidence
        ));
    }
    s.push('\n');
    s
}

fn format_profile(p: &UserProfileVersion, max_json: usize) -> String {
    let mut json_s = serde_json::to_string_pretty(&p.profile_data)
        .unwrap_or_else(|_| p.profile_data.to_string());
    if json_s.chars().count() > max_json {
        json_s = format!(
            "{}…",
            json_s
                .chars()
                .take(max_json.saturating_sub(1))
                .collect::<String>()
        );
    }
    format!(
        "### User profile (snapshot)\n\n- version `{}` · id `{}`\n```json\n{json_s}\n```\n\n",
        p.version, p.id
    )
}

fn format_ranked(items: &[ScoredMemory], line_cap: usize) -> String {
    let mut s = String::from("### Ranked memories\n\n");
    if items.is_empty() {
        s.push_str("_(none in bundle after filters / budget)_\n");
        return s;
    }
    for (i, sm) in items.iter().enumerate() {
        let body = match sm.memory.summary.as_deref() {
            Some(head) if !head.trim().is_empty() => {
                format!("{}: {}", head.trim_end(), sm.memory.content)
            }
            _ => sm.memory.content.clone(),
        };
        let line = clip_text(&body, line_cap);
        s.push_str(&format!(
            "{}. `{}` **[{}]** relevance={:.2} similarity={:.2}\n    {}\n",
            i + 1,
            sm.memory.id,
            memory_kind_label(&sm.memory.memory_type),
            sm.relevance,
            sm.similarity,
            line,
        ));
    }
    s.push('\n');
    s
}

/// Build a markdown block summarizing retrieval for injection into model context.
#[must_use]
pub fn format_retrieval_output_markdown(
    out: &RetrievalOutput,
    cfg: &RetrievalMarkdownConfig,
) -> String {
    let mut sections = Vec::new();
    sections.push(format!("{}\n\n", cfg.section_heading.trim()));

    sections.push(format!(
        "**Retrieval degraded:** `{}`\n\n",
        format_retrieval_degraded(&out.degraded),
    ));

    if cfg.include_goals && !out.active_goals.is_empty() {
        sections.push(format_goals(&out.active_goals));
    }

    if cfg.include_profile {
        if let Some(p) = &out.profile_snapshot {
            sections.push(format_profile(p, cfg.profile_json_max_chars));
        }
    }

    sections.push(format_ranked(&out.items, cfg.memory_line_char_cap));

    sections.concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, Utc};
    use serde_json::json;
    use uuid::Uuid;

    use crate::memory::domain::{GoalRecord, MemoryRecord, MemoryState, UserProfileVersion};

    fn stub_memory(
        now: DateTime<Utc>,
        id: Uuid,
        summary: Option<&str>,
        content: &str,
    ) -> MemoryRecord {
        MemoryRecord {
            id,
            content: content.into(),
            summary: summary.map(String::from),
            memory_type: MemoryType::Fact,
            valid_from: now,
            valid_until: None,
            confidence: 0.9,
            importance: 0.5,
            applies_when: None,
            projects: vec![],
            domain: None,
            supersedes_id: None,
            source_turn_id: None,
            retrieval_count: 0,
            last_reinforced: None,
            state: MemoryState::Stable,
            created_at: now,
            updated_at: now,
        }
    }

    #[test]
    fn includes_goals_profile_and_ranked_heading() {
        let now = Utc::now();
        let out = RetrievalOutput {
            items: vec![ScoredMemory {
                memory: MemoryRecord {
                    id: Uuid::nil(),
                    content: "demo content alpha".into(),
                    summary: Some("sx".into()),
                    memory_type: MemoryType::Fact,
                    valid_from: now,
                    valid_until: None,
                    confidence: 0.9,
                    importance: 0.8,
                    applies_when: None,
                    projects: vec![],
                    domain: None,
                    supersedes_id: None,
                    source_turn_id: None,
                    retrieval_count: 0,
                    last_reinforced: None,
                    state: MemoryState::Stable,
                    created_at: now,
                    updated_at: now,
                },
                similarity: 0.42,
                relevance: 0.9,
            }],
            profile_snapshot: Some(UserProfileVersion {
                id: Uuid::nil(),
                version: 1,
                profile_data: json!({ "tone": "terse" }),
                derived_from: vec![],
                created_at: now,
                supersedes_id: None,
            }),
            active_goals: vec![GoalRecord {
                id: Uuid::nil(),
                statement: "Ship memory".into(),
                goal_type: "milestone".into(),
                status: "active".into(),
                confidence: 0.9,
                derived_from: vec![],
                created_at: now,
                updated_at: now,
            }],
            degraded: RetrievalDegraded::None,
        };
        let md = format_retrieval_output_markdown(&out, &RetrievalMarkdownConfig::default());
        assert!(md.contains("### Porque memory"));
        assert!(md.contains("**Retrieval degraded:**"));
        assert!(md.contains("### Active goals"));
        assert!(md.contains("Ship memory"));
        assert!(md.contains("### User profile"));
        assert!(md.contains("\"tone\""));
        assert!(md.contains("### Ranked memories"));
        assert!(md.contains("demo content alpha"));
    }

    #[test]
    fn degraded_vector_error_appears_in_markdown() {
        let out = RetrievalOutput {
            items: vec![],
            profile_snapshot: None,
            active_goals: vec![],
            degraded: RetrievalDegraded::VectorError {
                detail: "index unreachable".into(),
            },
        };
        let md = format_retrieval_output_markdown(&out, &RetrievalMarkdownConfig::default());
        assert!(md.contains("**Retrieval degraded:**"));
        assert!(md.contains("vector_error"));
        assert!(md.contains("index unreachable"));
    }

    #[test]
    fn empty_items_shows_ranked_placeholder() {
        let out = RetrievalOutput {
            items: vec![],
            profile_snapshot: None,
            active_goals: vec![],
            degraded: RetrievalDegraded::None,
        };
        let md = format_retrieval_output_markdown(&out, &RetrievalMarkdownConfig::default());
        assert!(md.contains("### Ranked memories"));
        assert!(md.contains("none in bundle after filters"));
    }

    #[test]
    fn include_goals_false_skips_goal_section() {
        let now = Utc::now();
        let out = RetrievalOutput {
            items: vec![],
            profile_snapshot: None,
            active_goals: vec![GoalRecord {
                id: Uuid::nil(),
                statement: "hidden goal".into(),
                goal_type: "t".into(),
                status: "active".into(),
                confidence: 0.8,
                derived_from: vec![],
                created_at: now,
                updated_at: now,
            }],
            degraded: RetrievalDegraded::None,
        };
        let cfg = RetrievalMarkdownConfig {
            include_goals: false,
            ..Default::default()
        };
        let md = format_retrieval_output_markdown(&out, &cfg);
        assert!(!md.contains("### Active goals"));
        assert!(!md.contains("hidden goal"));
    }

    #[test]
    fn include_profile_false_skips_profile_section() {
        let now = Utc::now();
        let out = RetrievalOutput {
            items: vec![],
            profile_snapshot: Some(UserProfileVersion {
                id: Uuid::nil(),
                version: 1,
                profile_data: json!({ "secret": true }),
                derived_from: vec![],
                created_at: now,
                supersedes_id: None,
            }),
            active_goals: vec![],
            degraded: RetrievalDegraded::None,
        };
        let cfg = RetrievalMarkdownConfig {
            include_profile: false,
            ..Default::default()
        };
        let md = format_retrieval_output_markdown(&out, &cfg);
        assert!(!md.contains("### User profile"));
        assert!(!md.contains("secret"));
    }

    #[test]
    fn ranked_line_joins_summary_with_colon() {
        let now = Utc::now();
        let id = Uuid::parse_str("11111111-1111-4111-8111-111111111111").unwrap();
        let out = RetrievalOutput {
            items: vec![ScoredMemory {
                memory: stub_memory(now, id, Some("Topic"), "body text here"),
                similarity: 0.5,
                relevance: 0.6,
            }],
            profile_snapshot: None,
            active_goals: vec![],
            degraded: RetrievalDegraded::None,
        };
        let md = format_retrieval_output_markdown(&out, &RetrievalMarkdownConfig::default());
        assert!(md.contains("Topic: body text here"));
    }

    #[test]
    fn multi_goal_emits_statement_and_ids() {
        let now = Utc::now();
        let g1 = Uuid::parse_str("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa").unwrap();
        let g2 = Uuid::parse_str("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb").unwrap();
        let out = RetrievalOutput {
            items: vec![],
            profile_snapshot: None,
            active_goals: vec![
                GoalRecord {
                    id: g1,
                    statement: "First milestone".into(),
                    goal_type: "a".into(),
                    status: "active".into(),
                    confidence: 0.7,
                    derived_from: vec![],
                    created_at: now,
                    updated_at: now,
                },
                GoalRecord {
                    id: g2,
                    statement: "Second milestone".into(),
                    goal_type: "b".into(),
                    status: "pending".into(),
                    confidence: 0.65,
                    derived_from: vec![],
                    created_at: now,
                    updated_at: now,
                },
            ],
            degraded: RetrievalDegraded::None,
        };
        let md = format_retrieval_output_markdown(&out, &RetrievalMarkdownConfig::default());
        assert!(md.contains("First milestone"));
        assert!(md.contains("Second milestone"));
        assert!(md.contains(&format!("id `{}` · type `a`", g1)));
        assert!(md.contains(&format!("id `{}` · type `b`", g2)));
    }
}
