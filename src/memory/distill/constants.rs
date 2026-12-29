#[cfg(feature = "server")]
pub(super) const TURN_DISTILL_SYSTEM: &str = r#"You distill completed assistant turns into durable memory artifacts.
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
pub(super) const WINDOW_PATTERN_SYSTEM: &str = r#"You analyze a batch of recent assistant turns and extract recurring behavioural patterns.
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
