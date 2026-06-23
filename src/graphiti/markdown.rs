//! Prompt markdown for Graphiti facts.

use super::types::{GraphContextDegraded, GraphContextSnapshot};

/// Render graph facts for injection into the turn harness.
#[must_use]
pub fn format_graph_context_markdown(snapshot: &GraphContextSnapshot) -> String {
    if matches!(snapshot.degraded, GraphContextDegraded::Error { .. }) {
        return String::new();
    }
    if snapshot.facts.is_empty() {
        return String::new();
    }

    let mut out = String::from("### Graph context\n\n");
    for fact in &snapshot.facts {
        out.push_str(&format!("- **{}**: {}", fact.name, fact.fact));
        if let Some(valid_at) = fact.valid_at {
            out.push_str(&format!(" _(valid from {valid_at})_"));
        }
        if let Some(invalid_at) = fact.invalid_at {
            out.push_str(&format!(" _(invalid at {invalid_at})_"));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphiti::types::GraphFact;

    #[test]
    fn renders_facts_with_heading() {
        let snapshot = GraphContextSnapshot {
            facts: vec![GraphFact {
                uuid: "abc".into(),
                name: "Project".into(),
                fact: "Uses Restate".into(),
                valid_at: None,
                invalid_at: None,
            }],
            degraded: GraphContextDegraded::None,
        };
        let md = format_graph_context_markdown(&snapshot);
        assert!(md.contains("### Graph context"));
        assert!(md.contains("Uses Restate"));
    }

    #[test]
    fn degraded_snapshot_is_empty() {
        let snapshot = GraphContextSnapshot::degraded("timeout");
        assert!(format_graph_context_markdown(&snapshot).is_empty());
    }
}
