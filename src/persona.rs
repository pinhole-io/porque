//! Immutable **stable character** prose for Jarvis (source: `prompts/stable_character.md`).
//!
//! The Loom runtime composes this string with a short **loom / Restate tooling** appendix;
//! operational tool goals live in `loom`’s `loki_agent_spec`, not in this file.

/// Markdown body for prompts: stable character only (no Loom/stack specifics).
pub const STABLE_CHARACTER: &str = include_str!("../prompts/stable_character.md");
