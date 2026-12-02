pub mod distill;
pub mod domain;
pub mod prompt_markdown;
pub mod reinforcement;
pub mod retrieval;

pub use distill::{
    build_turn_distiller, clamp_score, distill_should_persist, distill_turn_with_fallback,
    distill_window_patterns_with_fallback, distill_window_patterns_with_signals,
    fact_is_near_duplicate, facts_should_persist, is_transcript_like, parse_turn_distillation_json,
    parse_window_patterns_json, DistilledFact, DistilledPattern, HeuristicDistiller,
    TurnDistillation, TurnDistiller,
};
#[cfg(feature = "server")]
pub use distill::{FallbackDistiller, LlmDistiller};
pub use domain::*;
pub use prompt_markdown::{
    format_retrieval_degraded, format_retrieval_output_markdown, RetrievalMarkdownConfig,
};
pub use retrieval::{
    apply_active_contradiction_resolution, lexical_overlap, pick_contradiction_winner_pair,
    prioritize_within_budget, reconcile_pattern_preferences, ExplicitVoice, MemoryRetriever,
    RetrievalDegraded, RetrievalOutput, RetrieveOpts,
};
