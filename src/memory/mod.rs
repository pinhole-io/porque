pub mod domain;
pub mod prompt_markdown;
pub mod reinforcement;
pub mod retrieval;

pub use domain::*;
pub use prompt_markdown::{
    format_retrieval_degraded, format_retrieval_output_markdown, RetrievalMarkdownConfig,
};
pub use retrieval::{
    apply_active_contradiction_resolution, lexical_overlap, pick_contradiction_winner_pair,
    prioritize_within_budget, reconcile_pattern_preferences, ExplicitVoice, MemoryRetriever,
    RetrievalDegraded, RetrievalOutput, RetrieveOpts,
};
