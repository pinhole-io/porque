pub mod pattern_extract;
#[cfg(feature = "server")]
pub mod refine;
pub mod restructuring;
pub mod scheduler;

pub use scheduler::{run_job, spawn_scheduler, ConsolidationJob};

#[cfg(feature = "server")]
pub use refine::{
    apply_pending, clamp_window, format_harness_prompt_section, list_active_lessons,
    list_active_playbooks, parse_delta_json, propose, status, undo, HarnessDelta, HarnessOp,
    RefineApplyResult, RefineProposal, RefineStatus, DEFAULT_REFINE_WINDOW, HARNESS_DOMAIN,
};
