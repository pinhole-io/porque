//! Continual Harness Refiner: online propose/apply/undo of supplemental harness state.

pub mod apply;
pub mod delta;
pub mod propose;
pub mod snapshot;

pub use apply::{
    apply_pending, format_harness_prompt_section, list_active_lessons, list_active_playbooks,
    status, undo,
};
pub use delta::{
    HarnessDelta, HarnessOp, RefineApplyResult, RefineProposal, RefineStatus, HARNESS_DOMAIN,
    HARNESS_PREFERENCE_GROUP,
};
pub use propose::{clamp_window, parse_delta_json, propose, DEFAULT_REFINE_WINDOW};
pub use snapshot::{latest_snapshot, RefineSnapshot};

use crate::PorqueError;
use crate::PorqueMemoryError;

pub(crate) fn mem_err(e: impl Into<PorqueMemoryError>) -> PorqueError {
    PorqueError::Memory(e.into())
}
