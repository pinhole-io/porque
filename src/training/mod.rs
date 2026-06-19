pub mod eval;
pub mod outbox;

#[cfg(feature = "clickhouse")]
pub mod clickhouse;

pub use eval::eval_mode_detection_fixtures;
