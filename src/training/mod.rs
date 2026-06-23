#[cfg(feature = "server")]
pub mod eval;
pub mod outbox;

#[cfg(feature = "clickhouse")]
pub mod clickhouse;

#[cfg(feature = "server")]
pub use eval::eval_mode_detection_fixtures;
