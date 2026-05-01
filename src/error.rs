use thiserror::Error;

#[derive(Debug, Error)]
pub enum JarvisMemoryError {
    #[error("database: {0}")]
    Database(#[from] sqlx::Error),

    #[error("migrate: {0}")]
    Migrate(#[from] sqlx::migrate::MigrateError),

    #[error("serialization: {0}")]
    SerdeJson(#[from] serde_json::Error),

    #[error("redis: {0}")]
    Redis(String),

    #[error("missing memory {0}")]
    MemoryNotFound(uuid::Uuid),

    #[error("invalid state: {0}")]
    InvalidState(String),
}
