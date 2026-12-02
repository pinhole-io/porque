use thiserror::Error;

#[derive(Debug, Error)]
pub enum PorqueMemoryError {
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

    #[error("missing session {0}")]
    SessionNotFound(uuid::Uuid),

    #[error("missing turn {0}")]
    TurnNotFound(uuid::Uuid),

    #[error("missing artifact {0}")]
    ArtifactNotFound(uuid::Uuid),

    #[error("invalid state: {0}")]
    InvalidState(String),

    #[error("invalid signal: {0}")]
    InvalidSignal(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error(transparent)]
    InvalidScope(#[from] crate::scope::AgentScopeError),
}

#[cfg(feature = "server")]
#[derive(Debug, Error)]
pub enum PorqueError {
    #[error(transparent)]
    Memory(#[from] PorqueMemoryError),

    #[error("config: {0}")]
    Config(#[from] crate::config::ConfigError),

    #[error("llm: {0}")]
    Llm(String),

    #[error("turns disabled; set PORQUE_TURNS_ENABLED=1 and OPENAI_API_KEY")]
    TurnsDisabled,

    #[error("admin endpoints disabled; set PORQUE_ADMIN_ENABLED=1")]
    AdminDisabled,

    #[error("graphiti: {0}")]
    GraphContext(String),
}
