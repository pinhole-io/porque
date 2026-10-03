//! Validated configuration from environment variables.

use std::env;

use thiserror::Error;

pub const ENV_DATABASE_URL: &str = "PORQUE_DATABASE_URL";
pub const ENV_DATABASE_URL_ALT: &str = "DATABASE_URL";

#[derive(Debug, Clone)]
pub struct PorqueConfig {
    pub database_url: String,
    pub redis_url: Option<String>,
    pub qdrant_url: Option<String>,
    pub qdrant_collection: String,
    pub qdrant_dims: usize,
    pub openai_api_key: Option<String>,
    pub openai_base_url: String,
    pub openai_model: String,
    pub embedding_model: String,
    pub embedder_kind: String,
    pub bind_addr: String,
    pub turns_enabled: bool,
    pub consolidation_enabled: bool,
    pub clickhouse_url: Option<String>,
    pub admin_enabled: bool,
    pub graphiti_url: Option<String>,
    pub graphiti_max_facts: usize,
    pub graphiti_ingest_enabled: bool,
    pub graphiti_read_timeout_ms: u64,
    pub graphiti_ingest_timeout_ms: u64,
    pub typesafe_api_key: Option<String>,
    pub typesafe_base_url: Option<String>,
    /// Empty means Jev is off. Default `typesafe:jev-latest` when a TypeSafe key exists.
    pub jev_model: String,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("missing required environment variable {0} (also tried {1})")]
    MissingDatabaseUrl(&'static str, &'static str),
    #[error("turns are enabled but OPENAI_API_KEY is not set")]
    MissingOpenAiKey,
    #[error("invalid {name}: {detail}")]
    Invalid { name: &'static str, detail: String },
}

impl PorqueConfig {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_env_with_turns(None)
    }

    /// Load configuration for a host that owns the model loop.
    ///
    /// This mode disables Porque's internal turn completer and does not require
    /// `OPENAI_API_KEY`.
    pub fn from_env_for_external_agent() -> Result<Self, ConfigError> {
        Self::from_env_with_turns(Some(false))
    }

    fn from_env_with_turns(turns_enabled: Option<bool>) -> Result<Self, ConfigError> {
        let database_url = env::var(ENV_DATABASE_URL)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| env::var(ENV_DATABASE_URL_ALT).ok())
            .filter(|s| !s.trim().is_empty())
            .ok_or(ConfigError::MissingDatabaseUrl(
                ENV_DATABASE_URL,
                ENV_DATABASE_URL_ALT,
            ))?;

        let turns_enabled =
            turns_enabled.unwrap_or_else(|| env_truthy("PORQUE_TURNS_ENABLED", true));
        let openai_api_key = env::var("OPENAI_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        if turns_enabled && openai_api_key.is_none() {
            return Err(ConfigError::MissingOpenAiKey);
        }

        let qdrant_dims = env::var("QDRANT_DIMS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1536);

        let graphiti_url = env::var("PORQUE_GRAPHITI_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());

        let typesafe_api_key = env::var("TYPESAFE_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let typesafe_base_url = env::var("TYPESAFE_BASE_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let jev_model = env::var("PORQUE_JEV_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "typesafe:jev-latest".into());

        Ok(Self {
            database_url,
            redis_url: env::var("REDIS_URL")
                .ok()
                .or_else(|| env::var("PORQUE_REDIS_URL").ok())
                .filter(|s| !s.trim().is_empty()),
            qdrant_url: env::var("QDRANT_URL").ok().filter(|s| !s.trim().is_empty()),
            qdrant_collection: env::var("QDRANT_COLLECTION")
                .unwrap_or_else(|_| "porque_mem".into()),
            qdrant_dims,
            openai_api_key,
            openai_base_url: env::var("OPENAI_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com".into())
                .trim_end_matches('/')
                .to_string(),
            openai_model: env::var("PORQUE_OPENAI_MODEL")
                .or_else(|_| env::var("OPENAI_MODEL"))
                .unwrap_or_else(|_| "gpt-4o-mini".into()),
            embedding_model: env::var("PORQUE_EMBEDDING_MODEL")
                .unwrap_or_else(|_| "text-embedding-3-small".into()),
            embedder_kind: env::var("PORQUE_EMBEDDER").unwrap_or_else(|_| "lexical".into()),
            bind_addr: env::var("PORQUE_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into()),
            turns_enabled,
            consolidation_enabled: env_truthy("PORQUE_CONSOLIDATION_ENABLED", false),
            clickhouse_url: env::var("CLICKHOUSE_URL")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            admin_enabled: env_truthy("PORQUE_ADMIN_ENABLED", false),
            graphiti_url: graphiti_url.clone(),
            graphiti_max_facts: env::var("PORQUE_GRAPHITI_MAX_FACTS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
            graphiti_ingest_enabled: match env::var("PORQUE_GRAPHITI_INGEST_ENABLED") {
                Ok(_) => env_truthy("PORQUE_GRAPHITI_INGEST_ENABLED", true),
                Err(_) => graphiti_url.is_some(),
            },
            graphiti_read_timeout_ms: env::var("PORQUE_GRAPHITI_TIMEOUT_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(5000),
            graphiti_ingest_timeout_ms: env::var("PORQUE_GRAPHITI_INGEST_TIMEOUT_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(15_000),
            typesafe_api_key,
            typesafe_base_url,
            jev_model,
        })
    }
}

fn env_truthy(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(v) => matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"),
        Err(_) => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_database_url_is_actionable() {
        let err = PorqueConfig::from_env().unwrap_err();
        assert!(matches!(err, ConfigError::MissingDatabaseUrl(..)));
    }
}
