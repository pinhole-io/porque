//! Validated configuration from environment variables.

use std::env;

use thiserror::Error;

pub const ENV_DATABASE_URL: &str = "JARVIS_DATABASE_URL";
pub const ENV_DATABASE_URL_ALT: &str = "DATABASE_URL";

#[derive(Debug, Clone)]
pub struct JarvisConfig {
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

impl JarvisConfig {
    pub fn from_env() -> Result<Self, ConfigError> {
        let database_url = env::var(ENV_DATABASE_URL)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| env::var(ENV_DATABASE_URL_ALT).ok())
            .filter(|s| !s.trim().is_empty())
            .ok_or(ConfigError::MissingDatabaseUrl(
                ENV_DATABASE_URL,
                ENV_DATABASE_URL_ALT,
            ))?;

        let turns_enabled = env_truthy("JARVIS_TURNS_ENABLED", true);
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

        let graphiti_url = env::var("JARVIS_GRAPHITI_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());

        Ok(Self {
            database_url,
            redis_url: env::var("REDIS_URL")
                .ok()
                .or_else(|| env::var("JARVIS_REDIS_URL").ok())
                .filter(|s| !s.trim().is_empty()),
            qdrant_url: env::var("QDRANT_URL").ok().filter(|s| !s.trim().is_empty()),
            qdrant_collection: env::var("QDRANT_COLLECTION")
                .unwrap_or_else(|_| "jarvis_mem".into()),
            qdrant_dims,
            openai_api_key,
            openai_base_url: env::var("OPENAI_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com".into())
                .trim_end_matches('/')
                .to_string(),
            openai_model: env::var("JARVIS_OPENAI_MODEL")
                .or_else(|_| env::var("OPENAI_MODEL"))
                .unwrap_or_else(|_| "gpt-4o-mini".into()),
            embedding_model: env::var("JARVIS_EMBEDDING_MODEL")
                .unwrap_or_else(|_| "text-embedding-3-small".into()),
            embedder_kind: env::var("JARVIS_EMBEDDER").unwrap_or_else(|_| "lexical".into()),
            bind_addr: env::var("JARVIS_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into()),
            turns_enabled,
            consolidation_enabled: env_truthy("JARVIS_CONSOLIDATION_ENABLED", false),
            clickhouse_url: env::var("CLICKHOUSE_URL")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            admin_enabled: env_truthy("JARVIS_ADMIN_ENABLED", false),
            graphiti_url: graphiti_url.clone(),
            graphiti_max_facts: env::var("JARVIS_GRAPHITI_MAX_FACTS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
            graphiti_ingest_enabled: match env::var("JARVIS_GRAPHITI_INGEST_ENABLED") {
                Ok(_) => env_truthy("JARVIS_GRAPHITI_INGEST_ENABLED", true),
                Err(_) => graphiti_url.is_some(),
            },
            graphiti_read_timeout_ms: env::var("JARVIS_GRAPHITI_TIMEOUT_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(5000),
            graphiti_ingest_timeout_ms: env::var("JARVIS_GRAPHITI_INGEST_TIMEOUT_MS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(15_000),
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
        let err = JarvisConfig::from_env().unwrap_err();
        assert!(matches!(err, ConfigError::MissingDatabaseUrl(..)));
    }
}
