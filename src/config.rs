//! Validated configuration from environment variables.

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;

use secrecy::SecretString;
use thiserror::Error;

pub const ENV_DATABASE_URL: &str = "PORQUE_DATABASE_URL";
pub const ENV_DATABASE_URL_ALT: &str = "DATABASE_URL";

/// Local compose database. Harn uses this when Mancer starts it with a clean environment.
pub(crate) const LOCAL_DATABASE_URL: &str = "postgres://postgres:postgres@127.0.0.1:5432/porque";

fn resolve_database_url(
    primary: Option<&str>,
    alternate: Option<&str>,
    fallback: Option<&str>,
) -> Result<String, ConfigError> {
    [primary, alternate, fallback]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or(ConfigError::MissingDatabaseUrl(
            ENV_DATABASE_URL,
            ENV_DATABASE_URL_ALT,
        ))
}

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
    /// SuperGlue gateway base URL. System One uses it when no TypeSafe key is set.
    pub gateway_url: Option<String>,
    /// SuperGlue gateway bearer. System One uses it when no TypeSafe key is set.
    pub gateway_key: Option<String>,
    /// Empty means System One is off. Default `typesafe:jev-latest` when a TypeSafe key exists.
    pub system_one_model: String,
    /// Optional bearer token required on all HTTP routes except `GET /health`.
    pub api_token: Option<SecretString>,
    /// Optional PEM certificate chain path for `porqued` TLS.
    pub tls_cert_path: Option<PathBuf>,
    /// Optional PEM private key path for `porqued` TLS.
    pub tls_key_path: Option<PathBuf>,
}

/// Non-sensitive behavior and model choices supplied by an external turn owner.
#[derive(Debug, Clone)]
pub struct ExternalAgentOverrides {
    pub consolidation_enabled: bool,
    pub graphiti_ingest_enabled: bool,
    pub graphiti_max_facts: usize,
    pub graphiti_read_timeout_ms: u64,
    pub graphiti_ingest_timeout_ms: u64,
    pub openai_model: String,
    pub embedding_model: String,
    pub embedder_kind: String,
    pub system_one_model: String,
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
        Self::from_env_with_turns(None, None)
    }

    /// Load configuration for a host that owns the model loop.
    ///
    /// This mode disables Porque's internal turn completer and does not require
    /// `OPENAI_API_KEY`.
    pub fn from_env_for_external_agent() -> Result<Self, ConfigError> {
        Self::from_env_with_turns(Some(false), Some(LOCAL_DATABASE_URL))
    }

    /// Load connection and authentication values from the environment, then apply host settings.
    pub fn from_env_for_external_agent_with(
        overrides: ExternalAgentOverrides,
    ) -> Result<Self, ConfigError> {
        let mut config = Self::from_env_for_external_agent()?;
        config.apply_external_agent_overrides(overrides)?;
        Ok(config)
    }

    /// Apply local stack URLs when the matching environment variables are unset.
    #[cfg(feature = "local-docker")]
    pub fn apply_local_stack(&mut self, stack: &crate::local_stack::StackReport) {
        if let Some(url) = stack.database_url.as_deref() {
            if env_unset(ENV_DATABASE_URL) && env_unset(ENV_DATABASE_URL_ALT) {
                self.database_url = url.to_string();
            }
        }
        if let Some(url) = stack.redis_url.as_deref() {
            if env_unset("REDIS_URL") && env_unset("PORQUE_REDIS_URL") {
                self.redis_url = Some(url.to_string());
            }
        }
        if let Some(url) = stack.qdrant_url.as_deref() {
            if env_unset("QDRANT_URL") {
                self.qdrant_url = Some(url.to_string());
            }
        }
        if let Some(url) = stack.graphiti_url.as_deref() {
            if env_unset("PORQUE_GRAPHITI_URL") {
                let ingest_unset = env::var("PORQUE_GRAPHITI_INGEST_ENABLED").is_err();
                self.graphiti_url = Some(url.to_string());
                if ingest_unset {
                    self.graphiti_ingest_enabled = true;
                }
            }
        }
    }

    fn apply_external_agent_overrides(
        &mut self,
        overrides: ExternalAgentOverrides,
    ) -> Result<(), ConfigError> {
        validate_bounded("PORQUE_OPENAI_MODEL", &overrides.openai_model, false, 256)?;
        validate_bounded(
            "PORQUE_EMBEDDING_MODEL",
            &overrides.embedding_model,
            false,
            256,
        )?;
        validate_bounded(
            "PORQUE_SYSTEM_ONE_MODEL",
            &overrides.system_one_model,
            true,
            256,
        )?;
        if !matches!(overrides.embedder_kind.as_str(), "lexical" | "openai") {
            return Err(ConfigError::Invalid {
                name: "PORQUE_EMBEDDER",
                detail: "expected lexical or openai".to_string(),
            });
        }
        if !(1..=1000).contains(&overrides.graphiti_max_facts) {
            return Err(ConfigError::Invalid {
                name: "PORQUE_GRAPHITI_MAX_FACTS",
                detail: "expected 1 through 1000".to_string(),
            });
        }
        if !(100..=120_000).contains(&overrides.graphiti_read_timeout_ms) {
            return Err(ConfigError::Invalid {
                name: "PORQUE_GRAPHITI_TIMEOUT_MS",
                detail: "expected 100 through 120000".to_string(),
            });
        }
        if !(100..=300_000).contains(&overrides.graphiti_ingest_timeout_ms) {
            return Err(ConfigError::Invalid {
                name: "PORQUE_GRAPHITI_INGEST_TIMEOUT_MS",
                detail: "expected 100 through 300000".to_string(),
            });
        }

        self.turns_enabled = false;
        self.consolidation_enabled = overrides.consolidation_enabled;
        self.graphiti_ingest_enabled = overrides.graphiti_ingest_enabled;
        self.graphiti_max_facts = overrides.graphiti_max_facts;
        self.graphiti_read_timeout_ms = overrides.graphiti_read_timeout_ms;
        self.graphiti_ingest_timeout_ms = overrides.graphiti_ingest_timeout_ms;
        self.openai_model = overrides.openai_model;
        self.embedding_model = overrides.embedding_model;
        self.embedder_kind = overrides.embedder_kind;
        self.system_one_model = overrides.system_one_model;
        Ok(())
    }

    fn from_env_with_turns(
        turns_enabled: Option<bool>,
        database_fallback: Option<&str>,
    ) -> Result<Self, ConfigError> {
        let database_url = resolve_database_url(
            env::var(ENV_DATABASE_URL).ok().as_deref(),
            env::var(ENV_DATABASE_URL_ALT).ok().as_deref(),
            database_fallback,
        )?;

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
        let gateway_url = env::var("SUPERGLUE_GATEWAY_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let gateway_key = env::var("SUPERGLUE_GATEWAY_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let typesafe_base_url = env::var("TYPESAFE_BASE_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let system_one_model = env::var("PORQUE_SYSTEM_ONE_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "typesafe:jev-latest".into());

        let api_token = env::var("PORQUE_API_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(SecretString::from);

        let tls_cert_path = env::var("PORQUE_TLS_CERT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let tls_key_path = env::var("PORQUE_TLS_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        if tls_cert_path.is_some() != tls_key_path.is_some() {
            return Err(ConfigError::Invalid {
                name: "PORQUE_TLS_CERT",
                detail: "PORQUE_TLS_CERT and PORQUE_TLS_KEY must both be set".to_string(),
            });
        }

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
            gateway_url,
            gateway_key,
            system_one_model,
            api_token,
            tls_cert_path,
            tls_key_path,
        })
    }

    /// Require `PORQUE_API_TOKEN` whenever `bind_addr` is not a loopback address.
    pub fn ensure_public_bind_has_token(&self) -> Result<(), ConfigError> {
        let addr: SocketAddr = self
            .bind_addr
            .trim()
            .parse()
            .map_err(|_| ConfigError::Invalid {
                name: "PORQUE_BIND_ADDR",
                detail: "expected a socket address".to_string(),
            })?;
        if addr.ip().is_loopback() || self.api_token.is_some() {
            Ok(())
        } else {
            Err(ConfigError::Invalid {
                name: "PORQUE_API_TOKEN",
                detail: "PORQUE_API_TOKEN is required when binding a non-loopback address"
                    .to_string(),
            })
        }
    }
}

fn validate_bounded(
    name: &'static str,
    value: &str,
    allow_empty: bool,
    max_bytes: usize,
) -> Result<(), ConfigError> {
    if value.len() > max_bytes
        || (!allow_empty && value.is_empty())
        || value.chars().any(char::is_control)
    {
        return Err(ConfigError::Invalid {
            name,
            detail: "value is invalid".to_string(),
        });
    }
    Ok(())
}

fn env_truthy(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(v) => matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"),
        Err(_) => default,
    }
}

#[cfg(feature = "local-docker")]
fn env_unset(name: &str) -> bool {
    env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "local-docker")]
    #[test]
    fn local_stack_urls_fill_unset_connections() {
        use crate::local_stack::{ServiceState, StackReport};

        let stack = StackReport {
            postgres: ServiceState::Ready,
            redis: ServiceState::Ready,
            qdrant: ServiceState::Ready,
            graphiti: ServiceState::Ready,
            database_url: Some(LOCAL_DATABASE_URL.to_string()),
            redis_url: Some(crate::local_stack::LOCAL_REDIS_URL.to_string()),
            qdrant_url: Some(crate::local_stack::LOCAL_QDRANT_URL.to_string()),
            graphiti_url: Some(crate::local_stack::LOCAL_GRAPHITI_URL.to_string()),
        };
        let mut config = PorqueConfig {
            database_url: "postgres://already".to_string(),
            redis_url: None,
            qdrant_url: None,
            qdrant_collection: "memory".to_string(),
            qdrant_dims: 1536,
            openai_api_key: None,
            openai_base_url: "https://example.invalid".to_string(),
            openai_model: "m".to_string(),
            embedding_model: "e".to_string(),
            embedder_kind: "lexical".to_string(),
            bind_addr: "127.0.0.1:8080".to_string(),
            turns_enabled: false,
            consolidation_enabled: false,
            clickhouse_url: None,
            admin_enabled: false,
            graphiti_url: None,
            graphiti_max_facts: 10,
            graphiti_ingest_enabled: false,
            graphiti_read_timeout_ms: 5000,
            graphiti_ingest_timeout_ms: 15_000,
            typesafe_api_key: None,
            typesafe_base_url: None,
            gateway_url: None,
            gateway_key: None,
            system_one_model: String::new(),
            api_token: None,
            tls_cert_path: None,
            tls_key_path: None,
        };
        config.apply_local_stack(&stack);
        if env_unset(ENV_DATABASE_URL) && env_unset(ENV_DATABASE_URL_ALT) {
            assert_eq!(config.database_url, LOCAL_DATABASE_URL);
        } else {
            assert_eq!(config.database_url, "postgres://already");
        }
        if env_unset("REDIS_URL") && env_unset("PORQUE_REDIS_URL") {
            assert_eq!(
                config.redis_url.as_deref(),
                Some(crate::local_stack::LOCAL_REDIS_URL)
            );
        }
        if env_unset("QDRANT_URL") {
            assert_eq!(
                config.qdrant_url.as_deref(),
                Some(crate::local_stack::LOCAL_QDRANT_URL)
            );
        }
        if env_unset("PORQUE_GRAPHITI_URL") {
            assert_eq!(
                config.graphiti_url.as_deref(),
                Some(crate::local_stack::LOCAL_GRAPHITI_URL)
            );
        }
    }

    #[test]
    fn missing_database_url_is_actionable() {
        let err = PorqueConfig::from_env().unwrap_err();
        assert!(matches!(err, ConfigError::MissingDatabaseUrl(..)));
    }

    #[test]
    fn external_agent_uses_the_local_database_when_unset() {
        assert_eq!(
            resolve_database_url(None, None, Some(LOCAL_DATABASE_URL)).expect("url"),
            LOCAL_DATABASE_URL
        );
        assert_eq!(
            resolve_database_url(Some("postgres://file"), None, Some(LOCAL_DATABASE_URL))
                .expect("url"),
            "postgres://file"
        );
        assert!(resolve_database_url(None, Some("  "), None).is_err());
    }

    #[test]
    fn external_overrides_change_behavior_but_not_connections_or_authentication() {
        let mut config = PorqueConfig {
            database_url: "postgres://local".to_string(),
            redis_url: Some("redis://local".to_string()),
            qdrant_url: Some("http://local".to_string()),
            qdrant_collection: "memory".to_string(),
            qdrant_dims: 1536,
            openai_api_key: Some("not-a-real-key".to_string()),
            openai_base_url: "https://example.invalid".to_string(),
            openai_model: "old-model".to_string(),
            embedding_model: "old-embedding".to_string(),
            embedder_kind: "lexical".to_string(),
            bind_addr: "127.0.0.1:8080".to_string(),
            turns_enabled: true,
            consolidation_enabled: false,
            clickhouse_url: None,
            admin_enabled: false,
            graphiti_url: Some("http://graphiti".to_string()),
            graphiti_max_facts: 10,
            graphiti_ingest_enabled: false,
            graphiti_read_timeout_ms: 5000,
            graphiti_ingest_timeout_ms: 15_000,
            typesafe_api_key: Some("not-a-real-key".to_string()),
            typesafe_base_url: Some("https://typesafe.invalid".to_string()),
            gateway_url: None,
            gateway_key: None,
            system_one_model: "old-system-one".to_string(),
            api_token: None,
            tls_cert_path: None,
            tls_key_path: None,
        };
        let result = config.apply_external_agent_overrides(ExternalAgentOverrides {
            consolidation_enabled: true,
            graphiti_ingest_enabled: true,
            graphiti_max_facts: 20,
            graphiti_read_timeout_ms: 7000,
            graphiti_ingest_timeout_ms: 17_000,
            openai_model: "new-model".to_string(),
            embedding_model: "new-embedding".to_string(),
            embedder_kind: "openai".to_string(),
            system_one_model: "new-system-one".to_string(),
        });

        assert!(result.is_ok());
        assert_eq!(config.database_url, "postgres://local");
        assert_eq!(config.redis_url.as_deref(), Some("redis://local"));
        assert_eq!(config.qdrant_url.as_deref(), Some("http://local"));
        assert_eq!(config.openai_api_key.as_deref(), Some("not-a-real-key"));
        assert_eq!(config.typesafe_api_key.as_deref(), Some("not-a-real-key"));
        assert!(!config.turns_enabled);
        assert!(config.consolidation_enabled);
        assert!(config.graphiti_ingest_enabled);
        assert_eq!(config.graphiti_max_facts, 20);
        assert_eq!(config.openai_model, "new-model");
        assert_eq!(config.embedding_model, "new-embedding");
        assert_eq!(config.embedder_kind, "openai");
        assert_eq!(config.system_one_model, "new-system-one");
    }

    #[test]
    fn non_loopback_bind_requires_api_token() {
        let mut config = PorqueConfig {
            database_url: "postgres://local".to_string(),
            redis_url: None,
            qdrant_url: None,
            qdrant_collection: "memory".to_string(),
            qdrant_dims: 1536,
            openai_api_key: None,
            openai_base_url: "https://example.invalid".to_string(),
            openai_model: "m".to_string(),
            embedding_model: "e".to_string(),
            embedder_kind: "lexical".to_string(),
            bind_addr: "0.0.0.0:8080".to_string(),
            turns_enabled: false,
            consolidation_enabled: false,
            clickhouse_url: None,
            admin_enabled: false,
            graphiti_url: None,
            graphiti_max_facts: 10,
            graphiti_ingest_enabled: false,
            graphiti_read_timeout_ms: 5000,
            graphiti_ingest_timeout_ms: 15_000,
            typesafe_api_key: None,
            typesafe_base_url: None,
            gateway_url: None,
            gateway_key: None,
            system_one_model: String::new(),
            api_token: None,
            tls_cert_path: None,
            tls_key_path: None,
        };
        assert!(config.ensure_public_bind_has_token().is_err());

        config.api_token = Some(SecretString::from("test-token"));
        assert!(config.ensure_public_bind_has_token().is_ok());

        config.api_token = None;
        config.bind_addr = "127.0.0.1:8080".to_string();
        assert!(config.ensure_public_bind_has_token().is_ok());
    }
}
