//! TypeSafe System One client for Porque judgments.

use std::time::Duration;

use superglue::http::{ClientConfig, HttpClient};
use superglue::providers::{parse_model_ref, ProviderCredentials, ProviderId, RateLimitRegistry};
use superglue::systemone::{system_one, SystemOneRequest, SystemOneResponse};

use crate::config::PorqueConfig;

/// Choice answers below this confidence use the heuristic fallback.
pub const CHOICE_MIN_CONFIDENCE: f64 = 0.6;
/// Noul at or above this is a confident yes.
pub const NOUL_YES: f64 = 0.5;
/// Wall-clock budget for one Jev call on the turn path.
pub const JEV_TIMEOUT: Duration = Duration::from_millis(400);

const STATE_SNIPPET_CHARS: usize = 240;

/// Shared System One wrapper. Missing key or a non-Jev model yields `None`.
#[derive(Clone)]
pub struct JevClient {
    http: HttpClient,
    credentials: ProviderCredentials,
    model: String,
    timeout: Duration,
}

impl JevClient {
    /// Build a client from validated config. Returns `None` when Jev is off.
    #[must_use]
    pub fn from_config(config: &PorqueConfig) -> Option<Self> {
        let key = config.typesafe_api_key.as_deref()?.trim();
        if key.is_empty() {
            return None;
        }
        if config.jev_model.trim().is_empty() {
            return None;
        }
        if !parse_model_ref(&config.jev_model)
            .provider
            .uses_system_one()
        {
            return None;
        }
        let mut credentials = ProviderCredentials::new();
        credentials.insert_key(ProviderId::TypeSafe, key);
        if let Some(url) = config.typesafe_base_url.as_deref() {
            if !url.trim().is_empty() {
                credentials.insert_base_url(ProviderId::TypeSafe, url.trim());
            }
        }
        Self::from_parts(credentials, config.jev_model.clone())
    }

    /// Build a client from already-resolved credentials.
    #[must_use]
    pub fn from_parts(credentials: ProviderCredentials, model: impl Into<String>) -> Option<Self> {
        let model = model.into();
        if !parse_model_ref(&model).provider.uses_system_one() {
            return None;
        }
        if credentials.key_for(ProviderId::TypeSafe).is_err() {
            return None;
        }
        let http = HttpClient::new(ClientConfig {
            rate_limit_registry: Some(RateLimitRegistry::shared()),
            ..ClientConfig::default()
        })
        .ok()?;
        Some(Self {
            http,
            credentials,
            model,
            timeout: JEV_TIMEOUT,
        })
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_http(mut self, http: HttpClient) -> Self {
        self.http = http;
        self
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Evaluate `request` with the configured timeout. `None` on error or timeout.
    pub async fn evaluate(&self, request: SystemOneRequest) -> Option<SystemOneResponse> {
        let questions = request.questions.len();
        tracing::info!(
            model = %self.model,
            questions,
            "porque jev started"
        );
        let work = system_one(&self.http, &self.credentials, request);
        match tokio::time::timeout(self.timeout, work).await {
            Ok(Ok(response)) => {
                tracing::info!(
                    model = %response.model,
                    answers = response.answers.len(),
                    "porque jev finished"
                );
                Some(response)
            }
            Ok(Err(err)) => {
                tracing::warn!(error = %err, "porque jev failed");
                None
            }
            Err(_) => {
                tracing::warn!("porque jev timed out");
                None
            }
        }
    }
}

/// Truncate untrusted text before it becomes System One state.
#[must_use]
pub fn clip_state(text: &str, max: usize) -> String {
    let max = if max == 0 { STATE_SNIPPET_CHARS } else { max };
    let mut out = String::new();
    for (i, ch) in text.chars().enumerate() {
        if i >= max {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
pub fn test_client_for(base_url: &str) -> JevClient {
    use superglue::http::RetryPolicy;

    let mut credentials = ProviderCredentials::new();
    credentials.insert_key(ProviderId::TypeSafe, "ts-test");
    credentials.insert_base_url(ProviderId::TypeSafe, base_url);
    let http = HttpClient::new(ClientConfig {
        retry: RetryPolicy {
            max_retries: 0,
            ..RetryPolicy::default()
        },
        ..ClientConfig::default()
    })
    .expect("http");
    JevClient::from_parts(credentials, "typesafe:jev-latest")
        .expect("jev client")
        .with_http(http)
        .with_timeout(Duration::from_millis(200))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_config_requires_typesafe_key_and_model() {
        let mut config = empty_config();
        config.jev_model = "typesafe:jev-latest".into();
        assert!(JevClient::from_config(&config).is_none());

        config.typesafe_api_key = Some("ts-test".into());
        assert!(JevClient::from_config(&config).is_some());

        config.jev_model = "openai:gpt-4o-mini".into();
        assert!(JevClient::from_config(&config).is_none());
    }

    #[test]
    fn from_config_shares_typesafe_rate_limit() {
        use std::sync::Arc;

        let mut config = empty_config();
        config.jev_model = "typesafe:jev-latest".into();
        config.typesafe_api_key = Some("ts-test".into());
        let client = JevClient::from_config(&config).expect("jev");
        let registry = client
            .http
            .config
            .rate_limit_registry
            .as_ref()
            .expect("registry");
        assert!(Arc::ptr_eq(registry, &RateLimitRegistry::shared()));
    }

    #[test]
    fn clip_state_adds_ellipsis() {
        assert_eq!(clip_state("abcd", 3), "abc…");
        assert_eq!(clip_state("ab", 3), "ab");
    }

    fn empty_config() -> PorqueConfig {
        PorqueConfig {
            database_url: "postgres://localhost/porque".into(),
            redis_url: None,
            qdrant_url: None,
            qdrant_collection: "porque_mem".into(),
            qdrant_dims: 8,
            openai_api_key: None,
            openai_base_url: "https://api.openai.com".into(),
            openai_model: "gpt-4o-mini".into(),
            embedding_model: "text-embedding-3-small".into(),
            embedder_kind: "lexical".into(),
            bind_addr: "127.0.0.1:0".into(),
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
            jev_model: String::new(),
        }
    }
}
