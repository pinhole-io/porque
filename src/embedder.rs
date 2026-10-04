//! Pluggable embeddings for [`crate::memory::RetrievalQuery::query_vector`].

use std::sync::Arc;

use async_trait::async_trait;
#[cfg(feature = "server")]
use superglue::embeddings::{EmbeddingInput, EmbeddingRequest};
#[cfg(feature = "server")]
use superglue::http::{ClientConfig, HttpClient};
#[cfg(feature = "server")]
use superglue::providers::{ProviderCredentials, ProviderId};

use crate::PorqueMemoryError;

#[async_trait]
pub trait PorqueEmbedder: Send + Sync {
    fn vector_dimensions(&self) -> usize;

    async fn embed(&self, source_text_for_model: &str) -> Result<Vec<f32>, PorqueMemoryError>;
}

/// Dense zero vector sized for [`NoopVectorIndex`](crate::storage::NoopVectorIndex).
pub struct LexicalNoopEmbedder {
    dims: usize,
}

impl LexicalNoopEmbedder {
    #[must_use]
    pub fn new(dims: usize) -> Self {
        Self { dims: dims.max(1) }
    }
}

#[async_trait]
impl PorqueEmbedder for LexicalNoopEmbedder {
    fn vector_dimensions(&self) -> usize {
        self.dims
    }

    async fn embed(&self, _source_text_for_model: &str) -> Result<Vec<f32>, PorqueMemoryError> {
        Ok(vec![0.0_f32; self.dims])
    }
}

/// Superglue-backed OpenAI-compatible embeddings client.
#[cfg(feature = "server")]
pub struct OpenAiPorqueEmbedder {
    dims: usize,
    model_id: String,
    http: HttpClient,
    credentials: ProviderCredentials,
}

#[cfg(feature = "server")]
impl OpenAiPorqueEmbedder {
    pub fn new(
        base_url: &str,
        api_key: &str,
        model_id: &str,
        dimensions: usize,
    ) -> Result<Self, PorqueMemoryError> {
        let model_id = model_id.trim();
        if model_id
            .split_once(':')
            .is_some_and(|(_, model)| model.starts_with("embedding:"))
        {
            return Err(PorqueMemoryError::InvalidState(
                "embedding model must use provider:model format".to_string(),
            ));
        }
        let http = HttpClient::new(ClientConfig {
            timeout: std::time::Duration::from_secs(120),
            ..ClientConfig::default()
        })
        .map_err(|error| {
            PorqueMemoryError::InvalidState(format!("embedder HTTP client: {error}"))
        })?;
        let mut credentials = ProviderCredentials::new();
        credentials.insert_key(ProviderId::OpenAi, api_key.trim());
        credentials.insert_base_url(ProviderId::OpenAi, base_url.trim_end_matches('/'));
        Ok(Self {
            dims: dimensions.max(1),
            model_id: model_id.to_string(),
            http,
            credentials,
        })
    }
}

#[cfg(feature = "server")]
#[async_trait]
impl PorqueEmbedder for OpenAiPorqueEmbedder {
    fn vector_dimensions(&self) -> usize {
        self.dims
    }

    async fn embed(&self, source_text_for_model: &str) -> Result<Vec<f32>, PorqueMemoryError> {
        let trimmed = source_text_for_model.trim();
        if trimmed.is_empty() {
            return Ok(vec![0.0_f32; self.dims]);
        }

        let outcome = superglue::embeddings::embed(
            &self.http,
            &self.credentials,
            EmbeddingRequest {
                model: self.model_id.clone(),
                input: EmbeddingInput::Text(trimmed.to_string()),
                dimensions: Some(self.dims),
            },
        )
        .await
        .map_err(|error| PorqueMemoryError::InvalidState(format!("embeddings API: {error}")))?;
        let vector = outcome
            .embeddings
            .first()
            .map(|embedding| embedding.vector.clone())
            .ok_or_else(|| {
                PorqueMemoryError::InvalidState("embeddings missing data[].embedding".into())
            })?;
        if vector.len() != self.dims {
            return Err(PorqueMemoryError::InvalidState(format!(
                "embedding dimensions do not match index: expected {}, got {}",
                self.dims,
                vector.len()
            )));
        }
        Ok(vector)
    }
}

/// Build embedder from config fields.
pub fn build_embedder(
    kind: &str,
    dimensions: usize,
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Arc<dyn PorqueEmbedder + Send + Sync> {
    let dims = dimensions.max(1);
    match kind.trim().to_ascii_lowercase().as_str() {
        #[cfg(feature = "server")]
        "openai" => {
            if let Some(key) = api_key.filter(|k| !k.is_empty()) {
                match OpenAiPorqueEmbedder::new(base_url, key, model_id, dims) {
                    Ok(e) => return Arc::new(e),
                    Err(e) => {
                        tracing::warn!(error = %e, "OpenAI embedder init failed; using lexical");
                    }
                }
            } else {
                tracing::warn!("PORQUE_EMBEDDER=openai but OPENAI_API_KEY missing; using lexical");
            }
            Arc::new(LexicalNoopEmbedder::new(dims))
        }
        #[cfg(not(feature = "server"))]
        "openai" => {
            let _ = (base_url, api_key, model_id);
            tracing::warn!(
                "PORQUE_EMBEDDER=openai requires porque `server` feature; using lexical"
            );
            Arc::new(LexicalNoopEmbedder::new(dims))
        }
        _ => Arc::new(LexicalNoopEmbedder::new(dims)),
    }
}

#[cfg(all(test, feature = "server"))]
mod tests {
    use super::{OpenAiPorqueEmbedder, PorqueEmbedder};
    use serde_json::json;
    use wiremock::matchers::{body_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn embedder(server: &MockServer, model: &str, dimensions: usize) -> OpenAiPorqueEmbedder {
        match OpenAiPorqueEmbedder::new(&server.uri(), "not-a-real-key", model, dimensions) {
            Ok(embedder) => embedder,
            Err(error) => panic!("build embedder: {error}"),
        }
    }

    #[test]
    fn tagged_model_id_is_rejected() {
        let error = match OpenAiPorqueEmbedder::new(
            "https://example.invalid",
            "not-a-real-key",
            "openai:embedding:text-embedding-3-small",
            2,
        ) {
            Ok(_) => panic!("tagged embedding model must be rejected"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("provider:model format"));
    }

    #[tokio::test]
    async fn standard_model_id_is_sent_to_a_gateway() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .and(body_json(json!({
                "model": "openai:text-embedding-3-small",
                "input": "hello",
                "dimensions": 2
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                "model": "text-embedding-3-small"
            })))
            .mount(&server)
            .await;
        let embedder = embedder(&server, "openai:text-embedding-3-small", 2);

        let vector = match embedder.embed("hello").await {
            Ok(vector) => vector,
            Err(error) => panic!("embed: {error}"),
        };

        assert_eq!(vector, vec![0.1, 0.2]);
    }

    #[tokio::test]
    async fn dimension_mismatch_is_rejected() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"index": 0, "embedding": [0.1]}],
                "model": "text-embedding-3-small"
            })))
            .mount(&server)
            .await;
        let embedder = embedder(&server, "text-embedding-3-small", 2);

        let error = match embedder.embed("hello").await {
            Ok(_) => panic!("dimension mismatch must fail"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("expected 2, got 1"));
    }

    #[tokio::test]
    async fn empty_input_returns_a_zero_vector_without_http() {
        let server = MockServer::start().await;
        let embedder = embedder(&server, "text-embedding-3-small", 2);

        let vector = match embedder.embed("  \n ").await {
            Ok(vector) => vector,
            Err(error) => panic!("embed empty input: {error}"),
        };

        assert_eq!(vector, vec![0.0, 0.0]);
        let requests = match server.received_requests().await {
            Some(requests) => requests,
            None => panic!("read received requests"),
        };
        assert!(requests.is_empty());
    }
}
