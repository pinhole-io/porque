//! Pluggable embeddings for [`crate::memory::RetrievalQuery::query_vector`].

use std::sync::Arc;

use async_trait::async_trait;
#[cfg(feature = "server")]
use serde::Deserialize;

use crate::JarvisMemoryError;

#[async_trait]
pub trait JarvisEmbedder: Send + Sync {
    fn vector_dimensions(&self) -> usize;

    async fn embed(&self, source_text_for_model: &str) -> Result<Vec<f32>, JarvisMemoryError>;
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
impl JarvisEmbedder for LexicalNoopEmbedder {
    fn vector_dimensions(&self) -> usize {
        self.dims
    }

    async fn embed(&self, _source_text_for_model: &str) -> Result<Vec<f32>, JarvisMemoryError> {
        Ok(vec![0.0_f32; self.dims])
    }
}

#[cfg(feature = "server")]
#[derive(Debug, Deserialize)]
struct EmbeddingsEnvelope {
    data: Vec<EmbeddingRow>,
}

#[cfg(feature = "server")]
#[derive(Debug, Deserialize)]
struct EmbeddingRow {
    embedding: Vec<f32>,
}

/// OpenAI-compatible embeddings HTTP client.
#[cfg(feature = "server")]
pub struct OpenAiJarvisEmbedder {
    dims: usize,
    model_id: String,
    http: reqwest::Client,
    endpoint: String,
    api_key: String,
}

#[cfg(feature = "server")]
impl OpenAiJarvisEmbedder {
    pub fn new(
        base_url: &str,
        api_key: &str,
        model_id: &str,
        dimensions: usize,
    ) -> Result<Self, JarvisMemoryError> {
        let endpoint = format!("{}/v1/embeddings", base_url.trim_end_matches('/'));
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .map_err(|e| JarvisMemoryError::InvalidState(format!("embedder HTTP client: {e}")))?;
        Ok(Self {
            dims: dimensions.max(1),
            model_id: model_id.trim().to_string(),
            http,
            endpoint,
            api_key: api_key.trim().to_string(),
        })
    }
}

#[cfg(feature = "server")]
#[async_trait]
impl JarvisEmbedder for OpenAiJarvisEmbedder {
    fn vector_dimensions(&self) -> usize {
        self.dims
    }

    async fn embed(&self, source_text_for_model: &str) -> Result<Vec<f32>, JarvisMemoryError> {
        let trimmed = source_text_for_model.trim();
        if trimmed.is_empty() {
            return Ok(vec![0.0_f32; self.dims]);
        }

        let body = serde_json::json!({
            "model": self.model_id,
            "input": trimmed,
            "dimensions": self.dims,
        });

        let res = self
            .http
            .post(&self.endpoint)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| JarvisMemoryError::InvalidState(format!("embeddings HTTP: {e}")))?;

        if !res.status().is_success() {
            let status = res.status();
            let err_body = res.text().await.unwrap_or_else(|_| "(no body)".into());
            return Err(JarvisMemoryError::InvalidState(format!(
                "embeddings API {status}: {err_body}"
            )));
        }

        let parsed: EmbeddingsEnvelope = res
            .json()
            .await
            .map_err(|e| JarvisMemoryError::InvalidState(format!("embeddings decode: {e}")))?;

        let mut v = parsed
            .data
            .first()
            .map(|row| row.embedding.clone())
            .ok_or_else(|| {
                JarvisMemoryError::InvalidState("embeddings missing data[].embedding".into())
            })?;

        match v.len().cmp(&self.dims) {
            std::cmp::Ordering::Equal => Ok(v),
            std::cmp::Ordering::Greater => {
                v.truncate(self.dims);
                Ok(v)
            }
            std::cmp::Ordering::Less => {
                v.resize(self.dims, 0.0);
                Ok(v)
            }
        }
    }
}

/// Build embedder from config fields.
pub fn build_embedder(
    kind: &str,
    dimensions: usize,
    base_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Arc<dyn JarvisEmbedder + Send + Sync> {
    let dims = dimensions.max(1);
    match kind.trim().to_ascii_lowercase().as_str() {
        #[cfg(feature = "server")]
        "openai" => {
            if let Some(key) = api_key.filter(|k| !k.is_empty()) {
                match OpenAiJarvisEmbedder::new(base_url, key, model_id, dims) {
                    Ok(e) => return Arc::new(e),
                    Err(e) => {
                        tracing::warn!(error = %e, "OpenAI embedder init failed; using lexical");
                    }
                }
            } else {
                tracing::warn!("JARVIS_EMBEDDER=openai but OPENAI_API_KEY missing; using lexical");
            }
            Arc::new(LexicalNoopEmbedder::new(dims))
        }
        #[cfg(not(feature = "server"))]
        "openai" => {
            let _ = (base_url, api_key, model_id);
            tracing::warn!("JARVIS_EMBEDDER=openai requires jarvis `server` feature; using lexical");
            Arc::new(LexicalNoopEmbedder::new(dims))
        }
        _ => Arc::new(LexicalNoopEmbedder::new(dims)),
    }
}
