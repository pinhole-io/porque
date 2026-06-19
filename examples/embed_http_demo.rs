//! Embed the Jarvis axum router inside a host application.
//!
//! Jarvis routes (`/health`, `/v1/sessions`, …) are merged with a custom `/` route.
//!
//! ```text
//! export JARVIS_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
//! export JARVIS_BIND_ADDR=127.0.0.1:8090
//! export JARVIS_TURNS_ENABLED=0
//! cargo run --example embed_http_demo
//! ```
//!
//! Then: `curl -s http://127.0.0.1:8090/` and `curl -s http://127.0.0.1:8090/health`

use std::sync::Arc;

use axum::{routing::get, Json, Router};
use jarvis::config::JarvisConfig;
use jarvis::transport::http;
use jarvis::AppState;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("jarvis=info".parse()?),
        )
        .init();

    let config = JarvisConfig::from_env()?;
    let bind = config.bind_addr.clone();
    let state = Arc::new(AppState::build(config).await?);

    let host = Router::new().route(
        "/",
        get(|| async {
            Json(json!({
                "service": "host-app",
                "jarvis": "routes mounted at /health, /ready, /v1/*"
            }))
        }),
    );

    let app = host.merge(http::router(state));

    tracing::info!(%bind, "embed_http_demo listening");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
