//! Porque HTTP service entrypoint.

use std::sync::Arc;

use porque::app::AppState;
use porque::config::PorqueConfig;
use porque::transport::http;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("porque=info".parse()?))
        .init();

    let config = PorqueConfig::from_env()?;
    let bind = config.bind_addr.clone();
    let state = Arc::new(AppState::build(config).await?);
    let app = http::router(state);

    tracing::info!(%bind, "porqued listening");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
