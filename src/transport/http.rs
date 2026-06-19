//! HTTP JSON transport (embeddable axum router).

use std::sync::Arc;

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::app::AppState;
use crate::artifacts::CreateArtifactRequest;
use crate::consolidation::{run_job, ConsolidationJob};
use crate::consolidation::pattern_extract::apply_profile_candidate;
use crate::turn::types::{CreateTurnRequest, SubmitFeedbackRequest};
use crate::JarvisError;

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Serialize)]
struct CreateSessionResponse {
    session_id: Uuid,
}

#[derive(Deserialize)]
struct CreateSessionBody {
    #[serde(default)]
    metadata: serde_json::Value,
}

#[derive(Deserialize)]
struct RunConsolidationBody {
    job: String,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/v1/sessions", post(create_session))
        .route("/v1/sessions/{session_id}/turns", post(create_turn).get(list_turns))
        .route(
            "/v1/sessions/{session_id}/turns/{turn_id}/feedback",
            post(submit_feedback),
        )
        .route("/v1/artifacts", post(create_artifact))
        .route("/v1/artifacts/{artifact_id}", get(get_artifact))
        .route("/v1/admin/consolidation/run", post(run_consolidation))
        .route(
            "/v1/admin/profile/apply/{candidate_id}",
            post(apply_profile),
        )
        .with_state(state)
}

async fn health() -> impl IntoResponse {
    Json(HealthResponse { status: "ok" })
}

async fn ready(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match state.readiness_check().await {
        Ok(()) => (StatusCode::OK, Json(HealthResponse { status: "ready" })).into_response(),
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorBody {
                error: e.to_string(),
            }),
        )
            .into_response(),
    }
}

async fn create_session(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateSessionBody>,
) -> Result<Json<CreateSessionResponse>, AppError> {
    let metadata = if body.metadata.is_null() {
        serde_json::json!({})
    } else {
        body.metadata
    };
    let session = state.turn_engine.create_session(metadata).await?;
    Ok(Json(CreateSessionResponse {
        session_id: session.id,
    }))
}

async fn create_turn(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Json(body): Json<CreateTurnRequest>,
) -> Result<Json<crate::turn::TurnResponse>, AppError> {
    Ok(Json(
        state.turn_engine.process_turn(session_id, body).await?,
    ))
}

async fn list_turns(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<Vec<crate::turn::TurnRecord>>, AppError> {
    Ok(Json(state.turn_engine.list_turns(session_id).await?))
}

async fn submit_feedback(
    State(state): State<Arc<AppState>>,
    Path((session_id, turn_id)): Path<(Uuid, Uuid)>,
    Json(body): Json<SubmitFeedbackRequest>,
) -> Result<Json<crate::turn::FeedbackRecord>, AppError> {
    Ok(Json(
        state
            .feedback_handler
            .submit(session_id, turn_id, body)
            .await?,
    ))
}

async fn create_artifact(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateArtifactRequest>,
) -> Result<Json<crate::artifacts::ArtifactRecord>, AppError> {
    Ok(Json(state.artifact_store.create(body).await?))
}

async fn get_artifact(
    State(state): State<Arc<AppState>>,
    Path(artifact_id): Path<Uuid>,
) -> Result<Json<crate::artifacts::ArtifactRecord>, AppError> {
    Ok(Json(state.artifact_store.get(artifact_id).await?))
}

async fn run_consolidation(
    State(state): State<Arc<AppState>>,
    Json(body): Json<RunConsolidationBody>,
) -> Result<Json<serde_json::Value>, AppError> {
    if !state.config.admin_enabled {
        return Err(AppError(JarvisError::AdminDisabled));
    }
    let job = match body.job.as_str() {
        "nightly" => ConsolidationJob::Nightly,
        "weekly" => ConsolidationJob::Weekly,
        other => {
            return Err(AppError(JarvisError::Llm(format!(
                "unknown job {other}"
            ))));
        }
    };
    Ok(Json(
        run_job(job, state.memory_store.as_ref(), &state.pool).await?,
    ))
}

async fn apply_profile(
    State(state): State<Arc<AppState>>,
    Path(candidate_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    if !state.config.admin_enabled {
        return Err(AppError(JarvisError::AdminDisabled));
    }
    let id = apply_profile_candidate(
        state.memory_store.as_ref(),
        &state.pool,
        candidate_id,
    )
    .await?;
    Ok(Json(serde_json::json!({ "profile_id": id })))
}

struct AppError(JarvisError);

impl From<JarvisError> for AppError {
    fn from(e: JarvisError) -> Self {
        Self(e)
    }
}

impl From<crate::JarvisMemoryError> for AppError {
    fn from(e: crate::JarvisMemoryError) -> Self {
        Self(JarvisError::Memory(e))
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        let status = match &self.0 {
            JarvisError::Memory(e) => match e {
                crate::JarvisMemoryError::SessionNotFound(_)
                | crate::JarvisMemoryError::TurnNotFound(_)
                | crate::JarvisMemoryError::ArtifactNotFound(_)
                | crate::JarvisMemoryError::NotFound(_) => StatusCode::NOT_FOUND,
                crate::JarvisMemoryError::Conflict(_) => StatusCode::CONFLICT,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            },
            JarvisError::Config(_) => StatusCode::INTERNAL_SERVER_ERROR,
            JarvisError::TurnsDisabled => StatusCode::SERVICE_UNAVAILABLE,
            JarvisError::AdminDisabled => StatusCode::FORBIDDEN,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (
            status,
            Json(ErrorBody {
                error: self.0.to_string(),
            }),
        )
            .into_response()
    }
}
