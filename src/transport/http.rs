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
use crate::consolidation::pattern_extract::apply_profile_candidate;
use crate::consolidation::{run_job, ConsolidationJob};
use crate::turn::types::{CreateTurnRequest, SubmitFeedbackRequest};
use crate::PorqueError;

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
        .route(
            "/v1/sessions/{session_id}/turns",
            post(create_turn).get(list_turns),
        )
        .route(
            "/v1/sessions/{session_id}/turns/{turn_id}/feedback",
            post(submit_feedback),
        )
        .route(
            "/v1/sessions/{session_id}/refine",
            post(refine_propose).get(refine_status),
        )
        .route(
            "/v1/sessions/{session_id}/refine/apply",
            post(refine_apply),
        )
        .route(
            "/v1/sessions/{session_id}/refine/undo",
            post(refine_undo),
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
        return Err(AppError(PorqueError::AdminDisabled));
    }
    let job = match body.job.as_str() {
        "nightly" => ConsolidationJob::Nightly,
        "weekly" => ConsolidationJob::Weekly,
        other => {
            return Err(AppError(PorqueError::Llm(format!("unknown job {other}"))));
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
        return Err(AppError(PorqueError::AdminDisabled));
    }
    let id =
        apply_profile_candidate(state.memory_store.as_ref(), &state.pool, candidate_id).await?;
    Ok(Json(serde_json::json!({ "profile_id": id })))
}

#[derive(Deserialize)]
struct RefineProposeBody {
    #[serde(default)]
    window: Option<i64>,
}

#[derive(Deserialize)]
struct RefineApplyBody {
    #[serde(default)]
    proposal_id: Option<Uuid>,
}

async fn refine_propose(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Json(body): Json<RefineProposeBody>,
) -> Result<Json<crate::consolidation::RefineProposal>, AppError> {
    Ok(Json(
        state
            .turn_engine
            .refine_propose(session_id, body.window)
            .await?,
    ))
}

async fn refine_status(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<crate::consolidation::RefineStatus>, AppError> {
    Ok(Json(state.turn_engine.refine_status(session_id).await?))
}

async fn refine_apply(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Json(body): Json<RefineApplyBody>,
) -> Result<Json<crate::consolidation::RefineApplyResult>, AppError> {
    Ok(Json(
        state
            .turn_engine
            .refine_apply(session_id, body.proposal_id)
            .await?,
    ))
}

async fn refine_undo(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
) -> Result<Json<serde_json::Value>, AppError> {
    let id = state.turn_engine.refine_undo(session_id).await?;
    Ok(Json(serde_json::json!({ "undone_snapshot_id": id })))
}

struct AppError(PorqueError);

impl From<PorqueError> for AppError {
    fn from(e: PorqueError) -> Self {
        Self(e)
    }
}

impl From<crate::PorqueMemoryError> for AppError {
    fn from(e: crate::PorqueMemoryError) -> Self {
        Self(PorqueError::Memory(e))
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        let status = match &self.0 {
            PorqueError::Memory(e) => match e {
                crate::PorqueMemoryError::SessionNotFound(_)
                | crate::PorqueMemoryError::TurnNotFound(_)
                | crate::PorqueMemoryError::ArtifactNotFound(_)
                | crate::PorqueMemoryError::NotFound(_) => StatusCode::NOT_FOUND,
                crate::PorqueMemoryError::Conflict(_) => StatusCode::CONFLICT,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            },
            PorqueError::Config(_) => StatusCode::INTERNAL_SERVER_ERROR,
            PorqueError::TurnsDisabled => StatusCode::SERVICE_UNAVAILABLE,
            PorqueError::AdminDisabled => StatusCode::FORBIDDEN,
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
