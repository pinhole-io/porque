//! HTTP JSON transport (embeddable axum router).

use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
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
use crate::scope::AgentScope;
use crate::turn::types::{CreateTurnRequest, SubmitFeedbackRequest};
use crate::turn::RecordSignalRequest;
use crate::PorqueError;

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Debug, Default, Deserialize)]
struct ScopeQuery {
    #[serde(default)]
    agent_id: Option<String>,
}

#[derive(Serialize)]
struct CreateSessionResponse {
    session_id: Uuid,
    agent_id: String,
}

#[derive(Deserialize)]
struct CreateSessionBody {
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    metadata: serde_json::Value,
}

#[derive(Deserialize)]
struct RunConsolidationBody {
    job: String,
}

fn resolve_scope(raw: Option<&str>) -> Result<AgentScope, AppError> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(key) => Ok(AgentScope::from_db_key(key).map_err(crate::PorqueMemoryError::from)?),
        None => Ok(AgentScope::Owner),
    }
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
        .route("/v1/sessions/{session_id}/signals", post(record_signal))
        .route(
            "/v1/sessions/{session_id}/refine",
            post(refine_propose).get(refine_status),
        )
        .route("/v1/sessions/{session_id}/refine/apply", post(refine_apply))
        .route("/v1/sessions/{session_id}/refine/undo", post(refine_undo))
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
    Query(query): Query<ScopeQuery>,
    Json(body): Json<CreateSessionBody>,
) -> Result<Json<CreateSessionResponse>, AppError> {
    if let (Some(q), Some(b)) = (
        query
            .agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
        body.agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        if q != b {
            return Err(AppError(PorqueError::Memory(
                crate::PorqueMemoryError::Conflict(format!(
                    "conflicting agent_id in query ('{q}') and body ('{b}')"
                )),
            )));
        }
    }
    let scope = resolve_scope(body.agent_id.as_deref().or(query.agent_id.as_deref()))?;
    let metadata = if body.metadata.is_null() {
        serde_json::json!({})
    } else {
        body.metadata
    };
    let session = state.turn_engine.create_session(&scope, metadata).await?;
    Ok(Json(CreateSessionResponse {
        session_id: session.id,
        agent_id: session.agent_id,
    }))
}

async fn create_turn(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
    Json(body): Json<CreateTurnRequest>,
) -> Result<Json<crate::turn::TurnResponse>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state
            .turn_engine
            .process_turn(&scope, session_id, body)
            .await?,
    ))
}

async fn list_turns(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
) -> Result<Json<Vec<crate::turn::TurnRecord>>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state.turn_engine.list_turns(&scope, session_id).await?,
    ))
}

async fn submit_feedback(
    State(state): State<Arc<AppState>>,
    Path((session_id, turn_id)): Path<(Uuid, Uuid)>,
    Query(query): Query<ScopeQuery>,
    Json(body): Json<SubmitFeedbackRequest>,
) -> Result<Json<crate::turn::FeedbackRecord>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state
            .feedback_handler
            .submit(&scope, session_id, turn_id, body)
            .await?,
    ))
}

async fn record_signal(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
    Json(body): Json<RecordSignalRequest>,
) -> Result<Json<crate::turn::FeedbackRecord>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    if body.session_id != session_id {
        return Err(AppError(PorqueError::Memory(
            crate::PorqueMemoryError::Conflict("signal session_id does not match the path".into()),
        )));
    }
    Ok(Json(
        state.feedback_handler.record_signal(&scope, body).await?,
    ))
}

async fn create_artifact(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ScopeQuery>,
    Json(body): Json<CreateArtifactRequest>,
) -> Result<Json<crate::artifacts::ArtifactRecord>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(state.artifact_store.create(&scope, body).await?))
}

async fn get_artifact(
    State(state): State<Arc<AppState>>,
    Path(artifact_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
) -> Result<Json<crate::artifacts::ArtifactRecord>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(state.artifact_store.get(&scope, artifact_id).await?))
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
    Query(query): Query<ScopeQuery>,
    Json(body): Json<RefineProposeBody>,
) -> Result<Json<crate::consolidation::RefineProposal>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state
            .turn_engine
            .refine_propose(&scope, session_id, body.window)
            .await?,
    ))
}

async fn refine_status(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
) -> Result<Json<crate::consolidation::RefineStatus>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state.turn_engine.refine_status(&scope, session_id).await?,
    ))
}

async fn refine_apply(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
    Json(body): Json<RefineApplyBody>,
) -> Result<Json<crate::consolidation::RefineApplyResult>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    Ok(Json(
        state
            .turn_engine
            .refine_apply(&scope, session_id, body.proposal_id)
            .await?,
    ))
}

async fn refine_undo(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<Uuid>,
    Query(query): Query<ScopeQuery>,
) -> Result<Json<serde_json::Value>, AppError> {
    let scope = resolve_scope(query.agent_id.as_deref())?;
    let id = state.turn_engine.refine_undo(&scope, session_id).await?;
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
                crate::PorqueMemoryError::InvalidScope(_)
                | crate::PorqueMemoryError::InvalidSignal(_) => StatusCode::BAD_REQUEST,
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

#[cfg(test)]
mod tests {
    use super::resolve_scope;
    use crate::scope::{AgentId, AgentScope};

    #[test]
    fn resolve_scope_defaults_to_owner_and_rejects_reserved_bots() {
        assert_eq!(resolve_scope(None).ok(), Some(AgentScope::Owner));
        assert_eq!(resolve_scope(Some("  ")).ok(), Some(AgentScope::Owner));
        assert_eq!(resolve_scope(Some("chief")).ok(), Some(AgentScope::Chief));
        assert_eq!(
            resolve_scope(Some("bot:scout-1")).ok(),
            Some(AgentScope::Bot(AgentId::new("scout-1").unwrap()))
        );
        assert!(resolve_scope(Some("mine")).is_err());
        assert!(resolve_scope(Some("bot:owner")).is_err());
    }
}
