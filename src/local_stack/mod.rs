//! Start the local Porque containers on the loopback interface.
//!
//! The Docker client is dropped when [`ensure`] returns. This module is not an
//! agent tool, an HTTP route, or a Lua function.

mod engine;
mod spec;

use std::env;

use crate::config::LOCAL_DATABASE_URL;

pub const LOCAL_REDIS_URL: &str = "redis://127.0.0.1:6379/";
pub const LOCAL_QDRANT_URL: &str = "http://127.0.0.1:6334";
pub const LOCAL_GRAPHITI_URL: &str = "http://127.0.0.1:18000";

/// One local service after [`ensure`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceState {
    /// The caller already named this service, or local Docker was turned off.
    Skipped,
    /// The local port accepts connections.
    Ready,
    /// The container did not become ready. `detail` names the container and the port.
    Unavailable { detail: String },
}

/// Result for each service [`ensure`] considered.
///
/// A URL is present when that service became ready and the matching
/// environment variable was unset. Callers apply those URLs to
/// [`crate::config::PorqueConfig`]. This report does not write process env.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackReport {
    pub postgres: ServiceState,
    pub redis: ServiceState,
    pub qdrant: ServiceState,
    pub graphiti: ServiceState,
    pub database_url: Option<String>,
    pub redis_url: Option<String>,
    pub qdrant_url: Option<String>,
    pub graphiti_url: Option<String>,
}

impl StackReport {
    fn skipped() -> Self {
        Self {
            postgres: ServiceState::Skipped,
            redis: ServiceState::Skipped,
            qdrant: ServiceState::Skipped,
            graphiti: ServiceState::Skipped,
            database_url: None,
            redis_url: None,
            qdrant_url: None,
            graphiti_url: None,
        }
    }

    /// Fill connection URLs that became ready when the matching variables are unset.
    pub fn apply_unset_urls(&self, config: &mut crate::config::PorqueConfig) {
        config.apply_local_stack(self);
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LocalEnv {
    opt_out: bool,
    database_url: Option<String>,
    database_url_alt: Option<String>,
    redis_url: Option<String>,
    porque_redis_url: Option<String>,
    qdrant_url: Option<String>,
    graphiti_url: Option<String>,
}

impl LocalEnv {
    fn capture() -> Self {
        Self {
            opt_out: env::var("PORQUE_LOCAL_DOCKER")
                .ok()
                .is_some_and(|value| value.trim() == "0"),
            database_url: nonempty("PORQUE_DATABASE_URL"),
            database_url_alt: nonempty("DATABASE_URL"),
            redis_url: nonempty("REDIS_URL"),
            porque_redis_url: nonempty("PORQUE_REDIS_URL"),
            qdrant_url: nonempty("QDRANT_URL"),
            graphiti_url: nonempty("PORQUE_GRAPHITI_URL"),
        }
    }

    fn database_is_local(&self) -> bool {
        match self
            .database_url
            .as_deref()
            .or(self.database_url_alt.as_deref())
        {
            None => true,
            Some(url) => url == LOCAL_DATABASE_URL,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StackPlan {
    postgres: bool,
    redis: bool,
    qdrant: bool,
    graphiti: bool,
}

impl StackPlan {
    fn from_env(env: &LocalEnv) -> Self {
        if env.opt_out {
            return Self {
                postgres: false,
                redis: false,
                qdrant: false,
                graphiti: false,
            };
        }
        Self {
            postgres: env.database_is_local(),
            redis: env.redis_url.is_none() && env.porque_redis_url.is_none(),
            qdrant: env.qdrant_url.is_none(),
            graphiti: env.graphiti_url.is_none(),
        }
    }

    fn none(self) -> bool {
        !self.postgres && !self.redis && !self.qdrant && !self.graphiti
    }

    #[cfg(test)]
    pub(crate) fn all() -> Self {
        Self {
            postgres: true,
            redis: true,
            qdrant: true,
            graphiti: true,
        }
    }
}

/// Ensure the local stack. Put a local URL on the report only when that variable is unset and the service is ready.
pub async fn ensure() -> StackReport {
    let env = LocalEnv::capture();
    apply(StackPlan::from_env(&env), &env).await
}

pub(crate) async fn apply(plan: StackPlan, env: &LocalEnv) -> StackReport {
    if plan.none() {
        return StackReport::skipped();
    }
    engine::drive(plan, env).await
}

fn nonempty(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_with_urls() -> LocalEnv {
        LocalEnv {
            database_url: Some("postgres://db.example/porque".to_string()),
            redis_url: Some("redis://cache.example/".to_string()),
            qdrant_url: Some("http://qdrant.example:6334".to_string()),
            graphiti_url: Some("http://graph.example:8000".to_string()),
            ..LocalEnv::default()
        }
    }

    #[test]
    fn opt_out_skips_every_service() {
        let plan = StackPlan::from_env(&LocalEnv {
            opt_out: true,
            ..LocalEnv::default()
        });
        assert!(plan.none());
    }

    #[test]
    fn external_urls_skip_that_service() {
        let plan = StackPlan::from_env(&env_with_urls());
        assert!(plan.none());
    }

    #[test]
    fn porque_redis_url_skips_redis_only() {
        let plan = StackPlan::from_env(&LocalEnv {
            porque_redis_url: Some("redis://other/".to_string()),
            ..LocalEnv::default()
        });
        assert!(plan.postgres);
        assert!(!plan.redis);
        assert!(plan.qdrant);
        assert!(plan.graphiti);
    }

    #[test]
    fn local_defaults_request_every_service() {
        let plan = StackPlan::from_env(&LocalEnv::default());
        assert_eq!(plan, StackPlan::all());
    }

    #[test]
    fn the_local_database_url_still_starts_postgres() {
        let plan = StackPlan::from_env(&LocalEnv {
            database_url_alt: Some(LOCAL_DATABASE_URL.to_string()),
            ..LocalEnv::default()
        });
        assert!(plan.postgres);
    }

    #[test]
    fn a_different_database_url_skips_postgres_only() {
        let plan = StackPlan::from_env(&LocalEnv {
            database_url: Some("postgres://db.example/porque".to_string()),
            ..LocalEnv::default()
        });
        assert!(!plan.postgres);
        assert!(plan.redis);
        assert!(plan.qdrant);
        assert!(plan.graphiti);
    }
}
