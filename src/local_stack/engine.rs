//! Bollard calls for the fixed local stack.
//!
//! Image names, container names, the network name, volumes, and publish addresses
//! are constants. No caller string becomes an image, a command, or a port.

use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use bollard::models::{
    ContainerCreateBody, ContainerStateStatusEnum, EndpointSettings, NetworkConnectRequest,
    NetworkCreateRequest, NetworkingConfig,
};
use bollard::query_parameters::{CreateContainerOptionsBuilder, CreateImageOptionsBuilder};
use bollard::Docker;
use futures_util::StreamExt;
use tokio::net::TcpStream;
use tokio::time::{sleep, Instant};

use super::spec::{
    self, ServiceSpec, GRAPHITI_NAME, NEO4J_NAME, NETWORK, POSTGRES_NAME, QDRANT_NAME, REDIS_NAME,
};
use super::{
    LocalEnv, ServiceState, StackPlan, StackReport, LOCAL_GRAPHITI_URL, LOCAL_QDRANT_URL,
    LOCAL_REDIS_URL,
};
use crate::config::LOCAL_DATABASE_URL;

const ENSURE_BUDGET: Duration = Duration::from_secs(120);

struct LocalUrl {
    key: &'static str,
    value: &'static str,
    already_set: bool,
}

pub(crate) async fn drive(plan: StackPlan, env: &LocalEnv, publish_env: bool) -> StackReport {
    let deadline = Instant::now() + ENSURE_BUDGET;
    let Ok(docker) = Docker::connect_with_local_defaults() else {
        return without_docker(plan, env, publish_env).await;
    };

    let (postgres, redis, qdrant) = tokio::join!(
        one_service(
            &docker,
            plan.postgres,
            spec::postgres_spec(),
            LocalUrl {
                key: "PORQUE_DATABASE_URL",
                value: LOCAL_DATABASE_URL,
                already_set: env.database_url.is_some() || env.database_url_alt.is_some(),
            },
            publish_env,
            deadline,
        ),
        one_service(
            &docker,
            plan.redis,
            spec::redis_spec(),
            LocalUrl {
                key: "REDIS_URL",
                value: LOCAL_REDIS_URL,
                already_set: env.redis_url.is_some() || env.porque_redis_url.is_some(),
            },
            publish_env,
            deadline,
        ),
        one_service(
            &docker,
            plan.qdrant,
            spec::qdrant_spec(),
            LocalUrl {
                key: "QDRANT_URL",
                value: LOCAL_QDRANT_URL,
                already_set: env.qdrant_url.is_some(),
            },
            publish_env,
            deadline,
        ),
    );

    let graphiti = if plan.graphiti {
        graphiti_pair(&docker, env, publish_env, deadline).await
    } else {
        ServiceState::Skipped
    };

    StackReport {
        postgres,
        redis,
        qdrant,
        graphiti,
    }
}

async fn without_docker(plan: StackPlan, env: &LocalEnv, publish_env: bool) -> StackReport {
    StackReport {
        postgres: ready_if_port_open(
            plan.postgres,
            POSTGRES_NAME,
            5432,
            LocalUrl {
                key: "PORQUE_DATABASE_URL",
                value: LOCAL_DATABASE_URL,
                already_set: env.database_url.is_some() || env.database_url_alt.is_some(),
            },
            publish_env,
        )
        .await,
        redis: ready_if_port_open(
            plan.redis,
            REDIS_NAME,
            6379,
            LocalUrl {
                key: "REDIS_URL",
                value: LOCAL_REDIS_URL,
                already_set: env.redis_url.is_some() || env.porque_redis_url.is_some(),
            },
            publish_env,
        )
        .await,
        qdrant: ready_if_port_open(
            plan.qdrant,
            QDRANT_NAME,
            6334,
            LocalUrl {
                key: "QDRANT_URL",
                value: LOCAL_QDRANT_URL,
                already_set: env.qdrant_url.is_some(),
            },
            publish_env,
        )
        .await,
        graphiti: ready_if_port_open(
            plan.graphiti,
            GRAPHITI_NAME,
            18000,
            LocalUrl {
                key: "PORQUE_GRAPHITI_URL",
                value: LOCAL_GRAPHITI_URL,
                already_set: env.graphiti_url.is_some(),
            },
            publish_env,
        )
        .await,
    }
}

async fn ready_if_port_open(
    wanted: bool,
    name: &'static str,
    port: u16,
    url: LocalUrl,
    publish_env: bool,
) -> ServiceState {
    if !wanted {
        return ServiceState::Skipped;
    }
    if port_open(port).await {
        publish(&url, publish_env);
        ServiceState::Ready
    } else {
        ServiceState::Unavailable {
            detail: format!("{name}: docker is unavailable"),
        }
    }
}

async fn one_service(
    docker: &Docker,
    wanted: bool,
    spec: ServiceSpec,
    url: LocalUrl,
    publish_env: bool,
    deadline: Instant,
) -> ServiceState {
    if !wanted {
        return ServiceState::Skipped;
    }
    match ensure_container(docker, &spec, deadline).await {
        Ok(()) => {
            publish(&url, publish_env);
            ServiceState::Ready
        }
        Err(detail) => ServiceState::Unavailable { detail },
    }
}

async fn graphiti_pair(
    docker: &Docker,
    env: &LocalEnv,
    publish_env: bool,
    deadline: Instant,
) -> ServiceState {
    if container_exists(docker, GRAPHITI_NAME).await != Some(true) && port_open(18000).await {
        publish(
            &LocalUrl {
                key: "PORQUE_GRAPHITI_URL",
                value: LOCAL_GRAPHITI_URL,
                already_set: env.graphiti_url.is_some(),
            },
            publish_env,
        );
        return ServiceState::Ready;
    }
    if let Err(detail) = ensure_network(docker).await {
        return ServiceState::Unavailable { detail };
    }
    if let Err(detail) = ensure_container(docker, &spec::neo4j_spec(), deadline).await {
        return ServiceState::Unavailable { detail };
    }
    if !wait_port(7687, deadline).await {
        return ServiceState::Unavailable {
            detail: format!("{NEO4J_NAME}: port 7687 did not open"),
        };
    }
    match ensure_container(docker, &spec::graphiti_spec(), deadline).await {
        Ok(()) => {
            publish(
                &LocalUrl {
                    key: "PORQUE_GRAPHITI_URL",
                    value: LOCAL_GRAPHITI_URL,
                    already_set: env.graphiti_url.is_some(),
                },
                publish_env,
            );
            ServiceState::Ready
        }
        Err(detail) => ServiceState::Unavailable { detail },
    }
}

async fn ensure_container(
    docker: &Docker,
    spec: &ServiceSpec,
    deadline: Instant,
) -> Result<(), String> {
    match container_state(docker, spec.name).await {
        ContainerLookup::Running => {}
        ContainerLookup::Stopped => {
            docker
                .start_container(spec.name, None)
                .await
                .map_err(|error| docker_failure(spec.name, &error))?;
        }
        ContainerLookup::Missing => {
            if port_open(spec.wait_port).await {
                return Ok(());
            }
            pull_image(docker, spec.image, spec.name).await?;
            create_container(docker, spec).await?;
            docker
                .start_container(spec.name, None)
                .await
                .map_err(|error| docker_failure(spec.name, &error))?;
        }
        ContainerLookup::Failed(detail) => return Err(detail),
    }
    if spec.network {
        attach_network(docker, spec).await?;
    }
    if wait_port(spec.wait_port, deadline).await {
        Ok(())
    } else {
        Err(format!(
            "{}: port {} did not open",
            spec.name, spec.wait_port
        ))
    }
}

async fn create_container(docker: &Docker, spec: &ServiceSpec) -> Result<(), String> {
    let mut ports = Vec::with_capacity(spec.ports.len());
    for (container_port, _) in spec.ports {
        ports.push(format!("{container_port}/tcp"));
    }
    let networking_config = spec.network.then(|| NetworkingConfig {
        endpoints_config: Some(HashMap::from([(
            NETWORK.to_string(),
            EndpointSettings {
                aliases: spec.alias.map(|alias| vec![alias.to_string()]),
                ..EndpointSettings::default()
            },
        )])),
    });
    let options = CreateContainerOptionsBuilder::default()
        .name(spec.name)
        .build();
    docker
        .create_container(
            Some(options),
            ContainerCreateBody {
                image: Some(spec.image.to_string()),
                env: Some(spec.env.clone()),
                exposed_ports: Some(ports),
                host_config: Some(spec::host_config(spec)),
                networking_config,
                ..ContainerCreateBody::default()
            },
        )
        .await
        .map(|_| ())
        .map_err(|error| docker_failure(spec.name, &error))
}

async fn pull_image(docker: &Docker, image: &str, name: &str) -> Result<(), String> {
    if docker.inspect_image(image).await.is_ok() {
        return Ok(());
    }
    let options = CreateImageOptionsBuilder::default()
        .from_image(image)
        .build();
    let mut stream = docker.create_image(Some(options), None, None);
    while let Some(item) = stream.next().await {
        item.map_err(|error| docker_failure(name, &error))?;
    }
    Ok(())
}

async fn ensure_network(docker: &Docker) -> Result<(), String> {
    match docker
        .create_network(NetworkCreateRequest {
            name: NETWORK.to_string(),
            ..NetworkCreateRequest::default()
        })
        .await
    {
        Ok(_) => Ok(()),
        Err(error) if docker_status(&error) == Some(409) => Ok(()),
        Err(error) => Err(docker_failure(NETWORK, &error)),
    }
}

async fn attach_network(docker: &Docker, spec: &ServiceSpec) -> Result<(), String> {
    if on_network(docker, spec.name).await {
        return Ok(());
    }
    docker
        .connect_network(
            NETWORK,
            NetworkConnectRequest {
                container: spec.name.to_string(),
                endpoint_config: Some(EndpointSettings {
                    aliases: spec.alias.map(|alias| vec![alias.to_string()]),
                    ..EndpointSettings::default()
                }),
            },
        )
        .await
        .map_err(|error| docker_failure(spec.name, &error))
}

async fn on_network(docker: &Docker, name: &str) -> bool {
    let Ok(info) = docker.inspect_container(name, None).await else {
        return false;
    };
    info.network_settings
        .and_then(|settings| settings.networks)
        .is_some_and(|networks| networks.contains_key(NETWORK))
}

enum ContainerLookup {
    Running,
    Stopped,
    Missing,
    Failed(String),
}

async fn container_state(docker: &Docker, name: &str) -> ContainerLookup {
    match docker.inspect_container(name, None).await {
        Ok(info) => match info.state.and_then(|state| state.status) {
            Some(ContainerStateStatusEnum::RUNNING) => ContainerLookup::Running,
            _ => ContainerLookup::Stopped,
        },
        Err(error) if docker_status(&error) == Some(404) => ContainerLookup::Missing,
        Err(error) => ContainerLookup::Failed(docker_failure(name, &error)),
    }
}

async fn container_exists(docker: &Docker, name: &str) -> Option<bool> {
    match container_state(docker, name).await {
        ContainerLookup::Running | ContainerLookup::Stopped => Some(true),
        ContainerLookup::Missing => Some(false),
        ContainerLookup::Failed(_) => None,
    }
}

async fn port_open(port: u16) -> bool {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    tokio::time::timeout(Duration::from_millis(200), TcpStream::connect(address))
        .await
        .is_ok_and(|result| result.is_ok())
}

async fn wait_port(port: u16, deadline: Instant) -> bool {
    loop {
        if port_open(port).await {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        sleep(Duration::from_millis(200)).await;
    }
}

fn publish(url: &LocalUrl, publish_env: bool) {
    if publish_env && !url.already_set {
        super::set_local_url(url.key, url.value);
    }
}

fn docker_status(error: &bollard::errors::Error) -> Option<u16> {
    match error {
        bollard::errors::Error::DockerResponseServerError { status_code, .. } => Some(*status_code),
        _ => None,
    }
}

fn docker_failure(name: &str, error: &bollard::errors::Error) -> String {
    match docker_status(error) {
        Some(status) => format!("{name}: docker status {status}"),
        None => format!("{name}: docker is unavailable"),
    }
}

#[cfg(test)]
mod tests {
    use super::spec::LOOPBACK;
    use super::*;

    #[tokio::test]
    #[ignore = "requires a local Docker daemon"]
    async fn local_stack_publishes_loopback_and_shares_the_porque_network() {
        let report = drive(StackPlan::all(), &LocalEnv::default(), false).await;
        assert!(
            matches!(report.postgres, ServiceState::Ready),
            "postgres: {report:?}"
        );
        assert!(
            matches!(report.redis, ServiceState::Ready),
            "redis: {report:?}"
        );
        assert!(
            matches!(report.qdrant, ServiceState::Ready),
            "qdrant: {report:?}"
        );
        assert!(
            matches!(report.graphiti, ServiceState::Ready),
            "graphiti: {report:?}"
        );

        let docker = Docker::connect_with_local_defaults().expect("docker");
        for name in [
            POSTGRES_NAME,
            REDIS_NAME,
            QDRANT_NAME,
            NEO4J_NAME,
            GRAPHITI_NAME,
        ] {
            assert_loopback(&docker, name).await;
        }
        assert_on_porque_network(&docker, NEO4J_NAME, Some("neo4j")).await;
        assert_on_porque_network(&docker, GRAPHITI_NAME, None).await;
    }

    async fn assert_loopback(docker: &Docker, name: &str) {
        let info = docker
            .inspect_container(name, None)
            .await
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let bindings = info
            .host_config
            .and_then(|config| config.port_bindings)
            .unwrap_or_else(|| panic!("{name} has no port bindings"));
        assert!(!bindings.is_empty(), "{name} publishes no ports");
        for (port, values) in bindings {
            for bind in values.unwrap_or_default() {
                assert_eq!(
                    bind.host_ip.as_deref(),
                    Some(LOOPBACK),
                    "{name} {port} is not loopback"
                );
            }
        }
    }

    async fn assert_on_porque_network(docker: &Docker, name: &str, alias: Option<&str>) {
        let info = docker
            .inspect_container(name, None)
            .await
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let networks = info
            .network_settings
            .and_then(|settings| settings.networks)
            .unwrap_or_default();
        let endpoint = networks
            .get(NETWORK)
            .unwrap_or_else(|| panic!("{name} is not on {NETWORK}"));
        if let Some(alias) = alias {
            let aliases = endpoint.aliases.clone().unwrap_or_default();
            assert!(
                aliases.iter().any(|item| item == alias),
                "{name} aliases: {aliases:?}"
            );
        }
    }
}
