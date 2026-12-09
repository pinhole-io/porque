//! Fixed container settings. Nothing here comes from caller input.

use std::collections::HashMap;

use bollard::models::{
    HostConfig, Mount, MountType, PortBinding, RestartPolicy, RestartPolicyNameEnum,
};

pub(crate) const NETWORK: &str = "porque";
pub(crate) const LOOPBACK: &str = "127.0.0.1";

pub(crate) const POSTGRES_NAME: &str = "porque-postgres";
pub(crate) const REDIS_NAME: &str = "porque-redis";
pub(crate) const QDRANT_NAME: &str = "porque-qdrant";
pub(crate) const NEO4J_NAME: &str = "porque-neo4j";
pub(crate) const GRAPHITI_NAME: &str = "porque-graphiti";

pub(crate) struct ServiceSpec {
    pub(crate) name: &'static str,
    pub(crate) image: &'static str,
    pub(crate) env: Vec<String>,
    pub(crate) volume: Option<(&'static str, &'static str)>,
    pub(crate) ports: &'static [(u16, u16)],
    pub(crate) wait_port: u16,
    pub(crate) alias: Option<&'static str>,
    pub(crate) network: bool,
}

pub(crate) fn postgres_spec() -> ServiceSpec {
    ServiceSpec {
        name: POSTGRES_NAME,
        image: "pgvector/pgvector:pg16",
        env: vec![
            "POSTGRES_USER=postgres".to_string(),
            "POSTGRES_PASSWORD=postgres".to_string(),
            "POSTGRES_DB=porque".to_string(),
        ],
        volume: Some(("porque_postgres_data", "/var/lib/postgresql/data")),
        ports: &[(5432, 5432)],
        wait_port: 5432,
        alias: None,
        network: false,
    }
}

pub(crate) fn redis_spec() -> ServiceSpec {
    ServiceSpec {
        name: REDIS_NAME,
        image: "redis:7-alpine",
        env: Vec::new(),
        volume: Some(("porque_redis_data", "/data")),
        ports: &[(6379, 6379)],
        wait_port: 6379,
        alias: None,
        network: false,
    }
}

pub(crate) fn qdrant_spec() -> ServiceSpec {
    ServiceSpec {
        name: QDRANT_NAME,
        image: "qdrant/qdrant:latest",
        env: Vec::new(),
        volume: Some(("porque_qdrant_data", "/qdrant/storage")),
        ports: &[(6333, 6333), (6334, 6334)],
        wait_port: 6334,
        alias: None,
        network: false,
    }
}

pub(crate) fn neo4j_spec() -> ServiceSpec {
    ServiceSpec {
        name: NEO4J_NAME,
        image: "neo4j:5.26",
        env: vec!["NEO4J_AUTH=neo4j/porquedev".to_string()],
        volume: Some(("porque_neo4j_data", "/data")),
        ports: &[(7474, 7474), (7687, 7687)],
        wait_port: 7687,
        alias: Some("neo4j"),
        network: true,
    }
}

pub(crate) fn graphiti_spec() -> ServiceSpec {
    let mut env = vec![
        "NEO4J_URI=bolt://neo4j:7687".to_string(),
        "NEO4J_USER=neo4j".to_string(),
        "NEO4J_PASSWORD=porquedev".to_string(),
    ];
    if let Some(key) = nonempty_openai_key() {
        env.push(format!("OPENAI_API_KEY={key}"));
    }
    ServiceSpec {
        name: GRAPHITI_NAME,
        image: "zepai/graphiti:latest",
        env,
        volume: None,
        ports: &[(8000, 18000)],
        wait_port: 18000,
        alias: None,
        network: true,
    }
}

pub(crate) fn host_config(spec: &ServiceSpec) -> HostConfig {
    let mut port_bindings = HashMap::new();
    for (container_port, host_port) in spec.ports {
        port_bindings.insert(
            format!("{container_port}/tcp"),
            Some(vec![PortBinding {
                host_ip: Some(LOOPBACK.to_string()),
                host_port: Some(host_port.to_string()),
            }]),
        );
    }
    let mounts = spec.volume.map(|(source, target)| {
        vec![Mount {
            target: Some(target.to_string()),
            source: Some(source.to_string()),
            typ: Some(MountType::VOLUME),
            ..Mount::default()
        }]
    });
    HostConfig {
        mounts,
        port_bindings: Some(port_bindings),
        restart_policy: Some(RestartPolicy {
            name: Some(RestartPolicyNameEnum::UNLESS_STOPPED),
            ..RestartPolicy::default()
        }),
        ..HostConfig::default()
    }
}

fn nonempty_openai_key() -> Option<String> {
    std::env::var("OPENAI_API_KEY")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_ports_bind_loopback_only() {
        let config = host_config(&postgres_spec());
        let bindings = config.port_bindings.expect("port bindings");
        let bind = &bindings["5432/tcp"].as_ref().expect("5432")[0];
        assert_eq!(bind.host_ip.as_deref(), Some(LOOPBACK));
        assert_eq!(bind.host_port.as_deref(), Some("5432"));

        let qdrant = host_config(&qdrant_spec());
        let qdrant_bindings = qdrant.port_bindings.expect("qdrant bindings");
        for key in ["6333/tcp", "6334/tcp"] {
            let bind = &qdrant_bindings[key].as_ref().expect(key)[0];
            assert_eq!(bind.host_ip.as_deref(), Some(LOOPBACK));
        }
    }
}
