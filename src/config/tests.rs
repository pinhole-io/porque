use super::*;

#[cfg(feature = "local-docker")]
#[test]
fn local_stack_urls_fill_unset_connections() {
    use crate::local_stack::{ServiceState, StackReport};

    let stack = StackReport {
        postgres: ServiceState::Ready,
        redis: ServiceState::Ready,
        qdrant: ServiceState::Ready,
        graphiti: ServiceState::Ready,
        database_url: Some(LOCAL_DATABASE_URL.to_string()),
        redis_url: Some(crate::local_stack::LOCAL_REDIS_URL.to_string()),
        qdrant_url: Some(crate::local_stack::LOCAL_QDRANT_URL.to_string()),
        graphiti_url: Some(crate::local_stack::LOCAL_GRAPHITI_URL.to_string()),
    };
    let mut config = PorqueConfig {
        database_url: "postgres://already".to_string(),
        redis_url: None,
        qdrant_url: None,
        qdrant_collection: "memory".to_string(),
        qdrant_dims: 1536,
        openai_api_key: None,
        openai_base_url: "https://example.invalid".to_string(),
        openai_model: "m".to_string(),
        embedding_model: "e".to_string(),
        embedder_kind: "lexical".to_string(),
        bind_addr: "127.0.0.1:8080".to_string(),
        turns_enabled: false,
        consolidation_enabled: false,
        clickhouse_url: None,
        admin_enabled: false,
        graphiti_url: None,
        graphiti_max_facts: 10,
        graphiti_ingest_enabled: false,
        graphiti_read_timeout_ms: 5000,
        graphiti_ingest_timeout_ms: 15_000,
        typesafe_api_key: None,
        typesafe_base_url: None,
        gateway_url: None,
        gateway_key: None,
        system_one_model: String::new(),
        api_token: None,
        tls_cert_path: None,
        tls_key_path: None,
    };
    config.apply_local_stack(&stack);
    if env_unset(ENV_DATABASE_URL) && env_unset(ENV_DATABASE_URL_ALT) {
        assert_eq!(config.database_url, LOCAL_DATABASE_URL);
    } else {
        assert_eq!(config.database_url, "postgres://already");
    }
    if env_unset("REDIS_URL") && env_unset("PORQUE_REDIS_URL") {
        assert_eq!(
            config.redis_url.as_deref(),
            Some(crate::local_stack::LOCAL_REDIS_URL)
        );
    }
    if env_unset("QDRANT_URL") {
        assert_eq!(
            config.qdrant_url.as_deref(),
            Some(crate::local_stack::LOCAL_QDRANT_URL)
        );
    }
    if env_unset("PORQUE_GRAPHITI_URL") {
        assert_eq!(
            config.graphiti_url.as_deref(),
            Some(crate::local_stack::LOCAL_GRAPHITI_URL)
        );
    }
}

#[test]
fn missing_database_url_is_actionable() {
    let err = PorqueConfig::from_env().unwrap_err();
    assert!(matches!(err, ConfigError::MissingDatabaseUrl(..)));
}

#[test]
fn external_agent_uses_the_local_database_when_unset() {
    assert_eq!(
        resolve_database_url(None, None, Some(LOCAL_DATABASE_URL)).expect("url"),
        LOCAL_DATABASE_URL
    );
    assert_eq!(
        resolve_database_url(Some("postgres://file"), None, Some(LOCAL_DATABASE_URL)).expect("url"),
        "postgres://file"
    );
    assert!(resolve_database_url(None, Some("  "), None).is_err());
}

#[test]
fn external_overrides_change_behavior_but_not_connections_or_authentication() {
    let mut config = PorqueConfig {
        database_url: "postgres://local".to_string(),
        redis_url: Some("redis://local".to_string()),
        qdrant_url: Some("http://local".to_string()),
        qdrant_collection: "memory".to_string(),
        qdrant_dims: 1536,
        openai_api_key: Some("not-a-real-key".to_string()),
        openai_base_url: "https://example.invalid".to_string(),
        openai_model: "old-model".to_string(),
        embedding_model: "old-embedding".to_string(),
        embedder_kind: "lexical".to_string(),
        bind_addr: "127.0.0.1:8080".to_string(),
        turns_enabled: true,
        consolidation_enabled: false,
        clickhouse_url: None,
        admin_enabled: false,
        graphiti_url: Some("http://graphiti".to_string()),
        graphiti_max_facts: 10,
        graphiti_ingest_enabled: false,
        graphiti_read_timeout_ms: 5000,
        graphiti_ingest_timeout_ms: 15_000,
        typesafe_api_key: Some("not-a-real-key".to_string()),
        typesafe_base_url: Some("https://typesafe.invalid".to_string()),
        gateway_url: None,
        gateway_key: None,
        system_one_model: "old-system-one".to_string(),
        api_token: None,
        tls_cert_path: None,
        tls_key_path: None,
    };
    let result = config.apply_external_agent_overrides(ExternalAgentOverrides {
        consolidation_enabled: true,
        graphiti_ingest_enabled: true,
        graphiti_max_facts: 20,
        graphiti_read_timeout_ms: 7000,
        graphiti_ingest_timeout_ms: 17_000,
        openai_model: "new-model".to_string(),
        embedding_model: "new-embedding".to_string(),
        embedder_kind: "openai".to_string(),
        system_one_model: "new-system-one".to_string(),
    });

    assert!(result.is_ok());
    assert_eq!(config.database_url, "postgres://local");
    assert_eq!(config.redis_url.as_deref(), Some("redis://local"));
    assert_eq!(config.qdrant_url.as_deref(), Some("http://local"));
    assert_eq!(config.openai_api_key.as_deref(), Some("not-a-real-key"));
    assert_eq!(config.typesafe_api_key.as_deref(), Some("not-a-real-key"));
    assert!(!config.turns_enabled);
    assert!(config.consolidation_enabled);
    assert!(config.graphiti_ingest_enabled);
    assert_eq!(config.graphiti_max_facts, 20);
    assert_eq!(config.openai_model, "new-model");
    assert_eq!(config.embedding_model, "new-embedding");
    assert_eq!(config.embedder_kind, "openai");
    assert_eq!(config.system_one_model, "new-system-one");
}

#[test]
fn non_loopback_bind_requires_api_token() {
    let mut config = PorqueConfig {
        database_url: "postgres://local".to_string(),
        redis_url: None,
        qdrant_url: None,
        qdrant_collection: "memory".to_string(),
        qdrant_dims: 1536,
        openai_api_key: None,
        openai_base_url: "https://example.invalid".to_string(),
        openai_model: "m".to_string(),
        embedding_model: "e".to_string(),
        embedder_kind: "lexical".to_string(),
        bind_addr: "0.0.0.0:8080".to_string(),
        turns_enabled: false,
        consolidation_enabled: false,
        clickhouse_url: None,
        admin_enabled: false,
        graphiti_url: None,
        graphiti_max_facts: 10,
        graphiti_ingest_enabled: false,
        graphiti_read_timeout_ms: 5000,
        graphiti_ingest_timeout_ms: 15_000,
        typesafe_api_key: None,
        typesafe_base_url: None,
        gateway_url: None,
        gateway_key: None,
        system_one_model: String::new(),
        api_token: None,
        tls_cert_path: None,
        tls_key_path: None,
    };
    assert!(config.ensure_public_bind_has_token().is_err());

    config.api_token = Some(SecretString::from("test-token"));
    assert!(config.ensure_public_bind_has_token().is_ok());

    config.api_token = None;
    config.bind_addr = "127.0.0.1:8080".to_string();
    assert!(config.ensure_public_bind_has_token().is_ok());
}
