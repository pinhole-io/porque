//! Canonical agent identity and disjoint storage scope partitioning.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Maximum byte length of an [`AgentId`].
pub const MAX_AGENT_ID_LEN: usize = 32;

const RESERVED_AGENT_IDS: &[&str] = &["owner", "chief", "mine"];

/// Validation or parsing failure for [`AgentId`] and [`AgentScope`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AgentScopeError {
    #[error("agent id must not be empty")]
    EmptyAgentId,

    #[error("agent id length {len} exceeds maximum of {MAX_AGENT_ID_LEN} bytes")]
    TooLong { len: usize },

    #[error("agent id contains invalid character {ch:?}; expected ASCII [a-z0-9-]")]
    InvalidChar { ch: char },

    #[error("agent id {name:?} is reserved")]
    ReservedName { name: String },

    #[error("invalid agent scope db key {key:?}")]
    InvalidDbKey { key: String },
}

/// Validated bot identifier (`^[a-z0-9-]{1,32}$`), excluding reserved names
/// (`"owner"`, `"chief"`, `"mine"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AgentId(String);

impl AgentId {
    /// Validate and construct an [`AgentId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, AgentScopeError> {
        let s = raw.into();
        if s.is_empty() {
            return Err(AgentScopeError::EmptyAgentId);
        }
        if s.len() > MAX_AGENT_ID_LEN {
            return Err(AgentScopeError::TooLong { len: s.len() });
        }
        for ch in s.chars() {
            if !(ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-') {
                return Err(AgentScopeError::InvalidChar { ch });
            }
        }
        if RESERVED_AGENT_IDS.contains(&s.as_str()) {
            return Err(AgentScopeError::ReservedName { name: s });
        }
        Ok(Self(s))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for AgentId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for AgentId {
    type Err = AgentScopeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<&str> for AgentId {
    type Error = AgentScopeError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<String> for AgentId {
    type Error = AgentScopeError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl Serialize for AgentId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for AgentId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// Disjoint partition key across Postgres, Qdrant, Redis, and Graphiti.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentScope {
    Owner,
    Chief,
    Bot(AgentId),
}

impl AgentScope {
    /// Canonical storage key (`"owner"`, `"chief"`, or `"bot:<id>"`).
    ///
    /// Keys are structurally disjoint: neither `"owner"` nor `"chief"` contains `':'`,
    /// and every bot key has the `"bot:"` prefix followed by a validated [`AgentId`].
    #[must_use]
    pub fn as_db_key(&self) -> Cow<'static, str> {
        match self {
            Self::Owner => Cow::Borrowed("owner"),
            Self::Chief => Cow::Borrowed("chief"),
            Self::Bot(id) => Cow::Owned(format!("bot:{}", id.as_str())),
        }
    }

    /// Parse a canonical storage key persisted in Postgres or Qdrant back into an [`AgentScope`].
    pub fn from_db_key(s: &str) -> Result<Self, AgentScopeError> {
        match s {
            "owner" => Ok(Self::Owner),
            "chief" => Ok(Self::Chief),
            other => match other.strip_prefix("bot:") {
                Some(raw_id) => Ok(Self::Bot(AgentId::new(raw_id)?)),
                None => Err(AgentScopeError::InvalidDbKey {
                    key: other.to_string(),
                }),
            },
        }
    }

    /// Graphiti `group_id` (`"owner"`, `"chief"`, or `"bot--<id>"`).
    ///
    /// Strictly matches `^[a-zA-Z0-9_-]+$` with zero colons so `graphiti_core` validation succeeds.
    #[must_use]
    pub fn graphiti_group_id(&self) -> Cow<'static, str> {
        match self {
            Self::Owner => Cow::Borrowed("owner"),
            Self::Chief => Cow::Borrowed("chief"),
            Self::Bot(id) => Cow::Owned(format!("bot--{}", id.as_str())),
        }
    }
}

impl fmt::Display for AgentScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_db_key())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn accepts_valid_agent_ids_at_boundaries() {
        let single = AgentId::new("a").expect("1-char id");
        assert_eq!(single.as_str(), "a");

        let max_32 = "a234567890-234567890-23456789012";
        assert_eq!(max_32.len(), 32);
        let id = AgentId::new(max_32).expect("32-char id");
        assert_eq!(id.as_str(), max_32);

        let hyphenated = AgentId::new("research-bot-01").expect("hyphenated id");
        assert_eq!(hyphenated.to_string(), "research-bot-01");
    }

    #[test]
    fn rejects_reserved_agent_ids() {
        for reserved in ["owner", "chief", "mine"] {
            let err = AgentId::new(reserved).expect_err("reserved name must fail");
            assert_eq!(
                err,
                AgentScopeError::ReservedName {
                    name: reserved.to_string()
                }
            );
        }
    }

    #[test]
    fn rejects_empty_too_long_and_invalid_chars() {
        assert_eq!(AgentId::new(""), Err(AgentScopeError::EmptyAgentId));

        let len_33 = "a".repeat(33);
        assert_eq!(
            AgentId::new(len_33),
            Err(AgentScopeError::TooLong { len: 33 })
        );

        for (bad, expected_ch) in [
            ("Owner", 'O'),
            ("bot_one", '_'),
            ("bot:one", ':'),
            ("bot one", ' '),
            ("bot/one", '/'),
        ] {
            assert_eq!(
                AgentId::new(bad),
                Err(AgentScopeError::InvalidChar { ch: expected_ch }),
                "expected invalid char for {bad:?}"
            );
        }
    }

    #[test]
    fn serde_deserialization_validates_agent_id() {
        let ok: AgentId = serde_json::from_str("\"coder-1\"").expect("valid serde id");
        assert_eq!(ok.as_str(), "coder-1");

        assert!(serde_json::from_str::<AgentId>("\"owner\"").is_err());
        assert!(serde_json::from_str::<AgentId>("\"chief\"").is_err());
        assert!(serde_json::from_str::<AgentId>("\"mine\"").is_err());
        assert!(serde_json::from_str::<AgentId>("\"Upper\"").is_err());
        assert!(serde_json::from_str::<AgentId>("\"\"").is_err());
    }

    #[test]
    fn db_keys_are_disjoint_and_roundtrip() {
        let scopes = [
            AgentScope::Owner,
            AgentScope::Chief,
            AgentScope::Bot(AgentId::new("alpha").unwrap()),
            AgentScope::Bot(AgentId::new("owner-helper").unwrap()),
            AgentScope::Bot(AgentId::new("chief-2").unwrap()),
        ];

        let mut db_keys = HashSet::new();
        for scope in &scopes {
            let key = scope.as_db_key();
            assert!(
                db_keys.insert(key.to_string()),
                "duplicate db key for {scope:?}"
            );
            let parsed = AgentScope::from_db_key(&key).expect("roundtrip db key");
            assert_eq!(&parsed, scope);
        }

        assert_eq!(AgentScope::Owner.as_db_key(), "owner");
        assert_eq!(AgentScope::Chief.as_db_key(), "chief");
        assert_eq!(
            AgentScope::Bot(AgentId::new("alpha").unwrap()).as_db_key(),
            "bot:alpha"
        );
    }

    #[test]
    fn from_db_key_rejects_malformed_and_reserved_bot_keys() {
        for bad in [
            "",
            "mine",
            "Owner",
            "bot:",
            "bot:owner",
            "bot:chief",
            "bot:mine",
            "bot:bad:colon",
            "bot:Upper",
            "bot--alpha",
            "other:alpha",
        ] {
            assert!(
                AgentScope::from_db_key(bad).is_err(),
                "expected db key {bad:?} to fail"
            );
        }
    }

    #[test]
    fn graphiti_group_ids_are_disjoint_and_colon_free() {
        let scopes = [
            AgentScope::Owner,
            AgentScope::Chief,
            AgentScope::Bot(AgentId::new("alpha").unwrap()),
            AgentScope::Bot(AgentId::new("web-crawler-9").unwrap()),
        ];

        let mut group_ids = HashSet::new();
        for scope in &scopes {
            let gid = scope.graphiti_group_id();
            assert!(!gid.is_empty());
            assert!(
                !gid.contains(':'),
                "graphiti group_id {gid:?} must not contain colons"
            );
            assert!(
                gid.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                "graphiti group_id {gid:?} must match ^[a-zA-Z0-9_-]+$"
            );
            assert!(
                group_ids.insert(gid.to_string()),
                "duplicate graphiti group_id {gid:?}"
            );
        }

        assert_eq!(AgentScope::Owner.graphiti_group_id(), "owner");
        assert_eq!(AgentScope::Chief.graphiti_group_id(), "chief");
        assert_eq!(
            AgentScope::Bot(AgentId::new("alpha").unwrap()).graphiti_group_id(),
            "bot--alpha"
        );
    }
}
