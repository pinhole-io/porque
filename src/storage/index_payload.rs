//! Canonical Qdrant / outbox JSON shape for indexed memories (`embedding`, `agent_id`, source metadata).

use serde_json::{json, Value};
use uuid::Uuid;

use crate::memory::MemoryType;
use crate::scope::AgentScope;
use crate::PorqueMemoryError;

fn value_as_f64_array(v: &Value) -> Result<Vec<f64>, PorqueMemoryError> {
    let arr = v
        .as_array()
        .ok_or_else(|| PorqueMemoryError::InvalidState("embedding must be JSON array".into()))?;
    if arr.is_empty() {
        return Err(PorqueMemoryError::InvalidState(
            "embedding array is empty".into(),
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, tv) in arr.iter().enumerate() {
        match tv.as_f64() {
            Some(f) => out.push(f),
            None => {
                return Err(PorqueMemoryError::InvalidState(format!(
                    "embedding[{i}] is not a number",
                )));
            }
        }
    }
    Ok(out)
}

/// Merge caller JSON with canonical fields expected by indexing and downstream Qdrant consumers.
///
/// Requires a top-level **`embedding`** key (already present in callers that enqueue) and stamps
/// **`agent_id`** from `scope` unconditionally (overwriting any caller-supplied `"agent_id"`).
/// Optional `embedding_model_id` and `embedding_model_version` default to `"unspecified"` when missing.
pub fn finalize_memory_qdrant_payload(
    scope: &AgentScope,
    payload: Value,
    memory_id: Uuid,
    memory_type: &MemoryType,
) -> Result<Value, PorqueMemoryError> {
    let mut root = match payload {
        Value::Object(m) => m,
        _ => {
            return Err(PorqueMemoryError::InvalidState(
                "qdrant_payload must be a JSON object".into(),
            ))
        }
    };

    let embed_val = root
        .get("embedding")
        .ok_or_else(|| {
            PorqueMemoryError::InvalidState(
                "qdrant_payload.embedding required when enqueue_index is true".into(),
            )
        })?
        .clone();
    let _checked = value_as_f64_array(&embed_val)?;

    root.insert(
        "agent_id".into(),
        Value::String(scope.as_db_key().into_owned()),
    );
    root.insert("source_kind".into(), json!("memory"));
    root.insert("source_id".into(), Value::String(memory_id.to_string()));
    root.insert(
        "memory_type".into(),
        Value::String(memory_type.as_str().to_string()),
    );

    root.entry("embedding_model_id".to_string())
        .or_insert_with(|| json!("unspecified"));

    root.entry("embedding_model_version".to_string())
        .or_insert_with(|| json!("unspecified"));

    Ok(Value::Object(root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scope::AgentId;
    use serde_json::json;

    #[test]
    fn merges_canonical_memory_fields_and_injects_agent_id() {
        let payload = json!({
            "embedding": [0.1, 0.2, -0.3],
            "embedding_model_id": "text-embedding-3-small",
            "embedding_model_version": "1",
            "notes": "x",
            "agent_id": "spoofed"
        });
        let mid = Uuid::new_v4();
        let scope = AgentScope::Bot(AgentId::new("alpha").unwrap());
        let out = finalize_memory_qdrant_payload(&scope, payload, mid, &MemoryType::Fact).unwrap();
        assert_eq!(out["agent_id"], json!("bot:alpha"));
        assert_eq!(out["source_kind"], json!("memory"));
        assert_eq!(out["memory_type"], json!("fact"));
        assert_eq!(out["source_id"], json!(mid.to_string()));
        assert_eq!(out["embedding_model_version"], json!("1"));
        assert!(out.as_object().unwrap().contains_key("embedding"));
        assert!(out.as_object().unwrap().contains_key("notes"));
    }
}
