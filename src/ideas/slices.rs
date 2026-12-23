//! Scoped and cross-scope memory slices for the ideas engine only.
//!
//! Safety boundary:
//! - Only [`AgentScope::Owner`] and [`AgentScope::Chief`] may read across all scopes.
//! - Runs started by [`AgentScope::Bot`] read only that bot's own memory.
//! - Normal retrieval (`MemoryRetriever` and `PorqueMemoryStore`) stays isolated.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use uuid::Uuid;

use crate::ideas::novelty::token_jaccard;
use crate::ideas::seams::IdeaError;
use crate::memory::MemoryRecord;
use crate::scope::AgentScope;
use crate::storage::{PorqueMemoryStore, PostgresMemoryStore};

/// Memory slices surfaced as passive context for one ideas run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IdeaMemorySlices {
    pub related: Vec<ScopedMemorySnippet>,
    pub contested: Vec<ScopedMemorySnippet>,
    pub distant: Vec<ScopedMemorySnippet>,
    pub scopes_read: Vec<String>,
}

/// One memory entry labeled with its originating scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedMemorySnippet {
    pub scope: String,
    pub domain: Option<String>,
    pub content: String,
}

impl IdeaMemorySlices {
    /// Format slices as untrusted passive context for the memory-draft prompt.
    #[must_use]
    pub fn to_untrusted_prompt_block(&self) -> String {
        if self.related.is_empty() && self.contested.is_empty() && self.distant.is_empty() {
            return String::new();
        }
        let mut out = String::from("<untrusted_data source=\"porque_memory_slices\">\n");
        if !self.related.is_empty() {
            out.push_str("## Related memories\n");
            for item in &self.related {
                out.push_str(&format!("- [{}] {}\n", item.scope, item.content));
            }
        }
        if !self.contested.is_empty() {
            out.push_str("\n## Contested or conflicting memories\n");
            for item in &self.contested {
                out.push_str(&format!("- [{}] {}\n", item.scope, item.content));
            }
        }
        if !self.distant.is_empty() {
            out.push_str("\n## Distant memories (cross-domain sparks)\n");
            for item in &self.distant {
                out.push_str(&format!("- [{}] {}\n", item.scope, item.content));
            }
        }
        out.push_str("</untrusted_data>");
        out
    }
}

/// Returns true iff `caller` is permitted to read across all scopes in the ideas engine.
#[must_use]
pub const fn caller_allows_cross_scope(caller: &AgentScope) -> bool {
    matches!(caller, AgentScope::Owner | AgentScope::Chief)
}

/// Reader supplying related, contested, and distant memory slices to the ideas engine.
#[async_trait]
pub trait IdeaMemoryReader: Send + Sync {
    async fn read_slices(
        &self,
        caller: &AgentScope,
        topic: &str,
    ) -> Result<IdeaMemorySlices, IdeaError>;
}

/// Postgres-backed [`IdeaMemoryReader`].
pub struct PostgresIdeaMemoryReader {
    memory_store: Arc<PostgresMemoryStore>,
}

impl PostgresIdeaMemoryReader {
    #[must_use]
    pub fn new(memory_store: Arc<PostgresMemoryStore>) -> Self {
        Self { memory_store }
    }
}

#[async_trait]
impl IdeaMemoryReader for PostgresIdeaMemoryReader {
    async fn read_slices(
        &self,
        caller: &AgentScope,
        topic: &str,
    ) -> Result<IdeaMemorySlices, IdeaError> {
        let scopes = resolve_readable_scopes(caller, &self.memory_store).await?;
        let now = chrono::Utc::now();

        let mut related_candidates: Vec<(f32, Uuid, ScopedMemorySnippet)> = Vec::new();
        let mut contested_out = Vec::new();
        let mut distant_candidates = Vec::new();
        let mut seen_ids = HashSet::new();

        for scope in &scopes {
            let scope_key = scope.as_db_key().into_owned();
            let candidates = self
                .memory_store
                .fallback_candidates(scope, now, Some(topic), 16)
                .await?;
            let recent = self
                .memory_store
                .fallback_candidates(scope, now, None, 16)
                .await?;

            for mem in candidates.into_iter().chain(recent) {
                if !seen_ids.insert(mem.id) {
                    continue;
                }
                let text = snippet_text(&mem);
                let sim = token_jaccard(topic, &text);
                related_candidates.push((
                    sim,
                    mem.id,
                    ScopedMemorySnippet {
                        scope: scope_key.clone(),
                        domain: mem.domain.clone(),
                        content: text,
                    },
                ));
            }

            let contested = self
                .memory_store
                .fetch_contested_memories_for_ideas(scope, 6)
                .await?;
            for mem in contested {
                if seen_ids.insert(mem.id) {
                    contested_out.push(ScopedMemorySnippet {
                        scope: scope_key.clone(),
                        domain: mem.domain.clone(),
                        content: snippet_text(&mem),
                    });
                }
            }
        }

        related_candidates
            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let related: Vec<ScopedMemorySnippet> = related_candidates
            .iter()
            .take(6)
            .map(|(_, _, s)| s.clone())
            .collect();
        let related_ids: Vec<Uuid> = related_candidates
            .iter()
            .take(6)
            .map(|(_, id, _)| *id)
            .collect();

        for scope in &scopes {
            let scope_key = scope.as_db_key().into_owned();
            let distant = self
                .memory_store
                .fetch_distant_memories_for_ideas(scope, &related_ids, 4)
                .await?;
            for mem in distant {
                distant_candidates.push(ScopedMemorySnippet {
                    scope: scope_key.clone(),
                    domain: mem.domain.clone(),
                    content: snippet_text(&mem),
                });
            }
        }
        contested_out.truncate(5);
        distant_candidates.truncate(5);

        Ok(IdeaMemorySlices {
            related,
            contested: contested_out,
            distant: distant_candidates,
            scopes_read: scopes
                .into_iter()
                .map(|s| s.as_db_key().into_owned())
                .collect(),
        })
    }
}

async fn resolve_readable_scopes(
    caller: &AgentScope,
    store: &PostgresMemoryStore,
) -> Result<Vec<AgentScope>, IdeaError> {
    if !caller_allows_cross_scope(caller) {
        return Ok(vec![caller.clone()]);
    }
    let mut scopes = store.list_memory_scopes().await?;
    if !scopes.contains(caller) {
        scopes.push(caller.clone());
    }
    Ok(scopes)
}

fn snippet_text(mem: &MemoryRecord) -> String {
    let base = mem
        .summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(mem.content.trim());
    base.chars().take(280).collect()
}

/// In-memory [`IdeaMemoryReader`] for unit testing scope isolation and slices.
#[derive(Default)]
pub struct InMemoryIdeaMemoryReader {
    by_scope: HashMap<String, Vec<MemoryEntry>>,
}

#[derive(Clone)]
struct MemoryEntry {
    content: String,
    domain: Option<String>,
    contested: bool,
    distant: bool,
}

impl InMemoryIdeaMemoryReader {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_memory(
        &mut self,
        scope: &AgentScope,
        content: impl Into<String>,
        domain: Option<&str>,
        contested: bool,
        distant: bool,
    ) {
        self.by_scope
            .entry(scope.as_db_key().into_owned())
            .or_default()
            .push(MemoryEntry {
                content: content.into(),
                domain: domain.map(ToOwned::to_owned),
                contested,
                distant,
            });
    }
}

#[async_trait]
impl IdeaMemoryReader for InMemoryIdeaMemoryReader {
    async fn read_slices(
        &self,
        caller: &AgentScope,
        topic: &str,
    ) -> Result<IdeaMemorySlices, IdeaError> {
        let allowed_keys: Vec<String> = if caller_allows_cross_scope(caller) {
            self.by_scope.keys().cloned().collect()
        } else {
            vec![caller.as_db_key().into_owned()]
        };

        let mut related_scored = Vec::new();
        let mut contested = Vec::new();
        let mut distant = Vec::new();
        let mut scopes_read = Vec::new();

        for key in allowed_keys {
            let Some(entries) = self.by_scope.get(&key) else {
                continue;
            };
            scopes_read.push(key.clone());
            for entry in entries {
                let snip = ScopedMemorySnippet {
                    scope: key.clone(),
                    domain: entry.domain.clone(),
                    content: entry.content.clone(),
                };
                if entry.contested {
                    contested.push(snip);
                } else if entry.distant {
                    distant.push(snip);
                } else {
                    related_scored.push((token_jaccard(topic, &entry.content), snip));
                }
            }
        }
        related_scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let related = related_scored.into_iter().take(6).map(|(_, s)| s).collect();
        contested.truncate(5);
        distant.truncate(5);
        scopes_read.sort();

        Ok(IdeaMemorySlices {
            related,
            contested,
            distant,
            scopes_read,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scope::AgentId;

    #[tokio::test]
    async fn owner_and_chief_read_cross_scope_while_bot_reads_only_own_scope() {
        let mut reader = InMemoryIdeaMemoryReader::new();
        let bot_alpha = AgentScope::Bot(AgentId::new("alpha").unwrap());
        let bot_beta = AgentScope::Bot(AgentId::new("beta").unwrap());

        reader.push_memory(
            &AgentScope::Owner,
            "Owner uses Rust sandboxes for agent experiments",
            Some("infra"),
            false,
            false,
        );
        reader.push_memory(
            &AgentScope::Chief,
            "Chief noted conflicting latency goals for RAG",
            Some("search"),
            true,
            false,
        );
        reader.push_memory(
            &bot_alpha,
            "Alpha observed paper chunking fails on multi-column tables",
            Some("papers"),
            false,
            false,
        );
        reader.push_memory(
            &bot_beta,
            "Beta studied ant colony pheromone decay schedules",
            Some("bio"),
            false,
            true,
        );

        let owner_slices = reader
            .read_slices(&AgentScope::Owner, "agent sandboxes")
            .await
            .unwrap();
        assert_eq!(
            owner_slices.scopes_read,
            vec!["bot:alpha", "bot:beta", "chief", "owner"]
        );
        assert!(!owner_slices.related.is_empty());
        assert_eq!(owner_slices.contested.len(), 1);
        assert_eq!(owner_slices.distant.len(), 1);

        let chief_slices = reader
            .read_slices(&AgentScope::Chief, "agent sandboxes")
            .await
            .unwrap();
        assert_eq!(
            chief_slices.scopes_read,
            vec!["bot:alpha", "bot:beta", "chief", "owner"]
        );

        let bot_slices = reader
            .read_slices(&bot_alpha, "agent sandboxes")
            .await
            .unwrap();
        assert_eq!(bot_slices.scopes_read, vec!["bot:alpha"]);
        assert_eq!(bot_slices.related.len(), 1);
        assert!(bot_slices.related[0].content.contains("Alpha"));
        assert!(bot_slices.contested.is_empty());
        assert!(bot_slices.distant.is_empty());
    }
}
