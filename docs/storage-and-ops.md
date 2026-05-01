# Storage And Operations

Jarvis storage has four roles: source of truth, semantic retrieval, hot working
memory, and append-only analytics/training. Keep these roles separate even when
the first implementation starts small.

## Storage Systems

| System | Role | First use |
| --- | --- | --- |
| Postgres | Source of truth | sessions, turns, memories, profile, goals, artifacts |
| Qdrant | Semantic index | memory and artifact search |
| Redis | Hot state | active session context, profile cache, working memory |
| ClickHouse | Append-only analytics | training log, audit analytics, quality metrics |

Postgres owns truth. Qdrant, Redis, and ClickHouse can be rebuilt or replayed
from source records where practical.

## Postgres

Postgres stores durable Jarvis state:

- Sessions and turns.
- User profile versions.
- Memories and memory edges.
- Contradictions.
- Goals.
- Artifact metadata.
- Retrieval logs.
- Feedback signals.
- Outbox records for async indexing or analytics writes.

Implementation requirements:

- Use migrations from the first crate skeleton.
- Prefer typed ids and explicit enum mappings in Rust.
- Store profile versions immutably.
- Store supersession relationships instead of destructive updates for memories,
  artifacts, and profiles.
- Add updated timestamps only where mutation is expected.

## Qdrant

Qdrant indexes memories and artifacts for semantic retrieval.

Index records should include:

- Source kind: memory or artifact.
- Source id.
- Memory type or artifact type.
- Project tags.
- Domain.
- Validity metadata needed for prefiltering.
- Embedding model and version.

Jarvis should tolerate Qdrant being unavailable by falling back to Postgres text
search or recent-context-only behavior, depending on the request.

## Redis

Redis stores hot, rebuildable state:

- Active session working memory.
- Current profile cache.
- Recent turn summaries.
- Active goals cache.
- Short-lived retrieval context.
- Rate-limit or deduplication keys if needed.

Redis data must not be the only copy of durable memory. If Redis is lost,
Jarvis should rebuild hot state from Postgres and continue with slower
retrieval.

## ClickHouse

ClickHouse stores high-volume append-only records:

- Training logs.
- Audit analytics.
- Retrieval quality measurements.
- Feedback trends.
- Consolidation health metrics.

ClickHouse should not be required for a local Phase 1 conversation turn unless
the feature flag is enabled. When unavailable, write to an outbox or log a
degraded analytics state without losing the user turn.

## Write Path

```mermaid
flowchart TD
    turn[Completed Turn] --> pg[(Postgres)]
    pg --> outbox[Outbox]
    outbox --> qdrant[(Qdrant)]
    outbox --> redis[(Redis)]
    outbox --> clickhouse[(ClickHouse)]
```

The first write is to Postgres. Indexing, caching, and analytics are downstream
effects. Use an outbox when cross-store consistency matters.

## Read Path

```mermaid
flowchart TD
    request[Turn Request] --> redis[(Redis)]
    request --> qdrant[(Qdrant)]
    qdrant --> postgres[(Postgres)]
    redis --> context[Context Packet]
    postgres --> context
    context --> harness[Prompt Harness]
```

Read from Redis for hot context, Qdrant for candidates, and Postgres for
authoritative enrichment. Do not trust Qdrant payloads as the full source of
truth.

## Security And Trust

Security-critical decisions should be represented in code and audit data, not
only in prompt text.

Autonomy levels:

| Level | Meaning |
| --- | --- |
| 0 | Suggest only |
| 1 | Simple reversible tasks, confirm complex tasks |
| 2 | Most tasks, flag risky tasks |
| 3 | Fully autonomous with audit log |

Each domain can have its own autonomy level. Consequential actions require
domain classification before delegation.

Sensitive context categories should never enter memory without explicit user
action:

- Credentials.
- Financial information.
- Health information.
- Private messages not directed at Jarvis.
- Secrets or tokens.

## Audit Log

Audit records should include:

- Action type.
- Description.
- Domain.
- Loom task id, if any.
- Autonomy level.
- Whether the user confirmed.
- Outcome.
- Reversibility.
- Reversal timestamp.
- Source turn id.

The SDD places audit data in ClickHouse. For operational safety, store the
canonical audit event in Postgres or an append-only durable log first, then copy
to ClickHouse for analytics.

## Migrations

Migration rules:

- Schema changes must be forward-only unless the crate is still pre-production.
- Backfills should be idempotent.
- Qdrant collection rebuilds should be scripted and safe to rerun.
- Redis schema changes should tolerate missing old keys.
- ClickHouse analytics schema changes should preserve historical partitions
  unless a deliberate reset is approved.

## Degraded Modes

| Failure | Behavior |
| --- | --- |
| Loom unavailable | Conversation continues; execution requests become queued or failed task references |
| Postgres unavailable | Reject stateful turns; health is not ready |
| Qdrant unavailable | Fall back to Postgres text/recent context |
| Redis unavailable | Rebuild hot context from Postgres; expect higher latency |
| ClickHouse unavailable | Queue analytics/training writes or mark analytics degraded |
| `superglue` or model provider unavailable | Queue retryable turns only if the transport supports it; otherwise return a clear failure |

Do not silently answer with missing memory unless the response is clearly marked
as degraded where it matters.

## Observability

Minimum metrics:

- Turn latency.
- Retrieval latency.
- Model latency.
- `superglue` request failures.
- Loom delegation latency.
- Retrieval candidate count.
- Retrieval miss count.
- Correction rate by domain.
- Mode detection distribution.
- Profile version changes.
- Consolidation job success and failure.

Minimum traces:

- Turn id.
- Session id.
- Mode.
- Profile version.
- Retrieval query id.
- Loom task id.
- Restructuring state.

## Backups And Rollback

Required rollback surfaces:

- User profile version rollback.
- Artifact version rollback.
- Memory supersession chain inspection.
- Behavior unlearning for explicit corrections.
- Weekly database snapshot once real data exists.

## Open Decisions

- Whether audit canonical storage is Postgres, ClickHouse, or both with Postgres
  as the durable source.
- Whether object storage is required before artifact implementation.
- Whether Qdrant payloads duplicate enough metadata for filtering or only store
  ids and minimal tags.
- Which operational stack collects metrics and traces.
