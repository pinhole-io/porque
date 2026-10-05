# Graphiti integration

Porque can use [Graphiti](https://github.com/getzep/graphiti) as an optional **sidecar** for
entity-relationship context. Postgres remains the source of truth for profile, goals, patterns,
turns, and restructuring policy.

## Responsibility split

| Concern | Porque (Postgres/Qdrant) | Graphiti (Neo4j) |
| --- | --- | --- |
| User profile & patterns | yes | no |
| Goals & restructuring | yes | no |
| Persona & turn policy | yes | no |
| Entity/fact graph | partial (memory rows) | yes (extracted graph) |
| Hybrid graph traversal | no | yes |

## Local infrastructure

From `projects/porque/`:

```bash
export OPENAI_API_KEY=sk-...   # required for Graphiti episode extraction
make infra-up
```

This starts Postgres, Redis, Qdrant, Neo4j (`:7474` / `:7687`), and Graphiti (`:18000` on the host).

Verify Graphiti:

```bash
curl -s http://127.0.0.1:18000/healthcheck
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORQUE_GRAPHITI_URL` | unset | When set, enables HTTP client (e.g. `http://127.0.0.1:18000`) |
| `PORQUE_GRAPHITI_MAX_FACTS` | `10` | Max facts injected into the turn prompt |
| `PORQUE_GRAPHITI_INGEST_ENABLED` | `true` when URL set | Post-turn episode ingest |
| `PORQUE_GRAPHITI_TIMEOUT_MS` | `5000` | Read / healthcheck timeout |
| `PORQUE_GRAPHITI_INGEST_TIMEOUT_MS` | `15000` | Ingest HTTP timeout |

Unset `PORQUE_GRAPHITI_URL` for zero behavior change (noop client).

## Turn flow

1. **Read (parallel with Porque retrieval):** `POST /get-memory` with `group_id = session_id`.
2. **Prompt:** facts rendered under `### Graph context` after Porque memory, before restructuring.
3. **Write (async):** after turn persistence, `POST /messages` with idempotent UUIDs
   `{turn_id}-user` and `{turn_id}-assistant`.

Graphiti failures degrade gracefully — turns still complete; `context_snapshot` records
`graphiti_degraded` when read fails.

## Readiness

When `PORQUE_GRAPHITI_URL` is set, `GET /ready` also checks Graphiti `/healthcheck`.
If Graphiti is configured but unhealthy, readiness returns `503`.

## Manual API examples

Search (same shape Porque uses internally):

```bash
curl -s -X POST http://127.0.0.1:18000/get-memory \
  -H 'Content-Type: application/json' \
  -d '{
    "group_id": "00000000-0000-0000-0000-000000000001",
    "max_facts": 5,
    "center_node_uuid": null,
    "messages": [
      {"content": "My project uses Restate.", "role_type": "user", "role": "user"}
    ]
  }'
```

Ingest:

```bash
curl -s -X POST http://127.0.0.1:18000/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "group_id": "00000000-0000-0000-0000-000000000001",
    "messages": [
      {
        "uuid": "00000000-0000-0000-0000-000000000002-user",
        "content": "My project uses Restate.",
        "role_type": "user",
        "role": "user"
      },
      {
        "uuid": "00000000-0000-0000-0000-000000000002-assistant",
        "content": "Noted — Restate for orchestration.",
        "role_type": "assistant",
        "role": "assistant"
      }
    ]
  }'
```

## Tests

```bash
# Unit tests (default)
cargo test

# Integration (requires make infra-up)
export PORQUE_GRAPHITI_URL=http://127.0.0.1:18000
cargo test --test graphiti_integration -- --ignored --nocapture
```
