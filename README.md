# porque

Standalone personal intelligence system: durable memory, turn harness, HTTP API, consolidation, and optional analytics. Execution of external agents/tools stays out of scope — Porque owns identity, memory, profile, goals, retrieval, and conversation policy.

**MSRV:** Rust 1.100.1 (`rust-toolchain.toml` pins the channel)

Writing: [Do not let the memory system become an agent runner](https://blog.nyoung.dev/posts/memory-is-not-an-agent-runner/) · [An unproven idea is not a memory you retrieve later](https://blog.nyoung.dev/posts/an-unproven-idea-is-not-a-memory/) · [Agent memory is mostly a pile of small judgment calls](https://blog.nyoung.dev/posts/memory-is-a-pile-of-small-judgments/)

## What ships today

| Layer | Status |
| --- | --- |
| Memory store (Postgres) | Implemented — migrations, CRUD, edges, contradictions, profile, goals |
| Retrieval pipeline | Implemented — semantic hints, Redis hints, lexical fallback, budget assembly, conflict resolution |
| Reinforcement | Implemented — `reinforce_pathway` updates importance and successor rows |
| Vector index | Implemented behind `MemoryVectorIndex` — `QdrantMemoryIndex` (default feature) or `NoopVectorIndex` |
| Stable character | Implemented — `porque::persona::STABLE_CHARACTER` from `prompts/stable_character.md` |
| HTTP service (`porqued`) | Implemented — sessions, turns, feedback, artifacts, admin consolidation |
| Turn harness | Implemented — mode detection, prompt assembly, superglue LLM, interaction memory writes |
| Consolidation | Implemented — nightly/weekly jobs, profile candidates, restructuring metrics |
| Training outbox | Implemented — Postgres outbox; optional ClickHouse drainer (`clickhouse` feature) |
| Artifacts | Implemented — Postgres metadata + content, HTTP CRUD |
| Ideas engine | Implemented — `idea_runs` / `ideas` tables, bounded round loop, prior-work filter, fact wall |

## Crate layout

```text
porque/
  Cargo.toml              # features: qdrant, server (default), clickhouse, scenario-harness
  src/
    bin/porqued.rs        # HTTP service
    app/                  # AppState wiring
    transport/http.rs     # embeddable axum router
    turn/                 # TurnEngine, feedback
    personality/          # mode detection, PromptHarness
    llm/                  # superglue wrapper
    consolidation/        # scheduler, pattern extract, restructuring
    ideas/                # types, seams, engine, novelty filter, cross-scope slices, store
    artifacts/            # artifact store
    training/             # outbox, eval, optional ClickHouse
    audit/                # audit events
    memory/               # retrieval, reinforcement
    storage/              # Postgres, Redis, Qdrant
  migrations/             # memory + sessions/turns + artifacts + consolidation + training
  tests/                  # integration + evaluation fixtures
  docs/
```

## Prerequisites

From the monorepo root:

```bash
docker compose --profile infra up -d
```

Use a **dedicated Porque database** (`PORQUE_DATABASE_URL` or `DATABASE_URL`).

## Quick start — HTTP service

```bash
cd porque
export PORQUE_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
export OPENAI_API_KEY=sk-...
export PORQUE_TURNS_ENABLED=1

cargo run --bin porqued
```

Create a session and run a turn:

```bash
SESSION=$(curl -s -X POST http://127.0.0.1:8080/v1/sessions -H 'Content-Type: application/json' -d '{}' | jq -r .session_id)
curl -s -X POST "http://127.0.0.1:8080/v1/sessions/$SESSION/turns" \
  -H 'Content-Type: application/json' \
  -d '{"input":"What is Porque?"}' | jq .
```

Health:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/ready
```

## Quick start — full demo (recommended E2E)

Single in-process run through memory, turns, feedback, audit, artifacts, consolidation, and training outbox:

```bash
cd porque
export PORQUE_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
export OPENAI_API_KEY=sk-...
export PORQUE_TURNS_ENABLED=1

cargo run --example full_stack_demo
```

## Embed in another Rust project

Depend on the `porque` crate (path or published). Memory-only:

```toml
porque = { path = "../porque", default-features = false, features = ["qdrant"] }
```

Full turn engine + HTTP router:

```toml
porque = { path = "../porque" }
```

```rust
use std::sync::Arc;
use porque::app::AppState;
use porque::config::PorqueConfig;
use porque::transport::http;

let config = PorqueConfig::from_env()?;
let state = Arc::new(AppState::build(config).await?);
let router = http::router(state);
// mount `router` in your axum app
```

In-process turns without HTTP:

```rust
let state = AppState::build(config).await?;
let response = state.turn_engine.process_turn(session_id, request).await?;
```

## Ideas engine

`AppState::ideas_engine` creates an `IdeasEngine` from host-supplied `IdeaResearcher` and `IdeaTester` trait implementations. Porque holds no browser and no sandbox.

1. Decompose the topic from first principles into the real problem, constraints, assumptions, and independent facets.
2. In parallel, run 3 blind drafts, 1 memory draft, 3 global research passes, and 1 research job per facet.
3. Harvest surprising connections from every phase trace, then follow a spark only when a cheap novelty gate says it is remotely new.
4. Drop obvious, repeated, past-failed, or untestable drafts.
5. Check prior work for each remaining idea, keep closest links, and reject duplicates.
6. Test code ideas in the host sandbox and repeat up to 3 rounds, returning 3 to 5 ideas.

**Safety boundaries:**

- Cross-scope memory reads run only inside `ideas::slices` when `AgentScope::Owner` or `AgentScope::Chief` starts the run. `AgentScope::Bot(AgentId)` runs read only that bot's scope.
- Unproven ideas stay in Postgres (`idea_runs` and `ideas`), never in Qdrant, and `persist_distilled_fact` skips facts that closely match unproven ideas.
- Real embeddings are required. `PORQUE_EMBEDDER=lexical` stops an ideas run with an error.
- Startup marks active runs as `interrupted`.

**Default limits (`IdeasEngineConfig`):**

| Field | Default | Limit |
| --- | --- | --- |
| `max_rounds` | `3` | Maximum research and filter rounds per run |
| `max_model_calls` | `400` | Model call budget per run |
| `max_prior_work_per_round` | `25` | Candidates sent to prior-work check per round |
| `max_tests_per_round` | `8` | Code candidates tested per round |
| `max_parallel_jobs` | `25` | In-flight drafts, embeddings, prior-work, and tests |
| `max_parallel_research` | `8` | In-flight Charlotte research graphs |
| `max_facets` | `8` | Decomposition facets researched in parallel |
| `max_sparks_per_round` | `8` | Harvested cross-trace connections per round |
| `max_spark_followups_per_round` | `4` | Extra research jobs for thin sparks |
| `max_spark_depth` | `1` | Follow-up hops from a spark investigation |
| `min_final_ideas` | `3` | Minimum selected ideas target |
| `max_final_ideas` | `5` | Maximum selected ideas per run |
| `test_timeout_secs` | `60` | Per-test timeout in seconds |

## Cargo features

| Feature | Default | Purpose |
| --- | --- | --- |
| `qdrant` | yes | Qdrant vector index |
| `server` | yes | axum, superglue, `porqued` binary, turn harness |
| `clickhouse` | no | Drain training outbox to ClickHouse |
| `scenario-harness` | no | Scripted multi-turn memory demo |

Memory library only:

```bash
cargo test --no-default-features --features qdrant
```

## Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `PORQUE_DATABASE_URL` / `DATABASE_URL` | yes | Postgres (Porque schema) |
| `OPENAI_API_KEY` | for turns | superglue completions |
| `PORQUE_TURNS_ENABLED` | no (default `1`) | Disable LLM turns when `0` |
| `PORQUE_BIND_ADDR` | no | Default `127.0.0.1:8080` |
| `REDIS_URL` | no | Hot hints + warm cache |
| `QDRANT_URL` | no | Semantic index |
| `QDRANT_DIMS` | no | Vector dimensions (default `1536`) |
| `PORQUE_EMBEDDER` | no | `lexical` or `openai` |
| `PORQUE_EMBEDDING_MODEL` | no | Embedding model; for example, `openai:text-embedding-3-small` |
| `PORQUE_CONSOLIDATION_ENABLED` | no | Background nightly/weekly jobs |
| `PORQUE_ADMIN_ENABLED` | no | `/v1/admin/*` routes |
| `CLICKHOUSE_URL` | no | Training log sink (with `clickhouse` feature) |
| `PORQUE_GRAPHITI_URL` | no | Graphiti sidecar base URL (e.g. `http://127.0.0.1:18000`) |
| `PORQUE_GRAPHITI_MAX_FACTS` | no | Max graph facts in prompt (default `10`) |
| `PORQUE_GRAPHITI_INGEST_ENABLED` | no | Post-turn Graphiti ingest (default on when URL set) |

Changing `PORQUE_EMBEDDING_MODEL` or `QDRANT_DIMS` requires a Qdrant re-index.

## Examples

| Example | Command | Needs |
| --- | --- | --- |
| **Full stack E2E (recommended)** | `cargo run --example full_stack_demo` | Postgres + `OPENAI_API_KEY` |
| Memory layer walkthrough | `cargo run --example memory_layer_demo` | Postgres |
| Qdrant collection bootstrap | `cargo run --example qdrant_bootstrap_demo` | Qdrant |
| Offline retrieval helpers | `cargo run --example offline_helpers_demo` | nothing |
| In-process turn harness | `cargo run --example turn_harness_demo` | Postgres + `OPENAI_API_KEY` |
| Embed HTTP router | `cargo run --example embed_http_demo` | Postgres |
| Artifact store | `cargo run --example artifact_demo` | Postgres |
| Consolidation jobs | `cargo run --example consolidation_demo` | Postgres |
| Prompt assembly (no LLM) | `cargo run --example prompt_assembly_demo` | nothing |
| Scripted scenario harness | `cargo run --example agent_scenario_demo --features scenario-harness` | Postgres |

## Tests

```bash
cargo fmt
cargo test
cargo test --no-default-features --features qdrant
```

Postgres integration (writes to your DB):

```bash
export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/porque
cargo test --test integration_memory -- --ignored --nocapture
```

## Documentation

| Doc | Topic |
| --- | --- |
| [docs/README.md](docs/README.md) | Reading order |
| [docs/architecture.md](docs/architecture.md) | Service boundaries |
| [docs/memory-runbook.md](docs/memory-runbook.md) | Memory APIs and ops |
| [docs/personality-and-turns.md](docs/personality-and-turns.md) | Prompt assembly and turns |
| [docs/graphiti-integration.md](docs/graphiti-integration.md) | Optional Graphiti sidecar |
| [docs/implementation-roadmap.md](docs/implementation-roadmap.md) | Original phased plan |

## License

MIT
