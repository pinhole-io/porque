# j.a.r.v.i.s

Standalone personal intelligence system: durable memory, turn harness, HTTP API, consolidation, and optional analytics. Execution of external agents/tools stays out of scope — Jarvis owns identity, memory, profile, goals, retrieval, and conversation policy.

**MSRV:** Rust 1.75 (`rust-version` in `Cargo.toml`)

## What ships today

| Layer | Status |
| --- | --- |
| Memory store (Postgres) | Implemented — migrations, CRUD, edges, contradictions, profile, goals |
| Retrieval pipeline | Implemented — semantic hints, Redis hints, lexical fallback, budget assembly, conflict resolution |
| Reinforcement | Implemented — `reinforce_pathway` updates importance and successor rows |
| Vector index | Implemented behind `MemoryVectorIndex` — `QdrantMemoryIndex` (default feature) or `NoopVectorIndex` |
| Stable character | Implemented — `jarvis::persona::STABLE_CHARACTER` from `prompts/stable_character.md` |
| HTTP service (`jarvisd`) | Implemented — sessions, turns, feedback, artifacts, admin consolidation |
| Turn harness | Implemented — mode detection, prompt assembly, superglue LLM, interaction memory writes |
| Consolidation | Implemented — nightly/weekly jobs, profile candidates, restructuring metrics |
| Training outbox | Implemented — Postgres outbox; optional ClickHouse drainer (`clickhouse` feature) |
| Artifacts | Implemented — Postgres metadata + content, HTTP CRUD |

## Crate layout

```text
j.a.r.v.i.s/
  Cargo.toml              # features: qdrant, server (default), clickhouse, scenario-harness
  src/
    bin/jarvisd.rs        # HTTP service
    app/                  # AppState wiring
    transport/http.rs     # embeddable axum router
    turn/                 # TurnEngine, feedback
    personality/          # mode detection, PromptHarness
    llm/                  # superglue wrapper
    consolidation/        # scheduler, pattern extract, restructuring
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

Use a **dedicated Jarvis database** (`JARVIS_DATABASE_URL` or `DATABASE_URL`).

## Quick start — HTTP service

```bash
cd j.a.r.v.i.s
export JARVIS_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
export OPENAI_API_KEY=sk-...
export JARVIS_TURNS_ENABLED=1

cargo run --bin jarvisd
```

Create a session and run a turn:

```bash
SESSION=$(curl -s -X POST http://127.0.0.1:8080/v1/sessions -H 'Content-Type: application/json' -d '{}' | jq -r .session_id)
curl -s -X POST "http://127.0.0.1:8080/v1/sessions/$SESSION/turns" \
  -H 'Content-Type: application/json' \
  -d '{"input":"What is Jarvis?"}' | jq .
```

Health:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/ready
```

## Quick start — full demo (recommended E2E)

Single in-process run through memory, turns, feedback, audit, artifacts, consolidation, and training outbox:

```bash
cd j.a.r.v.i.s
export JARVIS_DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
export OPENAI_API_KEY=sk-...
export JARVIS_TURNS_ENABLED=1

cargo run --example full_stack_demo
```

## Embed in another Rust project

Depend on the `jarvis` crate (path or published). Memory-only:

```toml
jarvis = { path = "../j.a.r.v.i.s", default-features = false, features = ["qdrant"] }
```

Full turn engine + HTTP router:

```toml
jarvis = { path = "../j.a.r.v.i.s" }
```

```rust
use std::sync::Arc;
use jarvis::app::AppState;
use jarvis::config::JarvisConfig;
use jarvis::transport::http;

let config = JarvisConfig::from_env()?;
let state = Arc::new(AppState::build(config).await?);
let router = http::router(state);
// mount `router` in your axum app
```

In-process turns without HTTP:

```rust
let state = AppState::build(config).await?;
let response = state.turn_engine.process_turn(session_id, request).await?;
```

## Cargo features

| Feature | Default | Purpose |
| --- | --- | --- |
| `qdrant` | yes | Qdrant vector index |
| `server` | yes | axum, superglue, `jarvisd` binary, turn harness |
| `clickhouse` | no | Drain training outbox to ClickHouse |
| `scenario-harness` | no | Scripted multi-turn memory demo |

Memory library only:

```bash
cargo test --no-default-features --features qdrant
```

## Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `JARVIS_DATABASE_URL` / `DATABASE_URL` | yes | Postgres (Jarvis schema) |
| `OPENAI_API_KEY` | for turns | superglue completions |
| `JARVIS_TURNS_ENABLED` | no (default `1`) | Disable LLM turns when `0` |
| `JARVIS_BIND_ADDR` | no | Default `127.0.0.1:8080` |
| `REDIS_URL` | no | Hot hints + warm cache |
| `QDRANT_URL` | no | Semantic index |
| `JARVIS_CONSOLIDATION_ENABLED` | no | Background nightly/weekly jobs |
| `JARVIS_ADMIN_ENABLED` | no | `/v1/admin/*` routes |
| `CLICKHOUSE_URL` | no | Training log sink (with `clickhouse` feature) |
| `JARVIS_GRAPHITI_URL` | no | Graphiti sidecar base URL (e.g. `http://127.0.0.1:8000`) |
| `JARVIS_GRAPHITI_MAX_FACTS` | no | Max graph facts in prompt (default `10`) |
| `JARVIS_GRAPHITI_INGEST_ENABLED` | no | Post-turn Graphiti ingest (default on when URL set) |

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
| Mode detection | `cargo run --example mode_detection_demo` | nothing |
| Prompt assembly (no LLM) | `cargo run --example prompt_assembly_demo` | nothing |
| Scripted scenario harness | `cargo run --example agent_scenario_demo --features scenario-harness` | Postgres |

## Optional Loom integration

Loom can still call into the memory library (`jarvis_retrieve`, prefetch). That path is optional — Jarvis does not require Loom. See [docs/loom-integration.md](docs/loom-integration.md).

## Tests

```bash
cargo fmt
cargo test
cargo test --no-default-features --features qdrant
```

Postgres integration (writes to your DB):

```bash
export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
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
