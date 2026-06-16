# j.a.r.v.i.s

Rust library for **Jarvis memory**: durable state in Postgres, optional Redis hot hints and warm-path caches, pluggable semantic search (Qdrant by default), deterministic retrieval over facts / interactions / patterns, reinforcement, and index outbox draining.

Jarvis is the personal intelligence layer in [thestack](../): it owns identity, memory, profile, goals, retrieval, and conversation policy. Execution (agents, tools, workflows) stays in [Loom](../loom/).

**MSRV:** Rust 1.75 (`rust-version` in `Cargo.toml`)

## What ships today

| Layer | Status |
| --- | --- |
| Memory store (Postgres) | Implemented — migrations, CRUD, edges, contradictions, profile, goals |
| Retrieval pipeline | Implemented — semantic hints, Redis hints, lexical fallback, budget assembly, conflict resolution |
| Reinforcement | Implemented — `reinforce_pathway` updates importance and successor rows |
| Vector index | Implemented behind `MemoryVectorIndex` — `QdrantMemoryIndex` (default feature) or `NoopVectorIndex` |
| Stable character | Implemented — `jarvis::persona::STABLE_CHARACTER` from `prompts/stable_character.md` |
| Loom integration | Partial — memory + persona wired into Loki chat; full `loom_client` deferred |
| Turn harness / transport / service binary | Roadmap — see [docs/implementation-roadmap.md](docs/implementation-roadmap.md) |

## Boundary with Loom

Jarvis decides **what, why, who, and when**. Loom decides **how** (agent execution, tool runs, durable workflows).

```text
User input → Jarvis (memory, profile, retrieval, judgment)
                    ↓
              Loom (Restate, HTTP, Loki gRPC, Sandy tools)
```

See [docs/architecture.md](docs/architecture.md) and [docs/loom-integration.md](docs/loom-integration.md).

## Crate layout

```text
j.a.r.v.i.s/
  Cargo.toml              # crate `jarvis`; feature `qdrant` on by default
  migrations/             # sqlx migrations (memories, edges, contradictions, profile, goals, …)
  prompts/                # immutable stable character source
  src/
    lib.rs                # run_memory_migrations
    memory/               # domain types, retrieval, reinforcement, prompt markdown
    persona.rs            # STABLE_CHARACTER
    storage/              # Postgres, Redis, Qdrant, outbox, noop backends for tests
    scenario_harness.rs   # scripted multi-turn demo (feature `scenario-harness`)
  examples/               # memory_layer_demo, qdrant_bootstrap_demo, agent_scenario_demo, …
  tests/                  # integration_memory (Postgres, #[ignore] by default)
  docs/                   # design docs, runbook, roadmap
```

## Prerequisites

From the monorepo root, start shared infra:

```bash
docker compose --profile infra up -d
```

That brings up Postgres (with a `jarvis` database via [scripts/postgres-init.sh](../scripts/postgres-init.sh)), Redis, and Qdrant (REST `:6333`, gRPC `:6334`).

Use a **dedicated Jarvis database** — not Loom’s — so `_sqlx_migrations` does not collide between crates.

## Quick start

```bash
cd j.a.r.v.i.s
export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis

cargo test
cargo run --example memory_layer_demo
```

Optional:

```bash
export REDIS_URL=redis://127.0.0.1:6379/
export QDRANT_URL=http://127.0.0.1:6334
export QDRANT_COLLECTION=jarvis_mem_demo
export QDRANT_DIMS=4
```

Run migrations from your app (same pattern as Loom):

```rust
jarvis::run_memory_migrations(&pool).await?;
```

### Cargo features

| Feature | Default | Purpose |
| --- | --- | --- |
| `qdrant` | yes | Pulls in `qdrant-client` and `QdrantMemoryIndex` |
| `scenario-harness` | no | Scripted multi-turn demo shared with Loom’s `loki_jarvis_memory_turn` example |

Minimal build without Qdrant:

```bash
cargo test --no-default-features
```

## Retrieval at a glance

`MemoryRetriever::retrieve` assembles prompt context:

1. Optional latest **user profile** and **active goals** (Postgres, with optional Redis warm cache)
2. Optional **semantic** candidate ids (`MemoryVectorIndex::search_similar`)
3. Optional **Redis hints** (`jarvis:hint:{key}`)
4. Postgres hydration + **lexical fallback** when sparse
5. Filter superseded / non-stable rows, score, resolve pattern conflicts and active contradictions
6. **`prioritize_within_budget`** and persist `retrieval_log`

Returned `RetrievalOutput` includes ranked memory items plus profile and goal snapshots. Format for prompts with `format_retrieval_output_markdown`.

Operational detail: [docs/memory-runbook.md](docs/memory-runbook.md). Design: [docs/memory-system.md](docs/memory-system.md).

## Examples

| Example | Command |
| --- | --- |
| Full memory walkthrough | `cargo run --example memory_layer_demo` |
| Qdrant collection bootstrap | `cargo run --example qdrant_bootstrap_demo` |
| Offline helpers (no DB) | `cargo run --example offline_helpers_demo` |
| Scripted scenario harness | `cargo run --example agent_scenario_demo --features scenario-harness` |

## Integration with Loom

When **`JARVIS_DATABASE_URL`** is set on the Loom worker, Loki chat prefetches Jarvis memory each turn and merges ranked markdown into the system prompt. **`jarvis_retrieve`** / **`jarvis_reinforce`** tools register when the DB connects.

See [loom/README.md § Jarvis memory](../loom/README.md#jarvis-memory-loki-tools--demo) for env vars (`LOKI_JARVIS_*`, `JARVIS_LOKI_GOAL_LIMIT`, embedder settings, etc.).

One-turn demo from `loom/`:

```bash
export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
export OPENAI_API_KEY=sk-...
cargo run --example loki_jarvis_memory_turn --features jarvis-example
```

## Tests

```bash
cd j.a.r.v.i.s
cargo fmt
cargo test
cargo test --no-default-features
```

Postgres integration (writes to your DB):

```bash
export DATABASE_URL=postgres://postgres:postgres@127.0.0.1:5432/jarvis
cargo test --test integration_memory -- --ignored --nocapture
```

## Documentation

| Doc | Topic |
| --- | --- |
| [docs/README.md](docs/README.md) | Reading order and repo reality |
| [docs/architecture.md](docs/architecture.md) | Service boundaries and runtime components |
| [docs/memory-system.md](docs/memory-system.md) | Memory types, retrieval rules, consolidation |
| [docs/memory-runbook.md](docs/memory-runbook.md) | **Implemented crate** — APIs, degraded modes, ops |
| [docs/personality-and-turns.md](docs/personality-and-turns.md) | Prompt assembly and turn lifecycle |
| [docs/storage-and-ops.md](docs/storage-and-ops.md) | Postgres, Redis, Qdrant, security |
| [docs/loom-integration.md](docs/loom-integration.md) | How Jarvis calls Loom today |
| [docs/implementation-roadmap.md](docs/implementation-roadmap.md) | Build phases and acceptance criteria |

## License

MIT
