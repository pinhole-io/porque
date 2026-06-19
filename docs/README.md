# Jarvis Implementation Documentation

Engineering guide for the `jarvis` crate and `jarvisd` HTTP service.

## Reading order

1. [Architecture](architecture.md) — service boundaries and runtime components
2. [Memory system](memory-system.md) — memory types, retrieval, consolidation
3. [Personality and turns](personality-and-turns.md) — prompt assembly and turn lifecycle
4. [Memory runbook](memory-runbook.md) — storage APIs and degraded modes
5. [Storage and operations](storage-and-ops.md) — Postgres, Redis, Qdrant, ClickHouse
6. [Implementation roadmap](implementation-roadmap.md) — original phased plan

## Current repo reality

The **`jarvis`** crate ships as a standalone personal intelligence system:

- **Library** — memory, retrieval, reinforcement, consolidation, artifacts, training outbox
- **Service** — `jarvisd` binary with HTTP JSON API (`server` feature, on by default)
- **Embed** — `AppState`, `TurnEngine`, and `transport::http::router` for other Rust services

Loom integration (Loki prefetch, tools) remains optional and documented in [loom-integration.md](loom-integration.md).

## License

MIT
