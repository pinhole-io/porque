# Jarvis Implementation Documentation

This directory turns the Jarvis SDD into an implementation guide for the new
`j.a.r.v.i.s` Rust service. The service does not have code yet, so these docs
define the target shape before crate scaffolding begins.

The SDD remains the product source. These documents are the engineering source:
they translate the design into build phases, boundaries, storage choices, and
integration contracts that match the current repository.

## Reading Order

1. [Architecture](architecture.md) - service boundaries, runtime components, and
   what is intentionally out of scope.
2. [Loom Integration](loom-integration.md) - how Jarvis should call the existing
   Loom implementation as it exists today.
3. [Memory System](memory-system.md) - memory types, retrieval, consolidation,
   conflict handling, and restructuring windows.
4. [Personality and Turns](personality-and-turns.md) - prompt assembly, stable
   character, user profile, mode detection, feedback, and the turn lifecycle.
5. [Storage and Operations](storage-and-ops.md) - Postgres, Qdrant, Redis,
   ClickHouse, security, audit logs, migrations, and degraded modes.
6. [Implementation Roadmap](implementation-roadmap.md) - build phases,
   dependencies, acceptance criteria, and sequencing.
7. [Memory Layer Runbook](memory-runbook.md) — the implemented `jarvis` crate (`Cargo.toml`),
   migrations, Redis hints, retrieval, reinforcement, outbox draining.

## Current Repo Reality

The **memory foundation** ships as the `jarvis` Rust library under [`j.a.r.v.i.s/`](../Cargo.toml)
(Postgres + Redis hints + retrieval helpers + tests). The full conversational service (transport,
stable character harness, `superglue` turns, Loom delegation) is still layered on later per the roadmap.

The existing Loom service is not a hypothetical capability layer. It is a Rust
crate using Restate, HTTP APIs, Redis-backed registry metadata, Postgres-backed
task state, `superglue` model calls, Sandy tool execution, and a Loki chat
surface. Jarvis implementation must integrate with those facts rather than the
older SDD assumption of a single Temporal-backed gRPC execution contract.

## Implementation Principle

Jarvis owns identity, memory, profile, goals, retrieval, judgment, and the shape
of the conversation. Loom owns execution, agent creation, agent registry,
workflow durability, and tool execution.

```mermaid
flowchart TD
    userInput[User Input] --> jarvisService[Jarvis Service]
    jarvisService --> memorySystem[Memory And Profile]
    jarvisService --> turnHarness[Turn Harness]
    turnHarness --> loomBoundary[Loom Boundary]
    loomBoundary --> loomHttp[Loom HTTP API]
    loomBoundary --> restateIngress[Restate Ingress]
    loomBoundary --> lokiGrpc[Loki gRPC]
    loomHttp --> loomExecution[Loom Execution]
    restateIngress --> loomExecution
    lokiGrpc --> loomExecution
```

## Non-Goals For This Pass

- Do not document mobile app implementation details.
- Do not invent a second plugin system for Jarvis.
- Do not duplicate Loom's agent builder inside Jarvis.
- Do not treat the stable character as learned state.
- Do not make training or fine-tuning a Phase 1 dependency.

## Open Decisions

- **Loki + Jarvis v1:** single-user memory (no `user_id` partition in Loki turns); Redis goal pins + Postgres latest-active fallback; **`loom_client`** in Jarvis is deferred.
- Whether `j.a.r.v.i.s` starts as a standalone crate, a workspace member, or a
  service crate plus shared library crates.
- Whether the existing Loom Matrix assistant is migrated into Jarvis, left as a
  compatibility path, or reduced to a transport adapter.
- Which embedding provider and dimensionality are used for the first Qdrant
  index. LLM calls should use the workspace `superglue` SDK; embeddings remain
  a separate provider decision.
