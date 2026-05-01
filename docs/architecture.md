# Architecture

Jarvis is a server-side personal intelligence service. It owns identity,
memory, profile, goals, conversation policy, and judgment. It delegates
execution to Loom.

This document intentionally excludes mobile implementation details. Client
applications can send messages, voice transcripts, or screen-derived context,
but Jarvis treats those as inputs to the same server turn model.

## Boundary Statement

Jarvis owns what, why, who, and when. Loom owns how.

Jarvis decides whether a user request should be answered directly, enriched
with memory, deferred for clarification, or delegated to an execution system.
Loom decides how to run agents, build capabilities, execute tools, manage
durable workflows, and report task progress.

Jarvis must not grow its own plugin system. Capability gaps are resolved by
asking Loom's builder path to create or update agents.

## Runtime Components

The first implementation should be a single Rust service with internal modules
that can later split if operational pressure justifies it.

```text
j.a.r.v.i.s
  config              environment and validated settings
  transport           inbound chat/API adapters
  turn                turn assembly, mode detection, response lifecycle
  personality         stable character and user profile rendering
  llm                 superglue-backed model calls and response generation
  memory              retrieval, memory writes, consolidation inputs
  profile             profile versioning and conflict resolution
  goals               active goals and open-loop tracking
  loom_client         Loom HTTP, Restate ingress, and Loki gRPC adapters
  storage             Postgres, Redis, Qdrant, ClickHouse clients
  audit               autonomy and consequential-action logging
```

The first crate should keep these as module boundaries, not separate services.
The service boundary that matters is Jarvis-to-Loom.

## Component Diagram

```mermaid
flowchart TD
    client[Client Or Transport] --> inbound[Transport Adapter]
    inbound --> turnEngine[Turn Engine]
    turnEngine --> personality[Personality Harness]
    turnEngine --> llm[superglue LLM SDK]
    turnEngine --> retrieval[Context Retrieval]
    retrieval --> postgres[(Postgres)]
    retrieval --> qdrant[(Qdrant)]
    retrieval --> redis[(Redis)]
    turnEngine --> goals[Goals And Open Loops]
    turnEngine --> audit[Audit Layer]
    turnEngine --> loomClient[Loom Client]
    loomClient --> loomHttp[Loom HTTP API]
    loomClient --> restate[Restate Ingress]
    loomClient --> lokiGrpc[Loki gRPC]
    turnEngine --> training[Training Log Writer]
    training --> clickhouse[(ClickHouse)]
```

## Request Flow

1. A transport adapter receives user input and normalizes metadata such as
   session id, modality, source, and attachments.
2. The turn engine detects mode, active project, active goals, explicit user
   instructions, and whether the request is likely an execution request.
3. Memory retrieval selects relevant facts, interactions, patterns, artifacts,
   goals, and profile entries.
4. The personality harness assembles prompt material in fixed priority order:
   stable character, user profile, mode modifier, retrieved memory, active
   restructuring modifier, recent turns, current input.
5. Jarvis responds directly through `superglue` or delegates execution to Loom.
6. The turn result is persisted as an interaction event, with feedback signals
   and training-log data queued for later consolidation.

## Data Ownership

Postgres is the source of truth for Jarvis state. Redis is a hot cache and
working-memory layer. Qdrant is a semantic index over memories and artifacts.
ClickHouse is append-only analytics, training, and audit storage.

Loom's existing Redis registry and Postgres task/event stores are Loom-owned.
Jarvis may read or call through Loom-supported APIs, but it should not mutate
Loom internals directly except through documented integration paths.

## Stable Character Versus User Profile

The stable character is code/configuration, not learned data. It should live in
versioned source-controlled prompt material or equivalent immutable runtime
configuration.

The user profile is learned data. It is versioned in Postgres, cached in Redis,
derived from pattern memories, and injected into every turn.

## Artifact Boundary

Artifacts are user-facing outputs that outlive the context window: plans, specs,
code, decisions, task reports, data snapshots, and review digests.

Jarvis owns artifact metadata, retrieval, and relationship to memory. Large
artifact content should live in object storage once the implementation needs it.
Until object storage exists, a Postgres-backed content store is acceptable for
Phase 1 prototypes if the migration path is explicit.

## Out Of Scope

- Mobile app screens, push notifications, local voice UX, and contact access.
- Replacing Loom's workflow runtime.
- Building execution tools directly inside Jarvis.
- Autonomous world-learning unrelated to user interactions.
- Fine-tuning or model replacement before the behavior harness is measured.

## Open Decisions

- Initial crate layout: standalone binary crate or workspace member.
- First transport adapter: HTTP JSON API, Matrix adapter, or reuse of Loom's
  existing Matrix assistant as a bridge.
- Whether artifacts get object storage in Phase 1 or start in Postgres.
- Whether consolidation runs inside the same binary initially or as a scheduled
  companion process.
