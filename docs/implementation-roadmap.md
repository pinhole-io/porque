# Implementation Roadmap

This roadmap converts the SDD into buildable phases for the current repository.
It assumes `porque` starts as a fresh Rust personal-intelligence service.

Each phase should be independently testable. Do not begin a later phase by
papering over missing guarantees from an earlier one.

## Phase 0: Crate And Runtime Skeleton

Goal: make Porque a runnable service with validated configuration and no
behavioral claims yet.

Deliverables:

- Create a Rust crate under `porque`.
- Add config loading with validated URLs and feature flags.
- Add structured tracing.
- Add health/readiness endpoints.
- Add Postgres migration wiring, even if the first migrations are small.
- Add a local development runbook.

Acceptance criteria:

- `cargo test` passes.
- The service starts with memory/LLM features disabled when configured that way.
- Configuration errors are explicit and point to the missing variable.

## Phase 1: Minimum Viable Turn Harness

Goal: one end-to-end Porque conversation turn with stable character, manual
profile seed, recent-turn context, and durable turn persistence.

Deliverables:

- Turn schema and Postgres tables for sessions, turns, and profile versions.
- Stable character block loaded from immutable source-controlled material.
- Manual user profile seed stored in Postgres and cached in Redis.
- Mode detection for exploration, execution, decision, urgent, and voice.
- Prompt assembly in fixed priority order.
- Basic response generation through the workspace `superglue` LLM SDK.
- Training-log append shape defined, even if ClickHouse is feature-gated.

Acceptance criteria:

- A turn can be processed through a local API or transport adapter.
- Stable character appears in every model call.
- Direct model calls go through `superglue`, not ad hoc provider clients.
- Manual profile values measurably affect response shaping.
- Mode detection is logged and testable from synthetic examples.

## Phase 2: Memory Foundation

Goal: retrieved context starts compounding across sessions.

Deliverables:

- Postgres memory tables for facts, interactions, patterns, contradictions,
  profile versions, goals, and retrieval logs.
- Qdrant indexing for memory and artifact embeddings.
- Redis working-memory cache for active sessions and goals.
- Context-aware retrieval for facts and interactions first.
- Retrieval budget assembly with deterministic ordering.

Acceptance criteria:

- Past interaction summaries can be retrieved by topic and project.
- Invalid or superseded facts are not surfaced.
- Retrieval decisions are logged with enough metadata to debug false positives.

## Phase 3: Patterns And Profile Evolution

Goal: Porque learns behavioral preferences without mutating stable character.

Deliverables:

- Pattern memory extraction from interaction records.
- `applies_when` context conditions for conditional preferences.
- Profile update workflow derived from confirmed patterns.
- Conflict resolution: explicit instruction, context match, then recency.
- Inline correction detection and reinforcement signals.

Acceptance criteria:

- Conflicting preferences can coexist with different context conditions.
- Explicit current instructions override profile defaults.
- Profile versions are immutable and rollbackable.

## Phase 4: Restructuring Windows

Goal: contradictions become useful learning signals instead of immediate
overwrites.

Deliverables:

- Contradiction detection for pattern memories.
- Restructuring metrics by domain: correction rate, contradiction density, and
  confidence volatility.
- State transitions for stable, contested, and restructuring memories.
- Prompt modifier for active restructuring windows.

Acceptance criteria:

- High correction rates tag a domain as restructuring.
- Relevant contested memories are surfaced together with the tension noted.
- The system does not automatically resolve contradictions during an active
  restructuring window.

## Phase 5: Artifact Store

Goal: large and durable outputs stop living only in transient turns.

Deliverables:

- Artifact metadata table.
- Content storage backend.
- Artifact embeddings in Qdrant.
- Artifact references in turn context.
- Versioning and supersession.

Acceptance criteria:

- A generated plan or report can be stored, retrieved, superseded, and cited by
  reference in a later turn.
- Memory and artifact search can return ranked combined results.

## Phase 6: Consolidation Pipeline

Goal: nightly and weekly background jobs turn raw interactions into durable
profile, memory, goal, and open-loop state.

Deliverables:

- Nightly jobs for fact extraction, pattern extraction, contradiction detection,
  profile update candidates, and importance recalculation.
- Weekly jobs for cross-project patterns, goal progress, and open-loop
  detection.
- Reviewable outputs before high-impact profile or goal changes.

Acceptance criteria:

- Consolidation is idempotent by input range.
- Failed jobs can be retried without duplicating memories.
- Profile changes cite source pattern ids.

## Phase 7: Training And Evaluation

Goal: collect clean data for future model adaptation and measure whether the
harness is working.

Deliverables:

- ClickHouse training log writes.
- Evaluation fixtures for retrieval quality, profile accuracy, mode detection,
  and restructuring-window precision.
- Signal weighting implemented as data, not scattered constants.
- Monthly training-data review artifact.

Acceptance criteria:

- Training logs include input, mode, profile version, memory snapshot,
  response, feedback signal, domain, and correction weight.
- Evaluation can run offline against synthetic and curated examples.
- Fine-tuning remains optional until data quality is proven.

## Dependency Chain

```mermaid
flowchart TD
    phase0[Phase 0 Skeleton] --> phase1[Phase 1 Turn Harness]
    phase1 --> phase2[Phase 2 Memory Foundation]
    phase2 --> phase3[Phase 3 Profile Evolution]
    phase3 --> phase4[Phase 4 Restructuring]
    phase2 --> phase5[Phase 5 Artifacts]
    phase3 --> phase6[Phase 6 Consolidation]
    phase6 --> phase7[Phase 7 Training Evaluation]
```

## Open Decisions

- First transport adapter.
- First concrete `superglue` model configuration and embedding provider.
- Whether consolidation jobs are service-internal scheduled tasks or external
  cron hitting Porque endpoints.
