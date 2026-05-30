# Loom Integration

Jarvis delegates capability and execution to the existing Rust `loom` crate.
This document describes the integration as it exists in this repository, not as
the SDD's future-facing `LoomInterface` proto imagines it.

## Current Loom Facts

- Loom is Rust and uses Restate for orchestration.
- Loom does not use Temporal in the Rust implementation.
- Loom runs as one binary that registers Restate services and workflows.
- Loki chat has a gRPC surface.
- Agents, teams, task state, env keys, and operator functions are exposed
  through HTTP APIs and Restate ingress.
- Agent registry metadata is Redis-backed.
- Loom already uses the workspace `superglue` crate for model calls.
- Sandy executes generated Python tools with `uv`.

Relevant existing files:

- `loom/README.md`
- `loom/docs/ADR-001-restate-orchestration.md`
- `loom/proto/loki_chat.proto`
- `loom/src/http_api.rs`
- `loom/src/restate_ingress.rs`
- `loom/src/assistant/mod.rs`
- `loom/src/redis_registry.rs`
- `loom/src/services/builder.rs`
- `loom/src/workflows/builder.rs`

## Integration Strategy

Jarvis should implement a `loom_client` boundary with multiple adapters behind
one internal interface. That keeps Jarvis semantics stable even while Loom's
operator surfaces continue to evolve.

```text
Jarvis
  loom_client
    restate_adapter
    http_adapter
    loki_grpc_adapter
    registry_view
```

The internal Jarvis API should describe intent, constraints, artifacts, and task
tracking. The adapter should translate that into today's Loom calls.

Jarvis direct conversation generation should also use the workspace `superglue`
SDK rather than introducing a separate LLM client stack. Keep provider-specific
configuration at the edge of the `superglue` integration.

## Restate Ingress

Restate ingress is the primary path for durable execution. Jarvis should use it
for workflows where a stable Loom workflow exists and where asynchronous task
tracking is expected.

Known patterns from Loom:

- `POST /SwarmManagerWorkflow/{workflow_key}/run`
- `POST /LokiTurnWorkflowV2/{turn_id}/run/send`
- `POST /LokiTaskWorkflow/{task_id}/run/send`
- Shared handlers such as `peek_pending`, `submit_elicit`, and `agent_result`
  where the workflow supports them.

Jarvis responsibilities:

- Generate stable workflow keys or task ids.
- Store Loom task references in Jarvis turn records.
- Treat ingress errors as execution failures with diagnostic context.
- Avoid sending Restate idempotency headers where Loom documents that the
  workflow key is already the idempotency scope.

## Loom HTTP API

Loom's HTTP API is the practical operator and registry surface. Jarvis should
prefer it for discovery and status operations.

Expected uses:

- List agents and teams.
- Start background tasks where Loom exposes a supported endpoint.
- Read task status and task events.
- Inspect pending env-key requests.
- Surface capability gaps and builder state.

Jarvis should not rely on undocumented Redis key mutation when an HTTP endpoint
exists.

## Loki gRPC

The existing proto is `LokiChat`, not the SDD's proposed `LoomInterface`.

```protobuf
service LokiChat {
  rpc SendMessage(SendMessageRequest) returns (SendMessageReply);
  rpc SendMessageStream(SendMessageRequest) returns (stream LokiProgressEvent);
  rpc DeleteSession(DeleteSessionRequest) returns (DeleteSessionReply);
}
```

Use this path only when Jarvis intentionally delegates to Loki as a chat
controller. Do not treat it as the canonical capability interface for agents,
teams, tasks, artifacts, or memory writes.

## Registry And Capability Discovery

Loom reads registry summaries and specs from Redis. Jarvis can use Loom HTTP
where possible, and may add a read-only registry view if capability matching
requires richer metadata than the HTTP API currently returns.

Capability matching should produce one of three outcomes:

- `Exists`: an agent or team can handle the request.
- `Partial`: a nearby capability exists, but constraints or missing tools need
  clarification.
- `Gap`: Loom's builder path should create or update an agent before execution.

Jarvis must never directly build tools. It can ask Loom's builder path to do so.

## Existing Matrix Assistant

Loom already contains a JARVIS-style Matrix assistant loop in
`loom/src/assistant/mod.rs`. It long-polls Matrix, dispatches inbound messages
into Loki turn workflows, and posts responses back over Matrix.

For Jarvis, treat this as one of three things, to be decided before transport
implementation:

- A reference implementation for Matrix mechanics.
- A temporary bridge while Jarvis gains its own transport layer.
- A legacy path that remains Loom-owned and separate from Jarvis.

Do not duplicate it blindly. Its behavior is Loki-centered, while Jarvis will
own memory, profile, prompt assembly, and judgment.

## SDD Deltas

| SDD assumption | Current repo reality | Jarvis implementation stance |
| --- | --- | --- |
| Temporal durable execution | Rust Loom uses Restate | Integrate with Restate ingress |
| Single `LoomInterface` gRPC contract | Loki chat gRPC only; agents/tasks use HTTP and ingress | Wrap multiple Loom surfaces behind `loom_client` |
| Jarvis-to-Loom memory writes in `ExecuteResponse` | No such Loom contract exists | Jarvis records its own memory writes |
| Agent builder as abstract capability | Loom has builder services/workflows | Call supported builder paths; do not reimplement |
| Mobile transport central to system | User said mobile is out of scope | Document server boundary only |

## Error Handling

Loom integration errors should preserve:

- Target surface: HTTP, Restate ingress, gRPC, or registry view.
- Target operation.
- External task or workflow id.
- Retriability classification.
- User-facing summary.
- Internal diagnostic details.

Jarvis turns should remain durable when Loom fails. A failed delegated task is a
turn result, not data loss.

## Jarvis memory and Loki (superglue)

Jarvis persistence is **not** the same as Loom’s **`LOOM_POSTGRES_URL`** pool: Loom runs its own migrations under `loom/migrations`, while Jarvis runs `j.a.r.v.i.s` migrations. You can use one Postgres server with **two databases** (e.g. `loom` and `jarvis`) to avoid `_sqlx_migrations` clashes, or separate URLs entirely.

**Direction:** **Loki** (CLI, gRPC, Matrix assistant) is the canonical interactive surface; **`jarvis`** is the memory library (retrieval, reinforcement, storage). Loki calls into Jarvis for reads/writes; shipping **`loom_client`** as a separate Jarvis→Loom adapter remains follow-up work.

**Automatic prefetch** — When **`JARVIS_DATABASE_URL`** is set on the **loom** worker, each Loki turn rebuilds **`ChatOptions.system_prompt`** with a Jarvis retrieval bundle (profile, goals, ranked memories) plus mode/restructuring blocks as documented in [`personality-and-turns.md`](personality-and-turns.md). Without the URL, prefetch is skipped and the model keeps the static merged persona + tooling appendix only.

**Environment**

- **`DATABASE_URL`** — common in Jarvis examples and the **`loom`** demo binary `loki_jarvis_memory_turn` (must point at the Jarvis schema).
- **`JARVIS_DATABASE_URL`** — preferred for the **loom** worker when registering Loki tools: when set, superglue tools **`jarvis_retrieve`** / **`jarvis_reinforce`** are registered at startup (**`loom` links `jarvis` by default**; connect failures are logged; tools skipped).
- **`OPENAI_API_KEY`** / **`OPENAI_BASE_URL`** — required for superglue completions (same as Loki chat).
- Optional: **`REDIS_URL`**, pinned goals **`loki:jarvis:goals:{session_id}`**, **`QDRANT_URL`**, **`QDRANT_COLLECTION`**, **`QDRANT_DIMS`**, **`QDRANT_API_KEY`** — aligned with **`examples/agent_scenario_demo.rs`** in this crate.
- Loki-side tuning: **`LOKI_JARVIS_EMBEDDER`**, **`LOKI_JARVIS_MODE_DEFAULT`**, **`JARVIS_LOKI_GOAL_LIMIT`**, **`LOKI_JARVIS_AUTO_REINFORCE`**, **`LOKI_JARVIS_MEMORY_MD_MAX_CHARS`** — see **`loom/README.md`**.

**Demo:** `j.a.r.v.i.s`: `cargo run --example agent_scenario_demo --features scenario-harness` (implementation: `jarvis::scenario_harness`). From `loom/`, `cargo run --example loki_jarvis_memory_turn --features jarvis-example` runs that harness plus an optional superglue finale; see **`loom/README.md`**.

## Open Decisions

- Whether the first delegated execution path uses `LokiTaskWorkflow`,
  `SwarmManagerWorkflow`, or Loom's HTTP task endpoint.
- Whether Jarvis should maintain a read-only local cache of Loom capabilities.
- Whether capability gap creation should be synchronous in the user turn or
  converted into a background task with explicit confirmation.
