# Memory Layer Runbook

Operational notes for the `jarvis` library crate (`j.a.r.v.i.s/`), which implements Postgres-backed memory,
Redis hot hints, deterministic retrieval over facts / interactions / patterns, reinforcement, and optional
semantic-index outbox draining.

Design reference: [`memory-system.md`](memory-system.md) and [`storage-and-ops.md`](storage-and-ops.md).

## Layout

```text
j.a.r.v.i.s/
  Cargo.toml               Cargo feature `qdrant` (on by default)
  migrations/               sqlx migrations
  tests/
    integration_memory.rs    #[ignore] Postgres round-trip tests
  src/
    lib.rs                    run_memory_migrations
    memory/
      domain.rs               shared types + ContextCondition scoring
      retrieval.rs            MemoryRetriever + budget / pattern conflict helpers
      reinforcement.rs       reinforce_pathway facade
    storage/
      index_payload.rs       canonical outbox / Qdrant JSON envelopes
      postgres.rs            durable store, outbox, profile + goals repositories
      redis_cache.rs         hint lists + warm-path JSON blobs (`RedisWarmBlobCache`)
      noop_vector.rs         vector placeholder (is_real_index = false)
      qdrant_index.rs        MemoryVectorIndex + [`QdrantMemoryIndex::ensure_collection`](../src/storage/qdrant_index.rs) helpers (`qdrant` feature)
      noop_hot_cache.rs      in-process hints for tests/dev
      noop_warm_blob.rs      in-process warm JSON blobs for tests/dev
      outbox.rs              drain_memory_outbox
      traits.rs              JarvisMemoryStore, MemoryVectorIndex, HotContextCache, WarmPathBlobCache
```

## Migrations

From app startup (same pattern as Loom):

```rust
jarvis::run_memory_migrations(&pool).await?;
```

Migrations live in [`migrations/`](../migrations/) and create `memories`, `memory_edges`, `contradictions`,
`user_profile`, `goals`, `retrieval_log`, and `memory_index_outbox`.

## Configuration

Typical URLs (names are suggestions; wire through your crate’s config):

- `DATABASE_URL` or `JARVIS_POSTGRES_URL`: Postgres reachable from the service running migrations.
- `REDIS_URL` or `JARVIS_REDIS_URL`: optional; used only when wiring `RedisHotCache`.

Semantic search is pluggable behind the `MemoryVectorIndex` trait. `qdrant-client` is **enabled by default**
via the `qdrant` Cargo feature; construct `QdrantMemoryIndex` (`jarvis::storage::QdrantMemoryIndex`; gRPC URL,
e.g. `http://localhost:6334`) when you want a live index, or use bundled `NoopVectorIndex` and Redis hints +
lexical `ILIKE` fallback otherwise.

To drop the Qdrant dependency (e.g. minimal builds), depend on `jarvis` with `default-features = false` (and
do not enable `qdrant`).

## Retrieval flow (`MemoryRetriever::retrieve`)

1. Optionally load **`user_profile`** when `RetrieveOpts::include_latest_profile` stays **true** (default): when `WarmPathBlobCache` is wired (`MemoryRetriever::with_warm`) **and**
   `RetrieveOpts::profile_cache_key` is set, try JSON first (`UserProfileVersion`); on miss/bad payload read
   `fetch_latest_profile` then **write-through** with `RetrieveOpts::warm_cache_ttl_secs` (default **300**).
   Without warm cache/key, Postgres only.
2. Optionally load **active goals** intersecting `RetrievalQuery::active_goal_ids` (unless empty or capped to zero goals) using the warm-cache rule above with
   `RetrieveOpts::goals_cache_key` and a `{ "goals": [GoalRecord, ...] }` envelope sorted to query order and
   capped by `RetrieveOpts::max_goal_items`; otherwise Postgres `fetch_active_goals_by_ids` only.
3. Optional semantic candidate ids (`MemoryVectorIndex::search_similar`).
4. Optional Redis hints (`jarvis:hint:{key}` → JSON `[uuid, ...]`); set `RetrieveOpts::redis_hints_degraded_ok` to swallow Redis failures as empty hints.
5. Hydrate ids from Postgres; if still sparse, `fallback_candidates` with optional lexical snippet.
6. Exclude **superseded** rows (any other memory lists `supersedes_id` targeting them) and, unless `RetrieveOpts::include_non_stable_memories`, drop `contested` / `restructuring` memories (`filtered_superseded_successor_exists`, `filtered_memory_state` logs).
7. Filter inactive rows, gate facts/interactions/patterns/artifacts, assemble preliminary scores + logs.
8. Collapse competing patterns per `(domain + preference_group)` using explicit concise/detailed cues.
9. **`fetch_active_contradictions_touching_any`** on hydrated candidate ids, then pairwise resolution: when both endpoints remain, keep the deterministic winner (`relevance → similarity → memory state Stable>Contested>Restructuring → updated_at → id`) and emit `filtered_active_contradiction` for the loser; when only one side is present emit `contradiction_tension_single_side` referencing the absent partner (`scores_json`).
10. `prioritize_within_budget` (patterns first by design, then higher relevance).
11. Persist `retrieval_log` rows (including `filtered_*` and final `selected`).

Returned `RetrievalOutput` attaches `profile_snapshot` and `active_goals` beside ranked memory `items`; merge them into your prompt assembler as needed (memory ranking is unchanged).

### Postgres lexical fallback (`fallback_candidates`)

When a lexical snippet is present, Postgres ranks with **both** sparse full-text (`websearch_to_tsquery` / `ts_rank_cd` over a `simple`
`to_tsvector` of `content`, `summary`, `domain`, `applies_when::text`) and **ILIKE** matches on those fields (`%snippet%`), so environments
without tuned FTS dictionaries still behave. Without a lexical string, retrieval uses recency ordering only (unchanged temporal validity).

### Qdrant collection bootstrap (`QdrantMemoryIndex`)

- Call `ensure_collection()` (Cosine vectors) during service startup once you know URL / API key / collection name /
  embedding dimensions aligned with `[RetrievalQuery::query_vector]` and outbox payloads.
- Duplicate collection errors (“already exists”) are swallowed as success; other errors surface `JarvisMemoryError`.
- Typical env wiring: **`QDRANT_URL`** (`http://host:6334` gRPC), optional **`QDRANT_API_KEY`**, collection label matching the index you pass into `QdrantMemoryIndex::connect`, and **`QDRANT_VECTOR_DIM`** (or your embedding model’s output size).

## Postgres profile and goals APIs

On `PostgresMemoryStore`:

- `fetch_latest_profile` / `insert_profile_version` backed by `user_profile` (conflict upsert keyed on unique `version`).
- `upsert_goal` / `fetch_active_goals_by_ids` for `goals` (filters `LOWER(status) = 'active'`).

## Graph and contradiction repositories

Implemented on `PostgresMemoryStore` / `JarvisMemoryStore`:

- **`memory_edges`**: `upsert_memory_edge`, `delete_memory_edge`, `fetch_memory_edges_touching`.
- **`supersedes_id` lookups**: `superseded_targets_among_ids` (used by retrieval to skip outdated rows).
- **`contradictions`**: `insert_contradiction`, `fetch_contradictions_for_memory` (optional hide `resolved`),
  `resolve_contradiction_record`, `fetch_active_contradictions_touching_any` for batch lookups before retrieval settles ties.

## Reinforcement (`reinforcement::reinforce_pathway`)

`PathwayOutcome` drives updates on `memories`:

- `Retrieved` bumps `retrieval_count` + `last_reinforced`.
- `Ignored` gently lowers importance.
- `MissedButNeeded` appends a `miss` log line when correlation id supplied.
- `RetrievedCorrected` weakens the row, inserts a corrective **interaction** successor, and inserts a `contradictions` row (state `coherence_tension`). Wire a richer successor body from the turn harness later.

## Outbox draining (`storage::drain_memory_outbox`)

When `enqueue_index = true` on writes, Postgres records a `memory_index_outbox` row (`upsert` / `delete`).

[`drain_memory_outbox`](../src/storage/outbox.rs) reads pending rows **up to batch size**, invokes a
concrete `MemoryVectorIndex` only when `is_real_index` is **true**, and clears
processed rows via `processed_at`.

For `upsert`, the indexer expects embedding JSON:

```json
{ "embedding": [0.1, ...], "...": "other payload mirrored to Qdrant" }
```

If embedding is absent or mismatched dimension, logs a warning (`tracing`) but still clears the row to avoid wedges.

Wire a nightly/cron/restated job calling `drain_memory_outbox` with your real vector backend.

## Degraded behaviors

| Component | Fallback |
| --------- | --------- |
| Vector errors | Retrieval continues with hints + lexical fallback (`RetrievalDegraded::VectorError` returned). |
| Redis down | With default opts, Redis errors propagate. Set `RetrieveOpts::redis_hints_degraded_ok` **true** to treat failures as missing hints so turns can proceed. |
| Postgres down | Operational failure; callers should refuse turns. |

## Local commands

```bash
cd j.a.r.v.i.s
cargo fmt
cargo test
cargo test --no-default-features   # type-check without Qdrant client
```

Ignored Postgres integration test (writes to your DB):

```bash
export DATABASE_URL=postgres://USER:PASSWORD@HOST:5432/jarvis
cargo test --test integration_memory -- --ignored --nocapture
```

Optional Postgres smoke (requires reachable DB):

```bash
export DATABASE_URL=postgres://USER:PASSWORD@HOST:5432/jarvis
sqlx migrate run --source j.a.r.v.i.s/migrations
```

(Use whichever migration runner fits your infra; Rust entrypoint remains `jarvis::run_memory_migrations`.)

## Indexed payload normalization

When `enqueue_index = true`, `PostgresMemoryStore` runs [`finalize_memory_qdrant_payload`](../src/storage/index_payload.rs) before enqueuing the outbox row. The JSON object must contain an **`embedding`** array of numbers (also consumed by [`drain_memory_outbox`](../src/storage/outbox.rs)). Canonical keys added when missing:

- `source_kind` (`memory`), `source_id`, `memory_type`
- `embedding_model_id` / `embedding_model_version` (`unspecified` if absent)

Additional caller fields remain merged for Qdrant payload mirroring.

## Warm path cache (Redis)

[`RedisWarmBlobCache`](../src/storage/redis_cache.rs) and [`LocalWarmBlobCache`](../src/storage/noop_warm_blob.rs) implement [`WarmPathBlobCache`](../src/storage/traits.rs) using keys `jarvis:warm:{key}` for opaque JSON blobs (profile snapshots, goal bundles, session working-memory DTOs). Redis respects TTL; the in-memory cache ignores TTL semantics.

For retrieval wiring, pass implementations through [`MemoryRetriever::with_warm`](../src/memory/retrieval.rs) and populate `RetrieveOpts::profile_cache_key` / `RetrieveOpts::goals_cache_key` so profile `UserProfileVersion` JSON and `{ "goals": [...] }` bundles can bypass Postgres on hits while still enforcing write-through freshness when the cache misses.

## Retention suggestions

Operational practices (schema unchanged):

- Schedule deletes or partitioning for `retrieval_log` older than your observability SLA.
- Compaction/archival for `memory_index_outbox` rows whose `processed_at` is stale (after confirming indexers drained them).
- Optional archival of long-resolved `contradictions`.

## Embedding provider

Choosing dimensions + provider is deliberately out of crate scope until the vector indexer is swapped in.

Use the same dims for `RetrievalQuery::query_vector`, outbox payloads, and your indexer implementation.

## Open follow-ups

- CI job with Docker Postgres to run `integration_memory` without `--ignored` by default if desired.
