# Memory System

Porque memory is user-owned state derived from interactions. It is not an
independent world-learning system. Its purpose is to make future turns more
useful by retrieving the right context, preserving useful artifacts, and
updating the user profile.

The core rule is context first. Memory is not hidden because it is abstractly
incoherent; it is surfaced when the current context calls for it.

## Memory Types

Porque stores three memory types with different retrieval and consolidation
rules.

## Facts

Facts are discrete claims with validity windows.

Examples:

- A project uses Restate instead of Temporal.
- A user birthday.
- A service URL or operational preference.

Retrieval rule:

1. The fact is valid at the query's temporal anchor.
2. The topic, project, or entity matches the current context.
3. The fact fits within the retrieval budget.

Facts can be superseded. They are not made contested unless two active facts
contradict each other in a way that affects behavior.

## Interactions

Interactions are episodic summaries of conversations, decisions, and work
sessions.

Examples:

- Discussed Porque memory architecture.
- Decided against a graph database for Phase 1.
- Corrected Porque on a preferred response style.

Retrieval rule:

1. Topic, project, goal, or time range matches.
2. Importance and recency help rank results.
3. Interaction summaries are surfaced; raw transcripts are source material, not
   default prompt context.

## Patterns

Patterns are learned regularities extracted from repeated interactions.

Examples:

- Prefers detailed architecture discussion during exploration.
- Prefers terse output during execution.
- Responds well to direct pushback when evaluating designs.

Retrieval rule:

1. The pattern is valid.
2. Its `applies_when` condition matches the current context.
3. Conflicts are resolved by the profile conflict rules.

Patterns are the main source for user profile evolution.

## Core Tables

The SDD schema is the starting point. Phase 1 can split tables if it improves
type safety, but it should preserve these concepts:

```sql
memories(
  id,
  content,
  summary,
  memory_type,
  valid_from,
  valid_until,
  confidence,
  importance,
  applies_when,
  projects,
  domain,
  supersedes_id,
  retrieval_count,
  last_reinforced,
  state,
  created_at,
  updated_at
)

memory_edges(from_id, to_id, edge_type, weight, created_at)
contradictions(id, memory_a_id, memory_b_id, domain, state, resolution, detected_at, resolved_at)
user_profile(id, version, profile_data, derived_from, created_at, supersedes_id)
goals(id, statement, goal_type, status, confidence, derived_from, created_at, updated_at)
```

Embedding vectors may live in Qdrant only, with Postgres storing the source of
truth and Qdrant point ids. If Postgres vector support is added later, treat it
as an optimization, not the ownership model.

## Retrieval Pipeline

```mermaid
flowchart TD
    query[Retrieval Query] --> hot[Redis Hot Context]
    query --> semantic[Qdrant Semantic Search]
    semantic --> enrich[Postgres Enrichment]
    hot --> candidates[Candidate Memories]
    enrich --> candidates
    candidates --> typeFilter[Type Specific Context Filter]
    typeFilter --> score[Relevance Scoring]
    score --> conflicts[Pattern Conflict Resolution]
    conflicts --> budget[Token Budget Assembly]
    budget --> prompt[Prompt Context]
```

Inputs:

- Semantic embedding.
- Mode.
- Active projects.
- Active goals.
- Topic domain.
- Temporal anchor.
- Explicit user instruction.

Ranking signals:

- Semantic similarity.
- Project match.
- Goal relevance.
- Entity match.
- Validity.
- Importance.
- Recency.
- Reinforcement history.

Budget order:

1. Applicable profile patterns.
2. Active goals and open loops.
3. Recent relevant interactions.
4. Valid facts.
5. Artifacts by reference.

## Conflict Resolution

Conflict resolution applies primarily to patterns and profile entries.

Priority:

1. Explicit current instruction.
2. Context match strength.
3. Recency as tiebreaker.

Example:

```text
Pattern A: concise responses
applies_when: execution mode, direct task

Pattern B: detailed breakdowns
applies_when: exploration mode, architecture discussion
```

Both can be true. The current context selects the applicable pattern.

## Restructuring Windows

A restructuring window is a domain state where contradictions, corrections, or
confidence volatility are high enough that immediate resolution would discard
valuable learning signal.

Signals:

- Elevated correction rate.
- Pattern contradiction density.
- Frequent profile reversals.
- Confidence volatility in the same domain.

Behavior:

- Tag affected memories as `contested` or `restructuring`.
- Store contradiction records explicitly.
- Surface relevant tensions honestly.
- Increase correction weighting.
- Delay profile synthesis until the domain stabilizes.

Prompt injection shape:

```text
Active restructuring window for {domain}.
Relevant contradictions are in tension.
Do not resolve artificially.
Surface uncertainty when it affects the answer.
Treat corrections in this domain as high-value signal.
```

## Consolidation

Consolidation should be idempotent by source range. Every generated memory or
profile update should cite the source turns or pattern ids that produced it.

Nightly jobs:

- Fact extraction.
- Pattern extraction.
- Contradiction detection.
- Profile update candidate generation.
- Importance recalculation.

Weekly jobs:

- Cross-project pattern detection.
- Goal progress review.
- Open-loop detection.

Monthly jobs:

- Narrative synthesis.
- Value drift review.
- Training data review.

## Pathway Reinforcement

Every retrieval should produce a retrieval log entry. Later feedback updates the
pathway:

- Retrieved and useful: increment retrieval count and reinforce.
- Retrieved and corrected: weaken or supersede, then create a successor memory.
- Retrieved and ignored: slightly lower importance.
- Not retrieved but later needed: add a retrieval miss record for evaluation.

## Open Decisions

- First embedding provider and vector dimensions.
- Whether raw Matrix or chat events are imported directly into Porque, or
  whether Porque records only normalized transport events at first.
- Whether consolidation jobs are implemented with Restate, cron, or an internal
  scheduler.
- Whether profile changes require manual review during the early build.
