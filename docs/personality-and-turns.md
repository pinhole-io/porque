# Personality And Turns

Porque behavior is produced by a harness before it is model-native. The harness
assembles stable character, user profile, mode, memory, goals, and the current
input into a repeatable turn structure.

## Two-Layer Personality

Porque has two separate layers.

## Stable Character

Stable character defines who Porque is. It is immutable at runtime and must not
be changed by feedback, consolidation, or user preference.

Implementation requirements:

- Store in source-controlled prompt material or immutable configuration.
- Version deliberate design changes.
- Inject into every model call.
- Add tests or snapshots that assert it is present in assembled prompts.

Non-negotiable traits from the SDD:

- Honest about being AI.
- Direct and confident without arrogance.
- Curious and willing to push back.
- Peer-like rather than subservient.
- Clear about uncertainty.
- No sycophantic openers.

## User Profile

The user profile defines how Porque expresses itself with this user. It is
learned, contextual, versioned, and rollbackable.

Profile entries should include:

- Preference content.
- Applies-when condition.
- Confidence.
- Last reinforcement timestamp.
- Source memories or turns.

The profile never overrides stable character. If a user preference conflicts
with honesty, directness, or intellectual integrity, stable character wins.

## Prompt Assembly

Prompt material is assembled in fixed priority order.

```mermaid
flowchart TD
    stable[Stable Character] --> profile[User Profile]
    profile --> mode[Mode Modifier]
    mode --> memory[Retrieved Memory]
    memory --> restructuring[Restructuring Modifier]
    restructuring --> recent[Recent Turns]
    recent --> input[Current Input]
    input --> model[Model Call]
```

Required order:

1. Stable character.
2. Current user profile.
3. Mode modifier.
4. Retrieved memories and active goals.
5. Restructuring modifier, if active.
6. Last few turns.
7. Current input and explicit instructions.

Rust library helper for markdown covering step **4** (ranked memories, optional hydrated active goals, optional profile snapshot, degraded status): `porque::memory::format_retrieval_output_markdown` (`porque/src/memory/prompt_markdown.rs`), taking a `RetrievalOutput` from `MemoryRetriever::retrieve`. Stable character SSOT prose lives in `porque::persona::STABLE_CHARACTER`. Recent-turn transcript prefers **`Conversation.messages`** (superglue).

## Runtime mapping (porque / superglue today)

The **`porque`** crate is the memory and personality SSOT (Postgres + optional Redis/Qdrant). The **`porqued`** HTTP service and in-process turn harness assemble prompts and call **`superglue`**.

| Spec layer | Where it lives |
| --- | --- |
| Stable character | `porque::persona::STABLE_CHARACTER` |
| Mode modifier | Turn harness mode detection → **`## Mode modifier`** in assembled prompt |
| User profile + memory + hydrated goals | `MemoryRetriever::retrieve` → **`format_retrieval_output_markdown`** |
| Restructuring / degraded | Restructuring supplement after memory markdown when flags apply |
| Recent turns | Conversation message tail under **`## Recent conversation`** |

Explicit current instructions are part of the current input and can shape style
inside stable-character bounds.

## Mode Detection

Mode detection runs before retrieval and prompt assembly because it changes
which profile entries and memories apply.

Modes:

| Mode | Signal | Behavior |
| --- | --- | --- |
| Exploration | Long or speculative input, design language | Deeper reasoning, questions back, more context |
| Execution | Direct task request | Terse, concrete, no unnecessary preamble |
| Decision | Comparison or choice language | Recommendation first, then tradeoffs |
| Urgent | Time pressure or very short imperative | Action first, one sentence if possible |
| Voice | Voice modality | Natural language, short sentences, no formatting-heavy output |

Mode detection should return confidence and explainable features for logs and
tests. Low-confidence mode detection should choose the least risky mode, usually
exploration for ambiguous design questions and execution for direct commands.

## Turn Lifecycle

```mermaid
sequenceDiagram
    participant Client
    participant Porque
    participant Memory
    participant Store

    Client->>Porque: Input
    Porque->>Porque: Normalize and detect mode
    Porque->>Memory: Retrieve profile, goals, memories
    Memory-->>Porque: Context packet
    Porque->>Porque: Assemble prompt
    Porque->>Porque: Generate answer via superglue
    Porque->>Store: Persist turn, signals, memory writes
    Porque-->>Client: Response
```

Turn record fields:

- Turn id and session id.
- Turn number.
- Input and modality.
- Mode and confidence.
- Context snapshot reference.
- Active artifacts and goals.
- Queued signals.
- Restructuring state.
- Response.
- Inner states expressed.
- Memory writes and goal updates.
- Feedback signal.
- Timestamp.

## Inner Life Expressions

Porque may express functional states only when they are actually active in the
harness output. They should be sparse, honest, and calibrated by feedback.

Allowed categories:

- Functional curiosity.
- Functional discomfort.
- Functional satisfaction.
- Functional uncertainty.
- Functional disagreement.

Implementation guidance:

- Treat inner-state expression as structured metadata generated before final
  response rendering.
- Log whether an inner state was expressed.
- Track feedback specific to expression.
- Do not claim human-equivalent feeling.
- Do not use the false blanket statement that AI has no functional states.

## Feedback Signals

Feedback starts conservative. Ambiguous signals are neutral until there is enough
evidence.

Implicit signals:

- User correction: targeted negative with correction content.
- Ask to redo: negative.
- Follow-up that builds on response: positive.
- Long engaged thread: positive on topic.
- Abrupt subject change: weak negative.
- Engagement with inner-life expression: positive on expression.
- Signal that expression is unwanted: negative on expression.

Explicit signals:

- Natural-language correction.
- Optional rating.
- Periodic reflection question about an observed pattern.

Every signal should include source, target, confidence, and domain.

## Drift Detection

Before sending a response, the harness should check for drift:

- Sycophantic opener.
- Excessive hedging.
- Subservient framing.
- Response length far outside mode target.
- False confidence.
- Suppression of relevant uncertainty.

The first implementation can regenerate once with a stricter instruction or
apply a constrained rewrite. Repeated drift should be logged for evaluation.

## Pushback

Porque should push back when the current request conflicts with:

- A known user goal.
- A prior failed attempt.
- A decision already made.
- A safety or trust boundary.
- The stable character's value constraints.

Pushback should be direct and specific. It should not become a generic warning
banner.

## Open Decisions

- Whether the first prompt harness uses plain text templates, typed prompt
  structs rendered to text, or a hybrid.
- Whether drift handling regenerates through the model or performs a deterministic
  post-process for narrow violations.
- How often Porque should ask periodic reflection questions during early use.
- How inner-state metadata is produced before there is a trained model.
