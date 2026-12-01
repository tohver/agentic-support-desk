# ADR-006: Long-term memory consolidation

Status: accepted (2026-11-29)

## Context

The first prototype wrote one memory per resolved turn, compared preferences as exact text, kept everything
forever and stored personal data in memories. A returning customer's context grew with noise, two
conflicting preferences could both be "remembered", and nothing could be forgotten.

The agent already sees the customer's last five tickets (subject and a one-sentence summary).
Long-term memory must add what that short list cannot: facts that outlive five tickets, stated
preferences in a form code can act on, and a clear lifetime.

## Decision

1. **LangGraph store on PostgreSQL** (`AsyncPostgresStore`, HNSW over 512-d `halfvec`, cosine),
   in the same database as everything else. Namespaces `(tenant, customer, "memories" |
   "preferences" | "tickets")`. The embedding model is recorded in the store; a different model is
   refused, as for the knowledge index.
2. **One summary per ticket, written when the ticket closes.** A `memory_consolidation` node after
   `persist` hands resolved and escalated tickets to `LongTermMemory` in the background, so the
   reply is not delayed and a memory error cannot break a conversation. Open tickets are
   consolidated after `MEMORY_IDLE_HOURS` without activity (`scripts/memory_maintenance.py`). The
   transcript digest makes re-runs free; a changed transcript replaces the ticket's summary.
3. **The small model extracts, code decides.** One structured call returns the summary and the
   preferences from a fixed vocabulary (`preferred_club`, `preferred_class`, `preferred_time`,
   `preferred_trainer`, `contact_channel`, `reply_language`); a withdrawn preference has the value
   `null`. Code applies "newest statement wins" by the time the customer said it, so an older
   ticket consolidated late cannot overwrite a newer preference.
4. **Repeated tickets become one memory, in two stages.** Stored summaries above a similarity
   pre-filter (0.50, chosen to keep at least 95 % of true duplicates) are shown to the small model,
   which confirms only real repeats (same need, same outcome; another club, month or the opposite
   action is different). The merged memory keeps the newest text and all ticket ids. If the check
   fails, nothing is merged.
5. **Privacy.** The transcript is masked before the model sees it and the outputs are masked again;
   summaries contain no names or ids. Retention by the store's TTL (summaries 365 days,
   preferences 730 days, counted from the last write); `forget()` deletes everything about a
   customer (erasure request).
6. **Use.** The context loader recalls all preferences and the three most similar summaries; the
   account agent uses a preference as the default when the request leaves that detail open, and an
   explicit request always wins.

## Alternatives considered

* **Memory as a tool the agent writes to.** Flexible, but the model would decide what and when to
  remember, which is what produced the first prototype's noise. Consolidation at ticket close is predictable and
  testable.
* **Embedding-only dedup.** Measured on 48 labelled pairs: the best embedding threshold reached
  F1 0.889 with precision 0.80 on the test pairs: it merged "yoga at Kreuzberg" with "yoga at
  Mitte". Document-to-document similarity was worse (F1 0.80). The two-stage check reached 1.000 on
  both halves for one small-model call per candidate.
* **Free-form preferences.** Easier to extract, but "newest wins" needs a key; a fixed vocabulary
  also tells the agent what it may act on.
* **A separate vector database or Redis.** One more service to run for a few rows per customer;
  rejected for the same reasons as in ADR-002.

## Consequences

* Each closed ticket costs one small-model call (plus one when a similar memory exists).
* The vocabulary limits what is remembered; new keys need a code change and a scenario.
* The pre-filter is tied to the embedding model and has little margin (the weakest duplicate
  scored 0.503); re-run `scripts/eval.py --suite memory` after changing the model.
* The memory store has its own embedding calls (the query embedding of the turn is not reused,
  because recall runs in parallel with the query builder); with local embeddings this costs a few
  milliseconds.
