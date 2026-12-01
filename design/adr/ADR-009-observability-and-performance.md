# ADR-009: Observability and performance levers

Status: accepted (2026-11-30)

## Context

The service needs traces, logs and metrics that show where a reply's time and money go (targets
N5, N7), and the levers that reduce them should be kept only if a measurement supports them. The
models run through an intermediary endpoint (Claude Haiku 5.5 / Sonnet 5.5) with ~1.5 s per call.

## Decision

1. **Own per-turn tracer + optional Langfuse.** A LangChain callback (`TurnTracer`) records node
   spans, model calls with token kinds and cost (price table with source and date), and tool
   calls. It feeds Prometheus metrics, one structured log line per turn and the benchmark. Langfuse
   v4 (self-hosted, compose profile `tracing`) receives the same runs when keys are set; its trace
   id is the API's `trace_id`, which is also in every JSON log line and in the response.
   Prompts and outputs pass through the PII mask; the Anthropic SDK's own OpenTelemetry spans are
   not exported (they duplicated every call and bypassed the mask).
2. **Prompt caching** for Claude: a breakpoint after the static instructions (per-customer context
   moved to a second system block) and a moving one in the account agent's tool loop.
3. **Speculative retrieval:** the query builder starts the search while the classifier runs;
   the knowledge agent joins it (single flight).
4. **Semantic answer cache** for generic knowledge answers: cosine ≥ 0.97, same tenant, KB version
   and language, first message of a ticket only, customer name as a placeholder, nothing with
   masked personal data, in-process with a TTL.
5. **Pruned full-text query** (rarest ≤ 4 lexemes, document frequency ≤ 5 %): see ADR-003.

## Measurements (design/PERFORMANCE.md)

| Lever | Effect |
|---|---|
| Prompt caching | total cost -41 % on 164 messages (account -52 %, knowledge -30 %); latency unchanged |
| Speculative retrieval | knowledge route p50 7.3 → 6.4 s; fan-out time unchanged |
| Answer cache | repeated question 6.6 s → 2.3 s, $0.0049 → $0.0003 (p50) |
| Pruned full-text query | p95 at 100k chunks 1.9 s → 68 ms, no quality loss after re-ranking |

## Consequences

* N7 is reported per route (knowledge $0.0047, account $0.0091, escalation $0.0043 per ticket at
  list prices). N5 is **not** met (knowledge p50 6.6 s): three sequential model calls of ≥ 1.5 s
  each. The groundedness check is one of them; at first it had weight 0 in the confidence
  model; a stricter prompt made it informative (stricter prompt, weight 0.27), so it stays on the path.
* Answer text is not streamed token by token; the first progress event arrives after ~0.4 s.
* The answer cache, rate limiter and per-ticket lock are in-process: several API workers need a
  shared store.
* Alternatives not taken: OpenTelemetry directly (Langfuse already speaks it and adds the LLM
  views); LangSmith (hosted, decision D5 chose self-hosting); a speculative answer in parallel
  with the classifier (~1.7 s faster, but a Sonnet call wasted on ~45 % of messages).
