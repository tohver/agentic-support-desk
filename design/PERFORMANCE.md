# Observability and performance

How the service shows what it does (traces, logs, metrics), where a reply's time and money go, and
which optimisations were kept because a measurement supported them.

## Observability

```
API request ──► AppServices: trace_id = uuid4().hex, per turn
                 │  run config: callbacks [TurnTracer, Langfuse handler], metadata {trace_id, ticket_id}
                 ▼
            LangGraph turn ──► every node, model call and tool call
                 │                 ├─► TurnTracer   → Prometheus metrics, turn log line, benchmark
                 │                 └─► Langfuse     → trace UI (optional, PII-masked)
                 ▼
            JSON log lines carry trace_id + ticket_id (also inside nodes and libraries)
            result.trace_id is returned to the client
```

| Signal | Where | Notes |
|---|---|---|
| Traces | Langfuse v4, self-hosted (`docker compose --profile tracing up -d`) | One trace per turn; Langfuse trace id = our `trace_id`; session = ticket; model, profile and tier in each generation's metadata; prompts pass through the PII mask; the Anthropic SDK's own OpenTelemetry spans are filtered out (they duplicated every call). |
| Turn trace | `observability/tracing.py` (`TurnTracer`, a LangChain callback) | Node spans, model calls with token kinds (uncached, cache read, cache write, output), tool calls, cost from `config/prices.json`. No network, works without Langfuse. |
| Logs | `observability/logging.py` | JSON lines (`LOG_FORMAT=json`): `trace_id` and `ticket_id` come from the graph run's metadata, so library logs inside a node are linked too; the whole line is PII-masked once more. One `turn_finished` line per turn with route, outcome, latency, model calls, cost and node times. |
| Metrics | `GET /metrics` (Prometheus) | `support_turn_seconds{handled_by}`, `support_first_event_seconds`, `support_node_seconds{node}`, `support_llm_seconds{model}`, `support_llm_tokens_total{model,kind}`, `support_llm_cost_usd_total{model}`, `support_turn_cost_usd{handled_by}`, `support_cache_hits/misses/hit_ratio{cache}` (query embedding, retrieval, answer), plus the API counters. |

Costs are list prices from the model provider's documentation (`config/prices.json`, with source
and date); the intermediary endpoint used for the measurements may bill differently. Langfuse shows token counts; it has no price for
Claude 5.5 models, so its cost column stays empty unless model prices are added there.

## Optimisations

| Lever | What | Where |
|---|---|---|
| Provider prompt caching | Claude: a cache breakpoint after the static system prompt (shared by all customers; the per-customer context is a second system block), and a moving breakpoint on the last message in the account agent's tool loop. OpenAI caches long prefixes automatically. | `llm.py` (`StructuredChatAnthropic`, `mark_prompt_cache`), account node |
| Speculative retrieval | The query builder starts the knowledge search while the classifier runs; the knowledge agent joins the running search (single flight) or reads its cached result. Local embeddings and re-ranker: costs CPU, not money. | `context.py`, `Retriever.prefetch` |
| Semantic answer cache | A sent knowledge answer is reused for a near-identical question (cosine ≥ 0.97) in the same tenant, KB version and language. Only for the first message of a ticket; the customer's first name is a placeholder; answers with masked personal data are not stored; in-process, TTL 1 h. | `rag/answer_cache.py`, knowledge node |
| Pruned full-text query | Only the rarest ≤ 4 query lexemes with document frequency ≤ 5 % (from `kb.lexeme_stats`, refreshed by ingestion). | `rag/retrieval.py`, `rag/ingest.py` |
| Built in from the start | Parallel fan-out (classifier ║ context loader ║ query builder), dense ║ sparse search, query-embedding and retrieval caches, evidence gate before the answer model, background memory consolidation. | |

## Results

Workload (`scripts/benchmark_latency.py`): every single-message test ticket of the routing set and
the 41 answerable English test questions, each as a new ticket through the API's service layer,
then the same 41 questions again (repeat pass); sequential, real models (Claude Haiku 5.5 /
Sonnet 5.5 through an intermediary endpoint, effort low), local embeddings and re-ranker, on a copy of the
database. 164 messages + 2 declined confirmations per run.
Reports: [`reports/performance_2026-11-30.md`](../reports/performance_2026-11-30.md) (all levers
on), `_nocache` (prompt cache off), `_noprefetch` / `_prefetch` (A/B on the 41 questions).

### Latency and cost per route (N5, N7)

| Route | n | latency p50 / p95 | first progress event p50 | model calls | cost per ticket (mean) |
|---|---|---|---|---|---|
| knowledge | 58 | 6.6 / 9.7 s | 0.40 s | 4.9 | $0.0047 |
| account | 31 | 7.1 / 10.6 s | 0.41 s | 4.2 | $0.0091 |
| escalation | 28 | 5.1 / 11.3 s | 0.29 s | 4.2 | $0.0043 |
| small talk | 4 | 0.5 s | – | 2 (memory only) | $0.0001 |
| knowledge, repeated question (answer cache) | 34 | 2.3 s (p50) | | 1 + memory | $0.0003 (p50) |

Cost per ticket includes the background memory consolidation (~$0.0001-0.0002 with Haiku); list
prices, see above. The whole run (166 turns) cost $0.78, about $5 per 1,000 tickets of this mix.

**N5 is not met** (knowledge p50 ≤ 3 s, p95 ≤ 6 s; since the condensed search below, 8.5 / 11.3 s).
Where the 6.6 s went before the condensed search, from the traces:

| Step (sequential) | p50 |
|---|---|
| classifier (Haiku), in parallel with context loader and query builder + speculative search | 1.7 s |
| answer (Sonnet, structured output) | 2.75 s |
| groundedness check (Haiku) | 1.6 s |
| search remainder, persistence, graph overhead | ~0.5 s |

Every model call through the intermediary endpoint takes at least ~1.5 s (Haiku p50 1.63 s for
~100 output tokens), and the knowledge path makes three in a row. Two levers remain, both decided
with the final evaluation, not here:

* the groundedness check had **weight 0** in the first calibration (it marked every answer as
  supported), so removing it would have saved ~1.6 s for nothing. **Decided later:** a stricter
  prompt made it informative (weight 0.27, it flagged all 5 wrong test answers), so it stays on
  the reply path ([ADR-004](adr/ADR-004-confidence-calibration.md) revision);
* answering speculatively in parallel with the classifier would save ~1.7 s but pays a Sonnet
  call for every account and escalation message (~45 % of the traffic).

**Streaming.** Customers see the first progress event after 0.3-0.4 s (p95 < 0.9 s). The
answer text is not streamed: it is a structured output that is sent or withdrawn only after its
check and calibrated confidence. Token streaming would show the first words at ~4.5 s instead of
6.6 s, but they could be withdrawn; not worth it while the check is on the path. With the check now carrying signal, this stays.

### What each lever changed

| Lever | Measurement | Result |
|---|---|---|
| Prompt caching | same 164 messages, cache off vs on | share of input read from the cache: Haiku 72 %, Sonnet 62 %; **total cost $1.32 → $0.78 (-41 %)**: account -52 %, knowledge -30 %, escalation -19 %. Latency unchanged (Haiku 1.66 → 1.63 s, Sonnet 2.68 → 2.65 s p50): the prompts are only ~2k tokens. Kept. |
| Speculative retrieval | 41 questions, prefetch off vs on | **knowledge node p50 5.18 → 4.32 s, route p50 7.31 → 6.38 s**; fan-out wall time unchanged (1.76 → 1.70 s); 34 of 35 searches were finished before the knowledge agent asked. Kept. |
| Parallel fan-out | node spans | sum of the three nodes 2.60 s, wall time 1.72 s (p50): saves ~0.9 s per message. |
| Semantic answer cache | repeat pass + routing set | repeated questions: **2.3 s and $0.0003** instead of 6.6 s and $0.0049 (p50; 34 of the 35 repeats that reached the knowledge agent were hits, 6 were routed elsewhere because the classifier is not deterministic). In the routing set it hit 5 times, all genuine paraphrases ("How much does a personal training session cost?" / "How much is a personal training session?"; checked by hand). Kept, with the limits above. |
| Pruned full-text query | ANN benchmark at 100k chunks + retrieval eval | p95 **1.9 s → 68 ms** (N6 target 50 ms: close, not met); retrieval quality unchanged after re-ranking ([ADR-003](adr/ADR-003-hybrid-retrieval-and-ann-index.md)). Kept. |
| Query-embedding / retrieval caches | cache counters | the retrieval cache mostly serves the prefetch; exact repeats hit both. |

### Condensed search for everyday wording (2026-11-30)

Messages longer than 12 words are now rewritten into a short search question before the search
(the fix for customers who describe their need in everyday words, see [RAG](RAG.md)). Same
benchmark, now 198 messages because the answer set grew
([report](../reports/performance_2026-11-30_wording.md)); compared on the 53 knowledge messages
present in both runs:

| Knowledge route p50 | before | after |
|---|---|---|
| short messages (16), not rewritten | 6.42 s | 6.34 s |
| long messages (37), rewritten | 6.63 s | **8.82 s** |
| query builder node | 0.41 s | 2.14 s |
| knowledge node waiting for the search | 0.01 s | 1.24 s |

Whole route: p50 / p95 **8.5 / 11.3 s** (was 6.6 / 9.7 s); cost per ticket unchanged ($0.0045).
The rewrite (2.1 s) outlasts the classifier it runs beside (+0.4 s), and the search can only
start after it, so the speculative search no longer finishes before the knowledge agent needs it
(+1.2 s). Accepted for now: these customers went from 4 to 18 answered out of 30.

**Open: win the 2.2 s back.** Proposal, in order of expected gain:

1. Search with the original message at once, as before, and with the condensed question when the
   rewrite returns; use the first result if its top score is already high (most long messages
   that reuse the article's words) and wait for the second only otherwise. Expected: −1.2 s on
   those messages; the switch score is calibrated like the evidence gate.
2. Let the query builder return as soon as the classifier is done and finish the rewrite in the
   background (the fan-out stops waiting for the slower call): −0.4 s.
3. Ask the classifier for the search question as one more structured field instead of a second
   Haiku call: one call less per message, but the routing suite has to be re-run.

### Limitations

* One machine, one endpoint, sequential requests: the numbers show where time goes, not capacity.
  Concurrency and a multi-worker deployment need a shared rate limiter and answer cache.
* Models were called through an intermediary endpoint, not the providers' APIs directly; its
  latency dominates, so the absolute numbers are not the models' own.
* Prices are list prices; the endpoint's billing is not visible here.
* The routing tickets are single messages; account conversations in real use have more turns,
  where the moving cache breakpoint in the tool loop matters more.
