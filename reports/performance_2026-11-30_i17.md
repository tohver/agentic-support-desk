# Latency and cost 2026-11-30

Configuration: {"model_profile": "anthropic", "model_small": "anthropic:claude-haiku-5-5", "base_url_small": "https://claude.vocareum.com", "model_large": "anthropic:claude-sonnet-5-5", "base_url_large": "https://claude.vocareum.com", "embedding_profile": "local", "embedding": "local:Snowflake/snowflake-arctic-embed-m-v1.5:512", "reranker": "local:cross-encoder/ms-marco-MiniLM-L6-v2"}. Prompt cache: on. Prices: Anthropic list prices (Claude API models overview and prompt-caching docs), checked 2026-11-30. Cache reads 0.1x input (Sonnet 5.5: $0.10), 5-minute cache writes 1.25x, 1-hour writes 2x. The Vocareum proxy may bill differently. OpenAI models are not listed: no verified price, their cost is reported as n/a (tokens are still counted).

198 messages (each a new ticket) + 0 declined confirmations, sequential, real models, on a database copy. Wall time 2203 s. Total model cost at list prices: $1.0819.

## Per route (first pass)

| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | cost per ticket mean (p50 / p95) | of which reply | outcomes |
|---|---|---|---|---|---|---|---|
| account | 36 | 7.65 / 10.81 s | 0.28 / 0.90 s | 4.56 | $0.0100 ($0.0099 / $0.0147) | $0.0099 | {'needs_info': 25, 'resolved': 24} |
| escalation | 34 | 6.67 / 14.49 s | 0.24 / 0.60 s | 5.15 | $0.0057 ($0.0028 / $0.0166) | $0.0056 | {'escalated': 39} |
| knowledge | 66 | 8.53 / 11.32 s | 0.24 / 0.58 s | 5.47 | $0.0045 ($0.0050 / $0.0062) | $0.0044 | {'needs_info': 1, 'resolved': 105} |
| smalltalk | 4 | 0.54 / 0.56 s | – | 1.75 | $0.0001 ($0.0001 / $0.0001) | $0.0000 | {'resolved': 4} |

N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 8.527 s, p95 11.325 s.

Cost per ticket includes the background memory consolidation after the reply ('of which reply' excludes it). Declined confirmations: –.

## Per node (all routes, first pass)

| Node | n | p50 / p95 |
|---|---|---|
| account | 42 | 4.892 / 6.400 s |
| classifier | 136 | 1.785 / 2.368 s |
| context_loader | 136 | 0.259 / 0.747 s |
| escalation | 34 | 3.092 / 4.536 s |
| knowledge | 75 | 5.634 / 8.461 s |
| memory_consolidation | 140 | 0.002 / 0.004 s |
| persist | 140 | 0.028 / 0.041 s |
| preprocess | 140 | 0.004 / 0.006 s |
| query_builder | 136 | 2.171 / 2.675 s |
| smalltalk | 4 | 0.001 / 0.003 s |
| supervisor | 136 | 0.006 / 0.014 s |
| tools | 41 | 0.079 / 2.212 s |

Parallel fan-out (classifier, context_loader, query_builder): sum of node times 4.19 / 5.36 s, wall time 2.20 / 2.78 s (p50 / p95).

## Per model

| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | cache writes | output tokens | cost |
|---|---|---|---|---|---|---|---|
| anthropic:claude-haiku-5-5 | 521 | 1.78 / 2.39 s | 635,965 | 68.6% | 0 | 37,740 | $0.0432 |
| anthropic:claude-sonnet-5-5 | 186 | 2.76 / 4.20 s | 515,580 | 61.1% | 93,195 | 32,957 | $0.8083 |

## Repeat pass (same questions, new tickets)

| Pass | latency p50 / p95 | cost per ticket p50 / p95 |
|---|---|---|
| first | 9.09 / 13.06 s | 0.0052 / 0.0150 USD |
| repeat | 3.09 / 12.24 s | 0.0004 / 0.0143 USD |

Repeat pass handled by: {'knowledge': 40, 'account': 13, 'escalation': 5}.

## Caches (cumulative hits / misses after each set)

| After set | answer | query_embedding | retrieval |
|---|---|---|---|
| routing | 6 / 20 (23%) | 4 / 83 (5%) | 14 / 97 (13%) |
| answers_first | 6 / 66 (8%) | 4 / 153 (3%) | 15 / 212 (7%) |
| answers_repeat | 43 / 73 (37%) | 38 / 191 (17%) | 22 / 284 (7%) |
