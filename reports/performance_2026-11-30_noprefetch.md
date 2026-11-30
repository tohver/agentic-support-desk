# Latency and cost 2026-11-30

Configuration: {"model_profile": "anthropic", "model_small": "anthropic:claude-haiku-5-5", "base_url_small": "https://claude.vocareum.com", "model_large": "anthropic:claude-sonnet-5-5", "base_url_large": "https://claude.vocareum.com", "embedding_profile": "local", "embedding": "local:Snowflake/snowflake-arctic-embed-m-v1.5:512", "reranker": "local:cross-encoder/ms-marco-MiniLM-L6-v2"}. Prompt cache: on. Prices: Anthropic list prices (Claude API models overview and prompt-caching docs), checked 2026-11-30. Cache reads 0.1x input (Sonnet 5.5: $0.10), 5-minute cache writes 1.25x, 1-hour writes 2x. The Vocareum proxy may bill differently. OpenAI models are not listed: no verified price, their cost is reported as n/a (tokens are still counted).

41 messages (each a new ticket) + 0 declined confirmations, sequential, real models, on a database copy. Wall time 460 s. Total model cost at list prices: $0.2240.

## Per route (first pass)

| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | cost per ticket mean (p50 / p95) | of which reply | outcomes |
|---|---|---|---|---|---|---|---|
| account | 5 | 7.72 / 8.77 s | 0.41 / 0.70 s | 4.2 | $0.0113 ($0.0120 / $0.0121) | $0.0112 | {'needs_info': 2, 'resolved': 3} |
| escalation | 2 | 6.70 / 6.83 s | 0.45 / 0.52 s | 4.0 | $0.0030 ($0.0030 / $0.0030) | $0.0029 | {'escalated': 2} |
| knowledge | 34 | 7.30 / 8.47 s | 0.39 / 0.69 s | 4.91 | $0.0048 ($0.0049 / $0.0056) | $0.0046 | {'resolved': 34} |

N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 7.305 s, p95 8.471 s.

Cost per ticket includes the background memory consolidation after the reply ('of which reply' excludes it). Declined confirmations: –.

## Per node (all routes, first pass)

| Node | n | p50 / p95 |
|---|---|---|
| account | 5 | 4.768 / 5.729 s |
| classifier | 41 | 1.758 / 2.502 s |
| context_loader | 41 | 0.436 / 0.734 s |
| escalation | 2 | 3.369 / 3.782 s |
| knowledge | 36 | 5.184 / 6.226 s |
| memory_consolidation | 41 | 0.001 / 0.001 s |
| persist | 41 | 0.021 / 0.055 s |
| preprocess | 41 | 0.001 / 0.003 s |
| query_builder | 41 | 0.385 / 0.709 s |
| supervisor | 41 | 0.003 / 0.012 s |
| tools | 5 | 0.946 / 1.086 s |

Parallel fan-out (classifier, context_loader, query_builder): sum of node times 2.59 / 3.52 s, wall time 1.76 / 2.52 s (p50 / p95).

## Per model

| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | cache writes | output tokens | cost |
|---|---|---|---|---|---|---|---|
| anthropic:claude-haiku-5-5 | 150 | 1.60 / 2.36 s | 204,420 | 69.3% | 0 | 11,768 | $0.0136 |
| anthropic:claude-sonnet-5-5 | 46 | 2.79 / 3.71 s | 121,982 | 49.7% | 13,925 | 7,462 | $0.2104 |

## Repeat pass (same questions, new tickets)

| Pass | latency p50 / p95 | cost per ticket p50 / p95 |
|---|---|---|
| first | 7.30 / 8.84 s | 0.0051 / 0.0120 USD |
| repeat | – | – |

Repeat pass handled by: {}.

## Caches (cumulative hits / misses after each set)

| After set | answer | query_embedding | retrieval |
|---|---|---|---|
| answers_first | 0 / 36 (0%) | 0 / 46 (0%) | 0 / 41 (0%) |
