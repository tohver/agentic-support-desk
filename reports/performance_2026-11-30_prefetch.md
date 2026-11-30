# Latency and cost 2026-11-30

Configuration: {"model_profile": "anthropic", "model_small": "anthropic:claude-haiku-5-5", "base_url_small": "https://claude.vocareum.com", "model_large": "anthropic:claude-sonnet-5-5", "base_url_large": "https://claude.vocareum.com", "embedding_profile": "local", "embedding": "local:Snowflake/snowflake-arctic-embed-m-v1.5:512", "reranker": "local:cross-encoder/ms-marco-MiniLM-L6-v2"}. Prompt cache: on. Prices: Anthropic list prices (Claude API models overview and prompt-caching docs), checked 2026-11-30. Cache reads 0.1x input (Sonnet 5.5: $0.10), 5-minute cache writes 1.25x, 1-hour writes 2x. The Vocareum proxy may bill differently. OpenAI models are not listed: no verified price, their cost is reported as n/a (tokens are still counted).

41 messages (each a new ticket) + 0 declined confirmations, sequential, real models, on a database copy. Wall time 422 s. Total model cost at list prices: $0.2280.

## Per route (first pass)

| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | cost per ticket mean (p50 / p95) | of which reply | outcomes |
|---|---|---|---|---|---|---|---|
| account | 6 | 7.66 / 8.33 s | 0.44 / 0.62 s | 4.33 | $0.0112 ($0.0111 / $0.0124) | $0.0111 | {'needs_info': 2, 'resolved': 4} |
| escalation | 2 | 5.40 / 5.57 s | 0.56 / 0.72 s | 3.5 | $0.0030 ($0.0030 / $0.0031) | $0.0029 | {'escalated': 2} |
| knowledge | 33 | 6.38 / 7.49 s | 0.43 / 0.80 s | 4.94 | $0.0047 ($0.0049 / $0.0056) | $0.0045 | {'resolved': 33} |

N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 6.375 s, p95 7.485 s.

Cost per ticket includes the background memory consolidation after the reply ('of which reply' excludes it). Declined confirmations: –.

## Per node (all routes, first pass)

| Node | n | p50 / p95 |
|---|---|---|
| account | 6 | 4.916 / 5.622 s |
| classifier | 41 | 1.698 / 2.256 s |
| context_loader | 41 | 0.467 / 0.814 s |
| escalation | 2 | 3.093 / 3.523 s |
| knowledge | 35 | 4.315 / 4.975 s |
| memory_consolidation | 41 | 0.001 / 0.001 s |
| persist | 41 | 0.019 / 0.041 s |
| preprocess | 41 | 0.001 / 0.003 s |
| query_builder | 41 | 0.427 / 0.773 s |
| supervisor | 41 | 0.002 / 0.007 s |
| tools | 6 | 0.791 / 0.964 s |

Parallel fan-out (classifier, context_loader, query_builder): sum of node times 2.56 / 3.48 s, wall time 1.70 / 2.26 s (p50 / p95).

## Per model

| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | cache writes | output tokens | cost |
|---|---|---|---|---|---|---|---|
| anthropic:claude-haiku-5-5 | 149 | 1.59 / 2.27 s | 202,162 | 69.7% | 0 | 11,529 | $0.0133 |
| anthropic:claude-sonnet-5-5 | 47 | 2.66 / 3.50 s | 128,697 | 51.1% | 16,961 | 7,376 | $0.2147 |

## Repeat pass (same questions, new tickets)

| Pass | latency p50 / p95 | cost per ticket p50 / p95 |
|---|---|---|
| first | 6.41 / 7.97 s | 0.0049 / 0.0119 USD |
| repeat | – | – |

Repeat pass handled by: {}.

## Caches (cumulative hits / misses after each set)

| After set | answer | query_embedding | retrieval |
|---|---|---|---|
| answers_first | 0 / 35 (0%) | 0 / 47 (0%) | 34 / 48 (41%) |
