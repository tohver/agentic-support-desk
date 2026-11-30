# Latency and cost 2026-11-30 (prompt cache off)

Configuration: {"model_profile": "anthropic", "model_small": "anthropic:claude-haiku-5-5", "base_url_small": "https://claude.vocareum.com", "model_large": "anthropic:claude-sonnet-5-5", "base_url_large": "https://claude.vocareum.com", "embedding_profile": "local", "embedding": "local:Snowflake/snowflake-arctic-embed-m-v1.5:512", "reranker": "local:cross-encoder/ms-marco-MiniLM-L6-v2"}. Prompt cache: off. Prices: Anthropic list prices (Claude API models overview and prompt-caching docs), checked 2026-11-30. Cache reads 0.1x input (Sonnet 5.5: $0.10), 5-minute cache writes 1.25x, 1-hour writes 2x. The Vocareum proxy may bill differently. OpenAI models are not listed: no verified price, their cost is reported as n/a (tokens are still counted).

164 messages (each a new ticket) + 2 declined confirmations, sequential, real models, on a database copy. Wall time 1468 s. Total model cost at list prices: $1.3202.

## Per route (first pass)

| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | cost per ticket mean (p50 / p95) | of which reply | outcomes |
|---|---|---|---|---|---|---|---|
| account | 32 | 6.75 / 9.26 s | 0.41 / 0.76 s | 4.06 | $0.0191 ($0.0191 / $0.0246) | $0.0190 | {'needs_info': 18, 'resolved': 18} |
| escalation | 28 | 5.27 / 9.95 s | 0.46 / 0.78 s | 4.07 | $0.0053 ($0.0030 / $0.0225) | $0.0051 | {'escalated': 30} |
| knowledge | 57 | 6.66 / 9.69 s | 0.41 / 0.72 s | 4.89 | $0.0068 ($0.0068 / $0.0085) | $0.0065 | {'resolved': 92} |
| none | 2 | 7.02 / 7.45 s | 0.45 / 0.47 s | 3.0 | $0.0180 ($0.0180 / $0.0184) | $0.0180 | {'awaiting_confirmation': 2} |
| smalltalk | 4 | 0.52 / 0.53 s | – | 1.75 | $0.0002 ($0.0002 / $0.0002) | $0.0000 | {'resolved': 4} |

N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 6.664 s, p95 9.692 s.

Cost per ticket includes the background memory consolidation after the reply ('of which reply' excludes it). Declined confirmations: 2.05 / 2.15 s.

## Per node (all routes, first pass)

| Node | n | p50 / p95 |
|---|---|---|
| account | 40 | 4.426 / 7.188 s |
| classifier | 119 | 1.737 / 2.726 s |
| context_loader | 119 | 0.466 / 0.848 s |
| escalation | 28 | 2.910 / 3.500 s |
| knowledge | 64 | 4.488 / 6.917 s |
| memory_consolidation | 123 | 0.001 / 0.001 s |
| persist | 123 | 0.020 / 0.038 s |
| preprocess | 123 | 0.001 / 0.002 s |
| query_builder | 119 | 0.455 / 2.222 s |
| smalltalk | 4 | 0.000 / 0.000 s |
| supervisor | 119 | 0.003 / 0.006 s |
| tools | 38 | 0.032 / 1.153 s |

Parallel fan-out (classifier, context_loader, query_builder): sum of node times 2.71 / 4.27 s, wall time 1.76 / 2.73 s (p50 / p95).

## Per model

| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | cache writes | output tokens | cost |
|---|---|---|---|---|---|---|---|
| anthropic:claude-haiku-5-5 | 379 | 1.66 / 2.61 s | 511,956 | 0.0% | 0 | 28,983 | $0.0657 |
| anthropic:claude-sonnet-5-5 | 159 | 2.68 / 4.05 s | 434,015 | 0.0% | 0 | 26,741 | $1.1354 |

## Repeat pass (same questions, new tickets)

| Pass | latency p50 / p95 | cost per ticket p50 / p95 |
|---|---|---|
| first | 6.75 / 8.47 s | 0.0071 / 0.0217 USD |
| repeat | 2.23 / 6.88 s | 0.0005 / 0.0217 USD |

Repeat pass handled by: {'knowledge': 35, 'escalation': 2, 'account': 4}.

## Caches (cumulative hits / misses after each set)

| After set | answer | query_embedding | retrieval |
|---|---|---|---|
| routing | 5 / 21 (19%) | 3 / 83 (3%) | 26 / 86 (23%) |
| answers_first | 5 / 57 (8%) | 3 / 130 (2%) | 62 / 133 (32%) |
| answers_repeat | 39 / 60 (39%) | 44 / 133 (25%) | 107 / 136 (44%) |
