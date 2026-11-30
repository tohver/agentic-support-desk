# Latency and cost 2026-11-30

Configuration: {"model_profile": "anthropic", "model_small": "anthropic:claude-haiku-5-5", "base_url_small": "https://claude.vocareum.com", "model_large": "anthropic:claude-sonnet-5-5", "base_url_large": "https://claude.vocareum.com", "embedding_profile": "local", "embedding": "local:Snowflake/snowflake-arctic-embed-m-v1.5:512", "reranker": "local:cross-encoder/ms-marco-MiniLM-L6-v2"}. Prompt cache: on. Prices: Anthropic list prices (Claude API models overview and prompt-caching docs), checked 2026-11-30. Cache reads 0.1x input (Sonnet 5.5: $0.10), 5-minute cache writes 1.25x, 1-hour writes 2x. The Vocareum proxy may bill differently. OpenAI models are not listed: no verified price, their cost is reported as n/a (tokens are still counted).

164 messages (each a new ticket) + 2 declined confirmations, sequential, real models, on a database copy. Wall time 1490 s. Total model cost at list prices: $0.7760.

## Per route (first pass)

| Route | n | latency p50 / p95 | first progress event p50 / p95 | model calls / msg | cost per ticket mean (p50 / p95) | of which reply | outcomes |
|---|---|---|---|---|---|---|---|
| account | 31 | 7.13 / 10.62 s | 0.41 / 0.81 s | 4.19 | $0.0091 ($0.0088 / $0.0123) | $0.0090 | {'needs_info': 15, 'resolved': 20} |
| escalation | 28 | 5.09 / 11.26 s | 0.29 / 0.73 s | 4.18 | $0.0043 ($0.0027 / $0.0137) | $0.0042 | {'escalated': 30} |
| knowledge | 58 | 6.57 / 9.69 s | 0.40 / 0.63 s | 4.91 | $0.0047 ($0.0047 / $0.0065) | $0.0046 | {'resolved': 93} |
| none | 2 | 7.09 / 7.80 s | 0.53 / 0.89 s | 3.0 | $0.0079 ($0.0079 / $0.0086) | $0.0079 | {'awaiting_confirmation': 2} |
| smalltalk | 4 | 0.52 / 0.53 s | – | 2.0 | $0.0001 ($0.0001 / $0.0001) | $0.0000 | {'resolved': 4} |

N5 (knowledge answers p50 ≤ 3 s, p95 ≤ 6 s): p50 6.566 s, p95 9.685 s.

Cost per ticket includes the background memory consolidation after the reply ('of which reply' excludes it). Declined confirmations: 2.04 / 2.26 s.

## Per node (all routes, first pass)

| Node | n | p50 / p95 |
|---|---|---|
| account | 40 | 4.419 / 7.556 s |
| classifier | 119 | 1.712 / 2.484 s |
| context_loader | 119 | 0.434 / 0.861 s |
| escalation | 28 | 2.819 / 3.430 s |
| knowledge | 65 | 4.252 / 6.492 s |
| memory_consolidation | 123 | 0.001 / 0.002 s |
| persist | 123 | 0.020 / 0.038 s |
| preprocess | 123 | 0.001 / 0.003 s |
| query_builder | 119 | 0.419 / 2.310 s |
| smalltalk | 4 | 0.000 / 0.000 s |
| supervisor | 119 | 0.003 / 0.007 s |
| tools | 38 | 0.026 / 1.108 s |

Parallel fan-out (classifier, context_loader, query_builder): sum of node times 2.60 / 4.21 s, wall time 1.72 / 2.55 s (p50 / p95).

## Per model

| Model | calls | latency p50 / p95 | input tokens | read from prompt cache | cache writes | output tokens | cost |
|---|---|---|---|---|---|---|---|
| anthropic:claude-haiku-5-5 | 388 | 1.63 / 2.48 s | 519,809 | 71.8% | 2,572 | 29,615 | $0.0332 |
| anthropic:claude-sonnet-5-5 | 160 | 2.65 / 3.96 s | 433,242 | 61.8% | 76,779 | 26,821 | $0.6643 |

## Repeat pass (same questions, new tickets)

| Pass | latency p50 / p95 | cost per ticket p50 / p95 |
|---|---|---|
| first | 6.65 / 8.75 s | 0.0049 / 0.0120 USD |
| repeat | 2.28 / 8.02 s | 0.0003 / 0.0118 USD |

Repeat pass handled by: {'knowledge': 35, 'escalation': 2, 'account': 4}.

## Caches (cumulative hits / misses after each set)

| After set | answer | query_embedding | retrieval |
|---|---|---|---|
| routing | 5 / 21 (19%) | 3 / 83 (3%) | 25 / 86 (23%) |
| answers_first | 5 / 58 (8%) | 3 / 129 (2%) | 62 / 132 (32%) |
| answers_repeat | 39 / 61 (39%) | 44 / 133 (25%) | 107 / 136 (44%) |

## Prompt caching: on vs off

Baseline: `reports/performance_2026-11-30_nocache.json` (same workload, prompt cache off).

| Route | latency p50 off → on | cost per ticket mean off → on |
|---|---|---|
| account | 6.75 → 7.13 s | $0.0191 → $0.0091 (-52%) |
| escalation | 5.27 → 5.09 s | $0.0053 → $0.0043 (-19%) |
| knowledge | 6.66 → 6.57 s | $0.0068 → $0.0047 (-30%) |
| none | 7.02 → 7.09 s | $0.0180 → $0.0079 (-56%) |
| smalltalk | 0.52 → 0.52 s | $0.0002 → $0.0001 (-38%) |
