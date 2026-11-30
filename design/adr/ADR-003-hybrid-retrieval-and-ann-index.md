# ADR-003: Hybrid retrieval with re-ranking; HNSW parameters by scale

* Status: accepted (2026-11-28)
* Evidence: [retrieval ablation](../RAG.md), [ANN benchmark](../../reports/ann_benchmark_2026-11-28.md)

## Context

The knowledge base must be searched by meaning (paraphrases, typos) and by exact terms (plan names,
codes), filtered by tenant, fast enough for a chat reply (search p95 ≤ 50 ms at 100k chunks, target
N6). Today one tenant has 261 chunks; the design should not need to change at 100k–1M.

## Decision

1. **Retrieval:** dense search (HNSW over 512-d halfvec) and full-text search run in parallel, are
   fused with Reciprocal Rank Fusion, and the top 20 are re-ranked by a local cross-encoder
   (MiniLM-L6). Contextual chunk headers are part of the indexed text.
2. **Index type:** HNSW, not IVFFlat.
3. **Parameters by scale** (recall@10 against exact search, client-side latency):

   | Chunks per tenant | Setting | Recall@10 | p50 / p95 | Build | Size |
   |---|---|---|---|---|---|
   | ≤ ~10k (today: 261) | exact scan (planner's choice), index present | 1.000 | 3.4 / 5.6 ms at 10k | – | – |
   | ~100k | `m=16, ef_construction=64`, `ef_search=40` | 0.990 | 1.4 / 3.8 ms | 15 s | 130 MB |
   | ~1M | `m=32, ef_construction=128`, `ef_search=80` | 0.989 | 5.4 / 9.8 ms | 5.5 min | 1.6 GB |

   The production default is `m=16, ef_construction=64, ef_search=40`; `hnsw.iterative_scan =
   relaxed_order` is always on.

## Evidence and reasoning

* **Dense + re-rank carries the quality**; on the 224-query set, Recall@5 0.996, MRR 0.960.
  Full-text search added no measurable quality after re-ranking on this (synthetic) set, but costs
  ~1 ms in parallel today and protects exact-term queries; it stays, with the caveat below.
* **HNSW vs exact.** At 100k, HNSW is 12× faster than an exact scan at recall 0.99; at 1M, 26× faster
  (5.4 ms vs 139 ms). At 10k an exact scan (3.4 ms) is as fast as HNSW at high recall, so for today's
  261 chunks the planner correctly uses a sequential scan.
* **`m` matters at scale.** At 1M, `m=16, ef_construction=64` plateaus at recall 0.933 even with
  `ef_search=640`; `m=32, ef_construction=128` reaches 0.972 at `ef_search=40` and 0.999 at 160, at
  the price of a 3× longer build and +20 % index size.
* **IVFFlat rejected.** At 100k it needs `probes=50` (22 ms) for recall 0.984, where HNSW gives 0.99
  at 1.4 ms. It builds much faster (2 s vs 15 s), which does not matter for an index rebuilt rarely.
* **Filtered search.** With a 10 % tenant filter, plain HNSW returned only ~4 of 10 rows; iterative
  scans return all 10, but recall at `ef_search=40` is 0.69–0.74. Large tenants with selective
  filters need a higher `ef_search` or a partial index per tenant.
* **Build environment.** Parallel HNSW builds need shared memory up to `maintenance_work_mem`; Docker's
  default 64 MB `/dev/shm` fails, so the compose file sets `shm_size: 4gb`.

## Full-text search at scale: pruned query (revised in M9)

The OR query over all query lexemes is fine at 261 chunks but took **p50 621 ms, p95 1.9 s at 100k
chunks**, because common words (member, class, ...) match most rows and all of them are ranked.
Since M9 the sparse search keeps only the rarest ≤ 4 query lexemes that occur in at most 5 % of
the chunks (BM25's IDF idea); document frequencies live in `kb.lexeme_stats`, rebuilt by every
ingestion (`ts_stat`, 0.4 s at 100k chunks). Lexemes absent from the index are skipped, so they do
not take the four slots.

| 100k chunks, 231 queries | p50 | p95 | queries without a full-text match |
|---|---|---|---|
| every lexeme (M3–M8) | 621 ms | 1,942 ms | 1 |
| **rarest ≤ 4 lexemes, df ≤ 5 % (chosen)** | **25 ms** | **68 ms** | 18 |
| rarest ≤ 6, df ≤ 5 % | 26 ms | 113 ms | 18 |
| rarest ≤ 4, df ≤ 10 % | 45 ms | 113 ms | 5 |

Quality on the 261-chunk evaluation set (`reports/eval_2026-11-30.md`): with re-ranking, Recall@5
0.996 and MRR 0.959 (every lexeme: 0.996 / 0.957), so the production pipeline loses nothing.
Without the re-ranker the hybrid drops from 0.987 to 0.973 Recall@5, and full-text search alone
from 0.875 to 0.786: the pruned query is a candidate generator for the re-ranker, not a ranker on
its own. Queries without a full-text match are still answered by the dense search. Raw numbers:
`reports/fts_pruned_2026-11-30.json`. A BM25 extension (ParadeDB `pg_search`) remains the option
if the remaining p95 matters.

## Consequences

* Current scale needs no tuning; the path to 100k and 1M chunks is measured, not guessed.
* Target N6 (p95 ≤ 50 ms at 100k chunks): met for vector search (p95 3.8 ms); full-text search
  improved from 1.9 s to 68 ms p95 with the pruned query, still above the target.
* The benchmark is reproducible: `uv run python scripts/benchmark_ann.py` (about 10 minutes).
