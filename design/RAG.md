# Retrieval design and results

How the knowledge base is indexed and searched, what each stage contributed on the evaluation set,
and what the numbers do *not* show. Full report: [`reports/eval_2026-11-28.md`](../reports/eval_2026-11-28.md).

## Pipeline

```
ingest:  article ─► heading-aware chunks (261, median 75 tokens) ─► contextual header
         ("Title > Section. one-sentence context", small LLM, cached) ─► embedding
         (text-embedding-3-small, 512-d) ─► PostgreSQL: halfvec + HNSW, generated tsvector + GIN

query:   [follow-up? ─► standalone rewrite (small LLM)]
         ─► dense top 30 (HNSW) ║ full-text top 30 (OR of stemmed lexemes)   (parallel)
         ─► Reciprocal Rank Fusion (k = 60) top 20
         ─► cross-encoder re-rank (MiniLM-L6, CPU) top 5
         ─► parent expansion (whole article), one block per article,
            strongest evidence first and last, token budget
```

Ingestion is incremental (content hash per chunk, only changed chunks are re-embedded), and the index
records the embedding model and dimensions; retrieval refuses to query an index built with a
different model.

## Evaluation set

`data/eval/retrieval.jsonl`: 231 queries, 224 answerable, **all reviewed by a person** (one query
rewritten).

* Two queries per article, of four styles: paraphrase, colloquial, keyword, typo (typos injected
  programmatically with a fixed seed, because the LLM ignored the instruction).
* 24 multi-turn follow-ups ("And what about changing it to German?") with the earlier turn as context.
* 14 out-of-scope questions; an LLM judge found that 7 are answered by implication (e.g. "Do you accept
  Pix?" → the payment-methods article), the other 7 have no answer.
* Labels: source article (grade 2) plus every other article that an LLM judge found to contain the
  answer among the top-8 candidates (grade 1); 38 queries have more than one relevant article.

## Results (document level, 224 answerable queries)

| Pipeline | Recall@1 | Recall@5 | MRR | search p50 |
|---|---|---|---|---|
| dense, chunk text only (1536-d float, exact) | 0.862 | 0.982 | 0.909 | – |
| + contextual headers (1536-d float, exact) | 0.897 | 0.991 | 0.935 | – |
| + 512-d halfvec in HNSW | 0.906 | 0.982 | 0.939 | 12 ms |
| hybrid (dense + full-text, RRF) | 0.826 | 0.969 | 0.889 | 12 ms |
| dense + re-rank | 0.933 | 0.996 | 0.959 | 402 ms |
| hybrid + re-rank (MiniLM-L6) | 0.929 | 0.996 | 0.956 | 417 ms |
| hybrid + re-rank (bge-reranker-base) | 0.906 | 1.000 | 0.945 | 2485 ms |
| **hybrid + re-rank + query rewrite (production)** | **0.933** | **0.996** | **0.960** | 421 ms |

Targets: Recall@5 ≥ 0.90 and MRR ≥ 0.75. Both are met. The production row varies slightly between
runs (Recall@5 0.996–1.000, MRR 0.960–0.961) because the follow-up rewrite is an LLM call.

## What each stage contributed

* **Contextual headers** gave the clearest gain: Recall@1 +3.5 pp and MRR +0.026 over raw chunk text.
* **512-d halfvec** instead of 1536-d float32 costs nothing measurable (MRR 0.939 vs 0.935) at 1/6
  of the storage per vector.
* **Full-text search fused with RRF hurts on its own** (MRR 0.939 → 0.889): full-text ranks are much
  weaker here (Recall@1 0.643), and equal-weight RRF lets them push good dense hits down.
* **After re-ranking, hybrid and dense-only are equal on this set** (Recall@5 0.996 both; MRR 0.956 vs
  0.959). Full-text search is kept because it costs ~1 ms extra in parallel and protects exact terms
  (plan names, codes, error messages) that the synthetic queries rarely contain, but **this set gives
  no evidence that it helps**. Revisit with real customer queries.
* **Re-ranking** fixes the order: Recall@1 0.826 → 0.929. It is also the most expensive stage
  (~400 ms on CPU).
* **bge-reranker-base** is not better than MiniLM-L6 on this set (MRR 0.945 vs 0.956) and is 6×
  slower on CPU, so MiniLM-L6 is the default (decision D4).
* **Query rewrite** adds +0.004 MRR, within run-to-run noise.

## Limitations (read before trusting the numbers)

1. **The set is probably too easy.** Queries were generated from the same facts the articles were
   written from, so vocabulary overlaps. Dense search alone already reaches Recall@5 0.98. Differences
   between the top rows are 1–3 queries (1 query = 0.45 pp), well within noise. Real customer
   messages would be harder; the set should be extended with real or adversarial queries.
2. **The follow-ups do not test the rewrite well.** 7 of 24 follow-ups are self-contained, so only
   17 really depend on the earlier turn, and even without the rewrite dense search finds most of
   them. The multi-turn conversation suite (M7) tests this more directly.
3. **The re-ranker score alone is not a safe evidence gate.** Six of seven unanswerable questions get
   a top score ≤ 0.014, but "How do I become a PulseFit franchise owner?" scores 0.867 against the
   age-rules article. This is why the answer step adds a groundedness check and a calibrated
   confidence model (M6) instead of relying on one threshold.
4. **Latency is dominated by remote calls, not search.** The query embedding through the proxy takes
   0.6–1.2 s, re-ranking ~0.4 s, the SQL searches ~12 ms. Caching and parallel steps are addressed in
   M9.

## Engineering notes

* Query vectors are rounded to 4 significant digits before the SQL call (halfvec keeps ~3.3): the
  dense query went from 52 ms to 11 ms on Docker/Windows with an identical top-30.
* Full-text search uses OR semantics over stemmed lexemes; `websearch_to_tsquery` (AND) matched almost
  nothing for natural-language questions.
* Since M9 the full-text query keeps only the rarest ≤ 4 query lexemes (document frequency ≤ 5 %,
  from `kb.lexeme_stats`): p95 at 100k chunks 1.9 s → 68 ms, the same Recall@5 / MRR after
  re-ranking (0.996 / 0.959 vs 0.996 / 0.957). The search also starts speculatively in the query
  builder, in parallel with the classifier ([design/PERFORMANCE.md](PERFORMANCE.md)).
* Latencies were measured on an otherwise idle machine; an earlier run overlapping with another job
  was discarded.
* HNSW vs exact search at scale (10k–1M vectors) is measured in the
  [ANN benchmark](../reports/ann_benchmark_2026-11-28.md); parameters and the full-text scaling
  problem are discussed in [ADR-003](adr/ADR-003-hybrid-retrieval-and-ann-index.md).
