# Evaluation report 2026-11-30_wording-baseline

## Retrieval

Data set: `data/eval/retrieval.jsonl`: 423 queries, 392 answerable, 231 manually reviewed. Index: 261 chunks, embeddings `local:Snowflake/snowflake-arctic-embed-m-v1.5:512`. Document-level metrics.

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | search p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| 3. dense + headers, 512-d halfvec, HNSW | 0.834 | **0.977** | 0.995 | **0.893** | 0.899 | 18.4 / 42.9 |
|    (sparse only, full-text) | 0.487 | **0.673** | 0.712 | **0.565** | 0.568 | 10.6 / 18.7 |
| 4. hybrid (dense + sparse, RRF) | 0.684 | **0.931** | 0.972 | **0.788** | 0.814 | 17.6 / 68.9 |
|    (dense + rerank, no sparse) | 0.778 | **0.946** | 0.972 | **0.847** | 0.858 | 2177.8 / 6132.6 |
| 5. hybrid + rerank (MiniLM-L6 cross-encoder) | 0.776 | **0.936** | 0.969 | **0.842** | 0.856 | 550.8 / 2795.6 |

Search latency excludes the query embedding call (computed once, ~28 tokens per query); rows 1-2 are in-memory numpy searches, so their latency is not comparable with the database rows.

### Recall@5 by query type

| Pipeline | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|
| dense | 1.00 | 0.96 | 1.00 | 1.00 | 0.98 | 0.98 | 0.94 |
| sparse | 0.83 | 0.58 | 0.82 | 0.88 | 0.71 | 0.85 | 0.28 |
| hybrid | 1.00 | 0.96 | 0.96 | 1.00 | 0.94 | 0.98 | 0.80 |
| dense_rerank | 1.00 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.80 |
| hybrid_rerank | 1.00 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.76 |

- `dense_rerank`: median top rerank score on answerable queries 0.846; on unanswerable queries [0.0, 0.0, 0.0001, 0.0001, 0.0001, 0.0051, 0.0138, 0.0188, 0.0454, 0.1043, 0.1796, 0.3066, 0.3114, 0.4441, 0.4497, 0.5084, 0.6197, 0.6224, 0.6251, 0.638, 0.6547, 0.7204, 0.7542, 0.7674, 0.7876, 0.8583, 0.8673, 0.9372, 0.9381, 0.959, 0.9847] (input for the evidence gate in M6).
- `hybrid_rerank`: median top rerank score on answerable queries 0.836; on unanswerable queries [0.0, 0.0, 0.0001, 0.0001, 0.0001, 0.0051, 0.0138, 0.0188, 0.0454, 0.1043, 0.1796, 0.3066, 0.3114, 0.4441, 0.4497, 0.5084, 0.6197, 0.6224, 0.6251, 0.638, 0.6547, 0.7204, 0.7542, 0.7674, 0.7876, 0.8583, 0.8673, 0.9372, 0.9381, 0.959, 0.9847] (input for the evidence gate in M6).

### Evidence gate (top re-rank score >= 0.6754)

Share of queries that reach answer generation. Answerable: higher is better; unanswerable (31 queries): lower is better (the confidence model and the groundedness check still stand behind the gate).

| Pipeline | answerable | unanswerable | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|---|---|
| dense_rerank | **0.561** | 0.323 | 0.83 | 0.62 | 0.52 | 0.94 | 0.80 | 0.83 | 0.00 |
| hybrid_rerank | **0.559** | 0.323 | 0.83 | 0.62 | 0.51 | 0.94 | 0.80 | 0.83 | 0.00 |

### Change against the previous report

- `sparse`: Recall@5 -0.112, MRR -0.118
- `hybrid`: Recall@5 -0.042, MRR -0.099
- `hybrid_rerank`: Recall@5 -0.059, MRR -0.118
