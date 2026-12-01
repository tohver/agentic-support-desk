# Evaluation report 2026-11-30_wording-headers

## Retrieval

Data set: `data/eval/retrieval.jsonl`: 423 queries, 392 answerable, 231 manually reviewed. Index: 261 chunks, embeddings `local:Snowflake/snowflake-arctic-embed-m-v1.5:512`. Document-level metrics.

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | search p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| 3. dense + headers, 512-d halfvec, HNSW | 0.870 | **0.977** | 0.997 | **0.917** | 0.920 | 14.3 / 28.7 |
|    (sparse only, full-text) | 0.518 | **0.747** | 0.796 | **0.618** | 0.634 | 12.4 / 27.9 |
| 4. hybrid (dense + sparse, RRF) | 0.765 | **0.967** | 0.987 | **0.846** | 0.860 | 16.1 / 41.7 |
|    (dense + rerank, no sparse) | 0.860 | **0.974** | 0.992 | **0.908** | 0.909 | 1066.3 / 3294.5 |
| 5. hybrid + rerank (MiniLM-L6 cross-encoder) | 0.849 | **0.980** | 0.992 | **0.904** | 0.906 | 670.0 / 839.4 |

Search latency excludes the query embedding call (computed once, ~28 tokens per query); rows 1-2 are in-memory numpy searches, so their latency is not comparable with the database rows.

### Recall@5 by query type

| Pipeline | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|
| dense | 1.00 | 0.92 | 0.97 | 1.00 | 1.00 | 0.98 | 0.96 |
| sparse | 0.90 | 0.58 | 0.78 | 0.77 | 0.92 | 0.83 | 0.54 |
| hybrid | 0.98 | 0.96 | 0.97 | 0.98 | 1.00 | 0.98 | 0.93 |
| dense_rerank | 1.00 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.92 |
| hybrid_rerank | 1.00 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.94 |

- `dense_rerank`: median top rerank score on answerable queries 0.942; on unanswerable queries [0.0, 0.0, 0.0001, 0.0002, 0.0002, 0.0229, 0.2432, 0.3151, 0.3557, 0.3913, 0.4033, 0.4103, 0.4589, 0.6174, 0.6429, 0.6747, 0.684, 0.7344, 0.7611, 0.7614, 0.7662, 0.777, 0.7908, 0.8326, 0.8676, 0.905, 0.9182, 0.9688, 0.9784, 0.9823, 0.9877] (input for the evidence gate in M6).
- `hybrid_rerank`: median top rerank score on answerable queries 0.942; on unanswerable queries [0.0, 0.0, 0.0001, 0.0002, 0.0002, 0.0229, 0.2432, 0.3151, 0.3557, 0.3913, 0.4033, 0.4103, 0.4589, 0.6174, 0.6429, 0.6747, 0.684, 0.7344, 0.7611, 0.7614, 0.7662, 0.777, 0.7908, 0.8326, 0.8676, 0.905, 0.9182, 0.9688, 0.9784, 0.9823, 0.9877] (input for the evidence gate in M6).

### Evidence gate (top re-rank score >= 0.6754)

Share of queries that reach answer generation. Answerable: higher is better; unanswerable (31 queries): lower is better (the confidence model and the groundedness check still stand behind the gate).

| Pipeline | answerable | unanswerable | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|---|---|
| dense_rerank | **0.661** | 0.484 | 0.90 | 0.75 | 0.65 | 0.88 | 0.94 | 0.92 | 0.16 |
| hybrid_rerank | **0.661** | 0.484 | 0.90 | 0.75 | 0.65 | 0.88 | 0.94 | 0.92 | 0.16 |

### Change against the previous report

- `dense`: Recall@5 +0.000, MRR +0.024
- `sparse`: Recall@5 +0.074, MRR +0.052
- `hybrid`: Recall@5 +0.036, MRR +0.058
- `dense_rerank`: Recall@5 +0.028, MRR +0.061
- `hybrid_rerank`: Recall@5 +0.043, MRR +0.063
