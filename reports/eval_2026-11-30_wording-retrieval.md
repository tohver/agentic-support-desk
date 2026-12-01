# Evaluation report 2026-11-30_wording-retrieval

## Retrieval

Data set: `data/eval/retrieval.jsonl`: 423 queries, 392 answerable, 231 manually reviewed. Index: 261 chunks, embeddings `local:Snowflake/snowflake-arctic-embed-m-v1.5:512`. Document-level metrics.

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | search p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| 5. hybrid + rerank (MiniLM-L6 cross-encoder) | 0.849 | **0.980** | 0.992 | **0.904** | 0.906 | 1637.4 / 2307.3 |
| 6. hybrid + rerank (MiniLM) + query rewrite | 0.903 | **0.992** | 0.995 | **0.940** | 0.934 | 1493.2 / 2413.6 |

Search latency excludes the query embedding call (computed once, ~28 tokens per query); rows 1-2 are in-memory numpy searches, so their latency is not comparable with the database rows.

### Recall@5 by query type

| Pipeline | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|
| hybrid_rerank | 1.00 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 0.94 |
| hybrid_rerank_rewrite | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 |

- `hybrid_rerank`: median top rerank score on answerable queries 0.942; on unanswerable queries [0.0, 0.0, 0.0001, 0.0002, 0.0002, 0.0229, 0.2432, 0.3151, 0.3557, 0.3913, 0.4033, 0.4103, 0.4589, 0.6174, 0.6429, 0.6747, 0.684, 0.7344, 0.7611, 0.7614, 0.7662, 0.777, 0.7908, 0.8326, 0.8676, 0.905, 0.9182, 0.9688, 0.9784, 0.9823, 0.9877] (input for the evidence gate in M6).
- `hybrid_rerank_rewrite`: median top rerank score on answerable queries 0.990; on unanswerable queries [0.0, 0.0, 0.0001, 0.0002, 0.0002, 0.0423, 0.0597, 0.1214, 0.2214, 0.233, 0.353, 0.4364, 0.6246, 0.6602, 0.7079, 0.7208, 0.7344, 0.7611, 0.7614, 0.7634, 0.7662, 0.777, 0.7783, 0.905, 0.9614, 0.9656, 0.9694, 0.9736, 0.9798, 0.9823, 0.9913] (input for the evidence gate in M6).

### Evidence gate (top re-rank score >= 0.6754)

Share of queries that reach answer generation. Answerable: higher is better; unanswerable (31 queries): lower is better (the confidence model and the groundedness check still stand behind the gate).

| Pipeline | answerable | unanswerable | colloquial | followup | implicit | keyword | paraphrase | typo | vocabulary_gap |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_rerank | **0.661** | 0.484 | 0.90 | 0.75 | 0.65 | 0.88 | 0.94 | 0.92 | 0.16 |
| hybrid_rerank_rewrite | **0.824** | 0.548 | 1.00 | 1.00 | 0.65 | 0.88 | 0.94 | 0.98 | 0.68 |

### Change against the previous report

- `hybrid_rerank`: Recall@5 +0.043, MRR +0.063
