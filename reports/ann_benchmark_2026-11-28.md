# ANN benchmark 2026-11-28

PostgreSQL 18.7 (Debian 18.7-1.pgdg12+2) + pgvector 0.8.7 in Docker (host with 22 logical CPUs). Synthetic clustered 512-d vectors (2000 topic centroids), stored as halfvec; 200 held-out queries; recall@10 against an exact numpy search over the same float16 values. Latency is client-side (psycopg, binary parameters) per query, sequential.

![recall vs latency](ann/recall_latency_2026-11-28.png)

## Exact search (sequential scan, no index)

| Vectors | p50 ms | p95 ms |
|---|---|---|
| 10,000 | 3.4 | 5.6 |
| 100,000 | 16.5 | 21.5 |
| 1,000,000 | 139.2 | 150.5 |

## Index builds

| Vectors | Index | Params | Build (s) | Size (MB) |
|---|---|---|---|---|
| 10,000 | hnsw | m=8, ef_construction=64 | 2.1 | 13 |
| 10,000 | hnsw | m=8, ef_construction=128 | 2.0 | 13 |
| 10,000 | hnsw | m=16, ef_construction=64 | 2.1 | 13 |
| 10,000 | hnsw | m=16, ef_construction=128 | 2.4 | 13 |
| 10,000 | hnsw | m=32, ef_construction=64 | 3.6 | 16 |
| 10,000 | hnsw | m=32, ef_construction=128 | 4.1 | 16 |
| 100,000 | hnsw | m=8, ef_construction=64 | 7.6 | 130 |
| 100,000 | hnsw | m=8, ef_construction=128 | 12.7 | 130 |
| 100,000 | hnsw | m=16, ef_construction=64 | 15.0 | 130 |
| 100,000 | hnsw | m=16, ef_construction=128 | 26.7 | 130 |
| 100,000 | hnsw | m=32, ef_construction=64 | 25.9 | 156 |
| 100,000 | hnsw | m=32, ef_construction=128 | 53.7 | 156 |
| 100,000 | ivfflat | lists=100 | 2.0 | 112 |
| 1,000,000 | hnsw | m=16, ef_construction=64 | 112.2 | 1302 |
| 1,000,000 | hnsw | m=32, ef_construction=128 | 328.8 | 1563 |

## Recall and latency

**10,000 vectors, hnsw (m=8, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.405 | 0.64 | 1.04 |
| 20 | 0.540 | 0.87 | 1.86 |
| 40 | 0.656 | 0.94 | 1.98 |
| 80 | 0.752 | 1.30 | 2.15 |
| 160 | 0.845 | 1.72 | 2.36 |
| 320 | 0.926 | 2.80 | 4.14 |
| 640 | 0.980 | 5.30 | 9.88 |

**10,000 vectors, hnsw (m=8, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.465 | 0.61 | 0.87 |
| 20 | 0.606 | 0.68 | 0.93 |
| 40 | 0.710 | 0.89 | 2.25 |
| 80 | 0.781 | 1.07 | 1.36 |
| 160 | 0.863 | 1.76 | 3.28 |
| 320 | 0.940 | 2.89 | 4.81 |
| 640 | 0.983 | 4.82 | 7.34 |

**10,000 vectors, hnsw (m=16, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.618 | 0.78 | 1.07 |
| 20 | 0.725 | 0.89 | 1.17 |
| 40 | 0.797 | 1.20 | 1.74 |
| 80 | 0.872 | 1.74 | 2.23 |
| 160 | 0.944 | 2.57 | 3.57 |
| 320 | 0.986 | 4.30 | 7.61 |
| 640 | 1.000 | 5.78 | 8.27 |

**10,000 vectors, hnsw (m=16, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.653 | 0.84 | 1.65 |
| 20 | 0.745 | 0.91 | 1.50 |
| 40 | 0.803 | 1.30 | 2.30 |
| 80 | 0.876 | 1.78 | 2.77 |
| 160 | 0.947 | 3.35 | 7.17 |
| 320 | 0.987 | 4.68 | 7.89 |
| 640 | 0.999 | 6.80 | 11.02 |

**10,000 vectors, hnsw (m=32, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.777 | 1.11 | 1.90 |
| 20 | 0.828 | 1.39 | 1.88 |
| 40 | 0.889 | 1.98 | 2.60 |
| 80 | 0.943 | 3.21 | 4.72 |
| 160 | 0.988 | 4.49 | 6.65 |
| 320 | 0.999 | 6.57 | 10.33 |
| 640 | 1.000 | 8.08 | 12.70 |

**10,000 vectors, hnsw (m=32, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.778 | 1.14 | 2.09 |
| 20 | 0.837 | 1.30 | 1.80 |
| 40 | 0.901 | 1.92 | 2.86 |
| 80 | 0.957 | 2.89 | 4.32 |
| 160 | 0.991 | 4.61 | 6.41 |
| 320 | 0.999 | 6.34 | 7.86 |
| 640 | 1.000 | 7.82 | 10.35 |

**100,000 vectors, hnsw (m=8, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.588 | 0.72 | 1.19 |
| 20 | 0.798 | 0.84 | 1.16 |
| 40 | 0.941 | 1.01 | 1.54 |
| 80 | 0.995 | 1.59 | 2.78 |
| 160 | 0.995 | 2.76 | 3.79 |
| 320 | 0.996 | 5.32 | 7.07 |
| 640 | 0.996 | 9.31 | 12.35 |

**100,000 vectors, hnsw (m=8, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.709 | 0.94 | 1.33 |
| 20 | 0.904 | 0.99 | 1.32 |
| 40 | 0.965 | 1.06 | 1.48 |
| 80 | 1.000 | 1.81 | 2.72 |
| 160 | 1.000 | 3.09 | 4.50 |
| 320 | 1.000 | 5.13 | 7.09 |
| 640 | 1.000 | 9.62 | 17.10 |

**100,000 vectors, hnsw (m=16, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.857 | 1.02 | 1.71 |
| 20 | 0.955 | 1.12 | 2.28 |
| 40 | 0.990 | 1.43 | 3.78 |
| 80 | 1.000 | 2.32 | 3.48 |
| 160 | 1.000 | 4.03 | 6.27 |
| 320 | 1.000 | 7.20 | 10.98 |
| 640 | 1.000 | 12.66 | 18.13 |

**100,000 vectors, hnsw (m=16, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.888 | 0.96 | 1.40 |
| 20 | 0.984 | 1.26 | 1.99 |
| 40 | 1.000 | 1.61 | 2.21 |
| 80 | 1.000 | 3.00 | 5.17 |
| 160 | 1.000 | 4.83 | 6.43 |
| 320 | 1.000 | 8.79 | 17.52 |
| 640 | 1.000 | 16.65 | 29.67 |

**100,000 vectors, hnsw (m=32, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.925 | 1.21 | 1.98 |
| 20 | 0.985 | 1.15 | 1.72 |
| 40 | 0.995 | 1.59 | 3.21 |
| 80 | 1.000 | 3.89 | 8.08 |
| 160 | 1.000 | 6.12 | 12.39 |
| 320 | 1.000 | 11.17 | 17.62 |
| 640 | 1.000 | 20.48 | 40.14 |

**100,000 vectors, hnsw (m=32, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.990 | 1.24 | 1.77 |
| 20 | 0.995 | 1.37 | 1.72 |
| 40 | 1.000 | 2.24 | 3.32 |
| 80 | 1.000 | 3.65 | 4.99 |
| 160 | 1.000 | 9.14 | 14.57 |
| 320 | 1.000 | 16.24 | 27.27 |
| 640 | 1.000 | 28.48 | 42.89 |

**100,000 vectors, ivfflat (lists=100)**

| probes | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 1 | 0.573 | 0.83 | 1.18 |
| 2 | 0.648 | 1.11 | 1.72 |
| 5 | 0.761 | 2.35 | 3.62 |
| 10 | 0.845 | 4.50 | 7.00 |
| 20 | 0.904 | 8.38 | 12.39 |
| 50 | 0.984 | 21.89 | 31.46 |

**1,000,000 vectors, hnsw (m=16, ef_construction=64)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.382 | 2.50 | 4.45 |
| 20 | 0.501 | 2.30 | 3.88 |
| 40 | 0.642 | 3.19 | 5.47 |
| 80 | 0.787 | 4.00 | 7.80 |
| 160 | 0.888 | 4.82 | 9.39 |
| 320 | 0.924 | 6.12 | 12.25 |
| 640 | 0.933 | 17.28 | 26.14 |

**1,000,000 vectors, hnsw (m=32, ef_construction=128)**

| ef_search | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| 10 | 0.684 | 3.80 | 8.15 |
| 20 | 0.859 | 3.60 | 5.85 |
| 40 | 0.972 | 4.80 | 10.60 |
| 80 | 0.989 | 5.42 | 9.84 |
| 160 | 0.999 | 6.29 | 12.27 |
| 320 | 0.999 | 9.92 | 18.31 |
| 640 | 0.999 | 25.61 | 39.60 |

## Filtered search (WHERE tenant = 'b', 10 % of rows)

| Vectors | Mode | rows returned (of 10) | recall@10 | p50 ms |
|---|---|---|---|---|
| 10,000 | iterative_scan=off | 4.1 | 0.383 | 1.40 |
| 10,000 | iterative_scan=relaxed_order | 10.0 | 0.688 | 3.05 |
| 100,000 | iterative_scan=off | 4.1 | 0.405 | 1.70 |
| 100,000 | iterative_scan=relaxed_order | 10.0 | 0.744 | 3.50 |

## Full-text search at 100,000 chunks

The production OR-query over 100,000 chunks built from the real knowledge-base texts (each with 5 random extra words), GIN index (10 MB, built in 0.3 s); 231 queries from the retrieval eval set.

| Query | p50 ms | p95 ms | queries with no match |
|---|---|---|---|
| OR of all query lexemes (current production) | 547.0 | 1702.2 | 1 |
| rarest ≤ 4 lexemes with document frequency ≤ 5% | 14.8 | 46.8 | 46 |
| rarest ≤ 6 lexemes with document frequency ≤ 5% | 25.7 | 90.8 | 22 |
| rarest ≤ 4 lexemes with document frequency ≤ 10% | 27.5 | 86.1 | 33 |

Common words (member, class, membership, ...) match most rows, and ranking all of them dominates the cost. Keeping only rare query terms (the IDF idea of BM25) cuts the cost by an order of magnitude; the document-frequency table (`ts_stat`) took 0.4 s to build. Ranking quality of the pruned query cannot be judged on this corpus (it repeats 261 texts), so it must be checked on the retrieval evaluation set before use.

## How to read these numbers

* The vectors are synthetic (Gaussian noise around topic centroids). Real embeddings have a different, less regular structure, so absolute recall values transfer only roughly; the shape of the trade-off and the relative cost of the settings are what this shows.
* Recall depends on the data's structure, not only its size: at 10k vectors (~5 per topic) the nearest neighbours are spread over many topics at similar distances, which is harder for any ANN index than 100k (~50 per topic). IVFFlat is especially sensitive to how well its lists match the clusters (with 300 topics it looked perfect at probes=1, an artefact that disappeared with 2000 topics).
* Latency includes the client round trip (~0.4 ms on this machine), so sub-millisecond differences are noise.

