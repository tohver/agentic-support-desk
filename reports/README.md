# Reports

Every report is written by a script and can be rebuilt from its recorded run in `runs/`
(`scripts/eval.py --reuse`, no model calls). The date is the day of the run.

## Current results (the numbers in the main README)

| Report | Contents |
|---|---|
| [eval_2026-11-30_wording.md](eval_2026-11-30_wording.md) | Answers, calibration and conversations on the current system |
| [eval_2026-11-30_wording-retrieval.md](eval_2026-11-30_wording-retrieval.md) | Retrieval on 423 queries, production pipeline |
| [eval_2026-11-30.md](eval_2026-11-30.md) | Routing and long-term memory (unchanged since this run) |
| [performance_2026-11-30_wording.md](performance_2026-11-30_wording.md) | Latency and cost per route and node |
| [ann_benchmark_2026-11-28.md](ann_benchmark_2026-11-28.md) | HNSW vs exact search and IVFFlat at 10k–1M vectors |

## Before / after comparisons

| Report | Role |
|---|---|
| [eval_2026-11-30_wording-old-system.md](eval_2026-11-30_wording-old-system.md) | "Before": the previous system on the everyday-wording questions |
| [eval_2026-11-30_wording-baseline.md](eval_2026-11-30_wording-baseline.md) | "Before": retrieval without customer questions in the chunk headers |
| [eval_2026-11-30_wording-headers.md](eval_2026-11-30_wording-headers.md) | Intermediate step: headers only, no condensed search |
| [eval_2026-11-30.md](eval_2026-11-30.md) | "Before" for answers and conversations (previous system) |
| [performance_2026-11-30.md](performance_2026-11-30.md) | "Before" for latency (without the condensed search) |

## Experiments (one lever each)

| Report | Question it answers |
|---|---|
| [performance_2026-11-30_nocache.md](performance_2026-11-30_nocache.md) | What does prompt caching save? (cache off vs on) |
| [performance_2026-11-30_noprefetch.md](performance_2026-11-30_noprefetch.md), [_prefetch.md](performance_2026-11-30_prefetch.md) | Does starting the search early help? (A/B) |
| [grounding_2026-11-30.md](grounding_2026-11-30.md) | Does a stricter groundedness prompt catch wrong answers? |
| [fts_pruned_2026-11-30.json](fts_pruned_2026-11-30.json) | Pruned full-text query at 100k chunks |

## Earlier results

| Report | Contents |
|---|---|
| [eval_2026-11-27.md](eval_2026-11-27.md), [eval_2026-11-28.md](eval_2026-11-28.md) | First retrieval evaluation; the same after a review of the query set |
| [eval_2026-11-29.md](eval_2026-11-29.md) | First calibration (answers, routing, memory, conversations) |
| [runs/archive/](runs/archive/) | Runs on the earlier OpenAI model setup, kept for comparison |

`reliability_*.png` are the calibration charts of the matching eval reports; `ann/` holds the
recall–latency chart of the ANN benchmark.
