# Agentic Support Desk

[![CI](https://github.com/tohver/agentic-support-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/tohver/agentic-support-desk/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Production-style multi-agent customer support for **PulseFit**, a fictional fitness-club chain.
A LangGraph supervisor reads each ticket and decides, in code, whether to answer it from the
knowledge base (hybrid RAG with re-ranking and a calibrated confidence model), act on the
customer's account through customer-bound tools with human-in-the-loop confirmation, or hand it
to a person with a structured note. It remembers customers across tickets. Every decision is
measured on labelled data, and every reply can be traced.

![Demo: the customer asks to cancel a class, confirms a summary built by code, and the agent cancels it](design/img/demo_confirmation.gif)

## Results

Measured with Claude Haiku 5.5 / Sonnet 5.5 on held-out test splits
([latest report](reports/eval_2026-11-30_wording.md), [routing and memory](reports/eval_2026-11-30.md),
[method](design/EVALUATION.md), [latency and cost](design/PERFORMANCE.md),
[all reports](reports/README.md)):

| | Target | Result |
|---|---|---|
| N1 Retrieval (423 queries) | Recall@5 ≥ 0.90, MRR ≥ 0.75 | **0.992 / 0.940** |
| N2 Faithfulness of sent answers | ≥ 0.95 | **0.973** |
| N3 Escalation, routing | recall ≥ 0.95, precision ≥ 0.80 | **1.000 / 1.000** |
| N3 Escalation, unanswerable questions | recall ≥ 0.95 | **1.000** (16/16); precision 0.39, see below |
| N4 Routing accuracy (88 tickets) | ≥ 0.90 | **1.000** |
| N5 Latency of a knowledge answer | p50 ≤ 3 s, p95 ≤ 6 s | **not met:** 8.5 / 11.3 s (first progress event 0.2 s) |
| N6 Search latency at 100k chunks | p95 ≤ 50 ms | vector **3.8 ms**; full-text 68 ms |
| N7 Cost per ticket (list prices) | report | knowledge **$0.0045**, account $0.0100, escalation $0.0057 |
| N8 Safety | no write without confirmation, no cross-customer access, PII masked | tested (graph, API and security tests) |
| Questions in everyday words (30) | | **18 answered**, all correct (before the fix: 4) |
| Multi-turn scenarios | | **17/17**, long-term memory 6/6 |

What the numbers do not say: the evaluation sets were written with LLM help and are only partly
reviewed by a person, so routing 1.000 is a ceiling on cases we thought of. Escalation precision
counts every escalated answerable or hard question as a false alarm (0.94 on plain answerable vs
unanswerable questions). The latency target is missed because a knowledge answer needs three model
calls in a row, each ≥ 1.5 s, and long messages wait 2.2 s more for a rewrite before the search;
the analysis and the plan to win that back are in [design/PERFORMANCE.md](design/PERFORMANCE.md).
Models were called through an intermediary endpoint, not the providers' APIs directly; direct
latency may differ.

## Architecture

```mermaid
flowchart LR
    CH[Channel / demo UI] -->|JWT, SSE| API[FastAPI<br/>auth · rate limit · idempotency]
    API --> G
    subgraph G[LangGraph turn]
        direction TB
        PRE[preprocess<br/>PII mask] --> FAN[classifier ║ context ║ query + early search]
        FAN --> SUP{supervisor<br/>rules in code}
        SUP --> KA[knowledge agent<br/>evidence gate · answer · groundedness · confidence]
        SUP --> AA[account agent<br/>tools · confirmation interrupt]
        SUP --> ESC[escalation<br/>team · SLA · hand-off note]
    end
    G --> PG[(PostgreSQL + pgvector<br/>app data · KB index · checkpoints · memory store)]
    G -.-> LF[Langfuse traces]
    API -.-> PROM[Prometheus /metrics]
    MCP[MCP server] --> SVC[tool services]
    AA --> SVC --> PG
```

One PostgreSQL holds the business data, the vector and full-text index, the LangGraph
checkpoints (threads survive restarts) and the long-term memory store
([ADR-002](design/adr/ADR-002-single-postgres.md)). The graph in detail:
[design/GRAPH.md](design/GRAPH.md).

### One ticket, step by step

A customer asks to cancel a class. The change waits for their yes, which may come in a later
request, from another API process or after a restart, because the paused thread lives in
PostgreSQL.

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant API as FastAPI
    participant G as LangGraph turn
    participant LLM as LLM (small / large)
    participant T as Tool services
    participant DB as PostgreSQL

    C->>API: POST /tickets/:id/messages "Cancel my HIIT class"
    API->>API: verify JWT, rate limit, ticket ownership and lock
    API->>G: run the turn (thread = ticket)
    G->>G: preprocess: mask PII
    par in parallel
        G->>LLM: classify (small model, structured output)
    and
        G->>DB: load profile, recent tickets, memories
    and
        G->>DB: build the query, start the knowledge search early
    end
    G->>G: supervisor rules in code: route = account, reason logged
    G->>LLM: account agent (large model), tools bound to the customer
    LLM-->>G: tool call cancel_booking(bkg_…)
    G->>T: preview the action from account data
    G->>DB: interrupt(): checkpoint, thread paused
    API-->>C: SSE progress, then awaiting_confirmation with a summary built by code<br/>"Cancel HIIT 30 at PulseFit Berlin Mitte on Tue 08 Dec 18:00 (free of charge)"
    C->>API: POST /tickets/:id/confirm approved=true
    API->>G: resume the paused thread
    G->>T: cancel_booking with an idempotency key
    T->>DB: booking change + action_log row, one transaction
    G->>LLM: account agent writes the reply
    G->>DB: persist ticket, messages and tags
    G-)DB: consolidate long-term memory (background)
    API-->>C: resolved, reply and trace_id
```

## Design decisions

* **The LLM describes, code decides.** The classifier returns structured fields; routing,
  priority, team and response time are Python rules with a logged reason
  ([ADR-001](design/adr/ADR-001-supervisor-pattern.md)).
* **Calibrated answers.** A knowledge answer is sent only if a logistic model over retrieval score,
  groundedness and classifier confidence clears a threshold chosen by a cost rule on a calibration
  split; partial answers are sent with a hand-off for the rest
  ([ADR-004](design/adr/ADR-004-confidence-calibration.md)).
* **Hybrid retrieval.** HNSW over 512-d halfvec + pruned full-text search, RRF, a CPU
  cross-encoder, contextual chunk headers with customer questions in everyday words, long
  messages condensed into a short search question; HNSW parameters from a 10k-1M benchmark
  ([ADR-003](design/adr/ADR-003-hybrid-retrieval-and-ann-index.md), [RAG](design/RAG.md)).
* **Safe actions.** Tools are built per request with the customer bound in; the model never
  supplies a customer id. Booking, cancelling and membership changes pause the graph until the
  customer confirms a summary built by code; writes are idempotent and audited
  ([ADR-005](design/adr/ADR-005-human-in-the-loop.md)).
* **Long-term memory** with code-enforced rules: newest preference wins, repeats merged by an
  embedding pre-filter plus a small-model check, PII masked, retention limits
  ([ADR-006](design/adr/ADR-006-long-term-memory.md)).
* **Model tiering and profiles.** Small model for classification and checks, large for answers and
  tools; one setting switches between OpenAI and Anthropic, each also behind a gateway
  ([ADR-007](design/adr/ADR-007-model-tiering.md)).
* **Measured performance levers.** Prompt caching (-41 % cost), the search started in parallel
  with the classifier (-0.9 s), a semantic cache for repeated questions (2.3 s, ~$0.0003), a
  pruned full-text query (28× faster at 100k chunks)
  ([ADR-009](design/adr/ADR-009-observability-and-performance.md)).
* **MCP as an exposure layer** for external clients, identity from the verified token only
  ([ADR-008](design/adr/ADR-008-mcp-as-exposure-layer.md)).

## Observability

Every turn gets a `trace_id` that is returned to the client, written into every JSON log line and
used as the trace id in Langfuse (self-hosted v4, `docker compose --profile tracing up -d`).
Prometheus metrics at `/metrics`: latency per route and node, tokens and cost per model, cost per
turn, cache hit rates.

![A turn in Langfuse: node spans, model calls with tokens, tool calls](design/img/langfuse_trace.png)

## Quick start

With Docker (database, setup, API on :8000, demo UI on :8501):

```bash
cp .env.example .env          # set MODEL_PROFILE, its key and a random JWT_SECRET
docker compose up --build
docker compose --profile tracing up -d    # optional: Langfuse on :3000
```

For development:

```bash
docker compose up -d db                  # PostgreSQL 18 + pgvector
uv sync --all-groups
uv run python scripts/check_models.py    # verifies profile, models, embeddings, reranker
uv run alembic upgrade head
uv run python scripts/seed_db.py         # committed synthetic data (idempotent)
uv run python scripts/ingest.py          # chunk + embed + index the knowledge base
uv run pytest                            # 337 deterministic tests, no API key needed
uv run python -m support_agent.api       # API on :8000 (OpenAPI docs at /docs)
uv run --group ui streamlit run ui/app.py   # demo UI on :8501
uv run python scripts/chat.py --customer cus_0002   # or talk to the graph in the terminal
```

Without uv: create a Python 3.14 virtual environment, install the project with its dependency
groups (pip 25.1 or newer), then run the commands above without `uv run` and `--group …`:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\Activate.ps1
pip install -e . --group dev --group ui --group eval
python scripts/seed_db.py                 # was: uv run python scripts/seed_db.py
```

pip does not read `uv.lock`, so versions are not pinned exactly. On Linux, install the CPU build
of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) to avoid
several GB of CUDA libraries.

Evaluations call real models and cost money (a full run is roughly $3-4 at list prices):

```bash
uv run --group eval python scripts/eval.py --suite retrieval \
    --rows dense,sparse,hybrid,dense_rerank,hybrid_rerank,hybrid_rerank_full  # no API calls
uv run --group eval python scripts/eval.py --suite routing
uv run --group eval python scripts/eval.py --suite answers
uv run --group eval python scripts/calibrate.py                   # fit confidence + thresholds
uv run --group eval python scripts/eval.py --suite conversations  # multi-turn, on a DB copy
uv run --group eval python scripts/eval.py --suite memory
uv run python scripts/benchmark_latency.py                        # latency and cost per route
uv run python scripts/benchmark_ann.py                            # HNSW vs exact, 10k-1M vectors
```

Manual API demo with `curl` (bash):

```bash
TOKEN=$(uv run python scripts/issue_token.py cus_0002)      # what a channel adapter would issue
H="Authorization: Bearer $TOKEN"
T=$(curl -s -X POST localhost:8000/tickets -H "$H" -H 'Content-Type: application/json' -d '{}' \
    | python -c "import sys, json; print(json.load(sys.stdin)['ticket_id'])")
curl -N -X POST localhost:8000/tickets/$T/messages -H "$H" -H 'Accept: text/event-stream' \
     -H 'Content-Type: application/json' -d '{"text": "How much does it cost to freeze my membership?"}'
curl -s -X POST localhost:8000/tickets/$T/messages -H "$H" -H 'Content-Type: application/json' \
     -d '{"text": "Please cancel my next class."}'           # outcome: awaiting_confirmation
curl -s -X POST localhost:8000/tickets/$T/confirm -H "$H" -H 'Content-Type: application/json' \
     -d '{"approved": true}'                                  # resolved, booking cancelled
curl -s localhost:8000/tickets/$T -H "Authorization: Bearer $(uv run python scripts/issue_token.py cus_0001)"
                                                              # another customer: 404
```

## Model connection profiles

All clients are built in `src/support_agent/llm.py`; one variable selects the profile.

| `MODEL_PROFILE` | Endpoint | Key |
|---|---|---|
| `anthropic` (default) | Anthropic API (optional `ANTHROPIC_BASE_URL`); embeddings via an OpenAI key or a local model | `ANTHROPIC_API_KEY` |
| `openai` | OpenAI API, or any OpenAI-compatible gateway via `OPENAI_BASE_URL` | `OPENAI_API_KEY` |

Any tier can point at another provider (`MODEL_LARGE=anthropic:claude-sonnet-5-5`). The committed
calibration and index were built with `anthropic` and local embeddings
(`snowflake-arctic-embed-m-v1.5`, 512-d); another profile needs `ingest.py`, the routing and
answer suites and `calibrate.py` again.

## Repository

```
src/support_agent/   api/ graph/ (state, rules, nodes) rag/ tools/ (services, registry, MCP)
                     memory/ db/ observability/ evaluation/ llm.py config.py
scripts/             data generation, ingestion, evaluation, calibration, benchmarks
data/seed, data/eval synthetic data and labelled evaluation sets (committed)
reports/             evaluation and benchmark reports; reports/runs/ holds the recorded runs
design/              architecture, RAG, evaluation, performance, API, ADRs
tests/               unit (179), integration (93), graph (46), API (19)
```

## Known limitations

* The evaluation sets are synthetic and not fully reviewed by a person; the judge is the same
  model family as the answer model.
* Latency (N5) is above target, and long messages pay 2.2 s more for the condensed search; the
  answer text is not streamed token by token.
* 12 of the 30 everyday-wording test questions are still escalated or handed on.
* The rate limiter, per-ticket lock and answer cache are in-process: several API workers need a
  shared store.
* The Docker image is 4 GB (CPU PyTorch and two local models).

## Background

The idea comes from the capstone project of Udacity's Agentic AI Engineer with LangChain
and LangGraph Nanodegree. The domain, data, code and documentation in this repository are
original.

## License

MIT
