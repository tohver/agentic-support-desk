# Agentic Support Desk

Production-style multi-agent customer support for **PulseFit**, a fictional fitness-club chain.
A LangGraph supervisor classifies each ticket, then answers from the knowledge base (hybrid RAG with
re-ranking and calibrated confidence), performs account operations through customer-bound tools with
human-in-the-loop confirmation, or escalates with a structured hand-off, and remembers customers
across sessions.

> Work in progress (M0–M9 done): the final polish is next.

## Stack

Python 3.14 · LangGraph 1.2 · LangChain 1.5 · PostgreSQL 18 + pgvector 0.8 (HNSW, full-text search,
checkpointer, memory store) · SQLAlchemy 2.1 + Alembic · FastAPI · FastMCP 4 · sentence-transformers
cross-encoder · Langfuse · Streamlit · Docker Compose · uv, ruff, mypy (strict), pytest.

## Model connection profiles

One variable selects how models are reached; all clients are built in `src/support_agent/llm.py`.

| `MODEL_PROFILE` | Endpoint | Key |
|---|---|---|
| `vocareum` (default) | `https://openai.vocareum.com/v1` (OpenAI-compatible proxy) | `VOCAREUM_API_KEY` |
| `openai` | OpenAI API (optional `OPENAI_BASE_URL`) | `OPENAI_API_KEY` |
| `anthropic` | Anthropic API (optional `ANTHROPIC_BASE_URL`) for chat; embeddings via OpenAI key or local model | `ANTHROPIC_API_KEY` |

Any tier can point at another provider: `MODEL_LARGE=anthropic:claude-sonnet-5-5`.
Defaults: small `gpt-5.4-mini` / `claude-haiku-5-5`, large `gpt-5.5` / `claude-sonnet-5-5`;
embeddings `text-embedding-3-small` or the local `snowflake-arctic-embed-m-v1.5`, both at 512 dims.
The M6 evaluation ran on the `anthropic` profile with local embeddings
([ADR-007](design/adr/ADR-007-model-tiering.md)).

## Agent graph

```
message → preprocess (PII mask, small talk) → classifier ║ context loader ║ query builder
        → supervisor (11 routing rules in code) → knowledge agent | account agent ⇄ tools | escalation
        → persist (ticket, messages, tags in one transaction) → memory consolidation (background)
```

* **The LLM describes, code decides.** The classifier returns structured fields; routing, priority,
  escalation team and response time are Python rules with a logged reason.
* **Human-in-the-loop.** Booking, cancelling and membership changes pause the graph with
  `interrupt()`. The customer confirms a summary built by code from the account data (class, time,
  fee), and the thread resumes in any process, also after a restart (PostgreSQL checkpointer).
* **Bounded.** One hand-off between specialists, a tool-round limit, repeated-failure detection, and
  an evidence gate that escalates without calling the answer model when nothing relevant is found.
* **Tested without an API key.** 44 graph tests run the real graph with scripted models; 168 unit,
  92 integration and 19 API tests (including security cases) cover the rest.

Design, rules and failure handling: [design/GRAPH.md](design/GRAPH.md),
[ADR-005](design/adr/ADR-005-human-in-the-loop.md). Try it in the terminal:

```bash
uv run python scripts/chat.py --customer cus_0002      # interactive; y/n for confirmations
```

## Quality and calibration

Measured on held-out test splits of labelled sets (193 routing tickets, 155 knowledge questions
incl. 40 hard ones) and 17 multi-turn scenarios, with Claude Haiku 5.5 / Sonnet 5.5:

| | Result | Target |
|---|---|---|
| Route accuracy | **0.977** | ≥ 0.90 |
| Multi-turn scenarios | **16/17** (memory 6/6) | |
| Faithfulness of sent answers | **0.962** | ≥ 0.95 |
| Unanswerable questions escalated | **15/15** | recall ≥ 0.95 |
| Escalation recall (routing) | 0.931 | ≥ 0.95: one rule gap, explained |
| Confidence calibration (ECE) | 0.078 (uncalibrated: 0.108) | |

Answer / escalate decisions use a logistic model over measured signals and thresholds chosen on a
separate calibration split, each with a written rule (`config/calibration.json`). The evaluation
also shows its limits: with only 3 wrong answers to learn from, the confidence threshold catches
none of the remaining errors; the evidence gate and the answer flags do the work. Details, misses
and the changed threshold rule: [design/EVALUATION.md](design/EVALUATION.md),
[ADR-004](design/adr/ADR-004-confidence-calibration.md).

![reliability diagram](reports/reliability_2026-11-29.png)

## Long-term memory

When a ticket is resolved or escalated, a background step asks the small model for one summary
and the customer's stated preferences (club, class, time, trainer, contact channel, language) and
stores them in the LangGraph store on PostgreSQL. Code decides the rest: the newest statement of a
preference wins, a withdrawn one is deleted, repeated tickets become one memory (an embedding
pre-filter plus a small-model check: embeddings alone merged "yoga at Kreuzberg" with "yoga at
Mitte"), personal data is masked, and memories expire (365 / 730 days) or can be erased.

In the conversation suite a preference from an earlier ticket became the agent's search filter in
2/2 control scenarios with memory and 0/2 without
([ADR-006](design/adr/ADR-006-long-term-memory.md), [design/EVALUATION.md](design/EVALUATION.md)).

```bash
uv run python scripts/memory_maintenance.py   # consolidate idle tickets, delete expired memories
```

## Account tools and MCP

Account operations live in one service layer (`src/support_agent/tools/services.py`) that enforces
the tenant's policy in code and returns a structured result instead of raising. The same services
are exposed two ways:

* **LangGraph tools**, built per request with the authenticated customer bound in. The model never
  supplies a customer id. Destructive tools are flagged for human-in-the-loop confirmation.
* **MCP server** (FastMCP, Streamable HTTP) for external clients. The identity comes only from the
  verified JWT: `uv run python -m support_agent.tools.mcp_server`.

Every write is idempotent (idempotency key) and audited in `app.action_log` with before/after values
in the same transaction.

## Retrieval

Hybrid search in PostgreSQL (HNSW over 512-d halfvec + full-text), Reciprocal Rank Fusion, a CPU
cross-encoder re-ranker and contextual chunk headers. On 224 labelled, human-reviewed queries:
**Recall@5 0.996, MRR 0.960** with OpenAI embeddings, **1.000 / 0.963** with the local
`snowflake-arctic-embed-m-v1.5` (with query rewrite), ~0.4 s search latency (re-ranking dominates).
Ablation, analysis and limitations: [design/RAG.md](design/RAG.md).

Scale: an [ANN benchmark](reports/ann_benchmark_2026-11-28.md) (10k–1M vectors) shows HNSW at
recall 0.99 in 1.4 ms at 100k vectors (12× faster than exact search) and the settings needed at 1M
([ADR-003](design/adr/ADR-003-hybrid-retrieval-and-ann-index.md)). It also found that the full-text
query does not yet scale to 100k chunks (tracked, with a measured fix).

![recall vs latency](reports/ann/recall_latency_2026-11-28.png)

## API and demo UI

FastAPI with JWT customer identity, Server-Sent Events (progress per agent step, then the result),
confirmation of account actions, per-customer rate limiting, Prometheus metrics and a Streamlit demo
whose side panel shows the route, the reason, the sources and the tools behind each reply.
Endpoints, the SSE format and the security tests: [design/API.md](design/API.md).

```bash
cp .env.example .env          # one model profile (MODEL_PROFILE, key); EMBEDDING_PROFILE=local
docker compose up --build     # database, setup (migrations, seed, index), API :8000, UI :8501
```

Manual demo with `curl` (bash; API on port 8000):

```bash
TOKEN=$(uv run python scripts/issue_token.py cus_0002)      # what a channel adapter would issue
H="Authorization: Bearer $TOKEN"
T=$(curl -s -X POST localhost:8000/tickets -H "$H" -H 'Content-Type: application/json' -d '{}'     | python -c "import sys, json; print(json.load(sys.stdin)['ticket_id'])")
curl -N -X POST localhost:8000/tickets/$T/messages -H "$H" -H 'Accept: text/event-stream'      -H 'Content-Type: application/json' -d '{"text": "How much does it cost to freeze my membership?"}'
curl -s -X POST localhost:8000/tickets/$T/messages -H "$H" -H 'Content-Type: application/json'      -d '{"text": "Please cancel my next class."}'          # outcome: awaiting_confirmation
curl -s -X POST localhost:8000/tickets/$T/confirm -H "$H" -H 'Content-Type: application/json'      -d '{"approved": true}'                                  # resolved, booking cancelled
curl -s localhost:8000/tickets/$T -H "Authorization: Bearer $(uv run python scripts/issue_token.py cus_0001)"
                                                              # another customer: 404
```

## Observability and performance

Every turn gets a `trace_id` that is returned to the client, written into every JSON log line and
used as the trace id in Langfuse (self-hosted v4: `docker compose --profile tracing up -d`). A
callback records node times, model calls with cached / uncached tokens and cost; Prometheus
metrics at `/metrics` include latency per route and node, cost per turn and cache hit rates.

Measured on 164 tickets with Claude Haiku 5.5 / Sonnet 5.5 (`scripts/benchmark_latency.py`):

| Route | latency p50 / p95 | cost per ticket |
|---|---|---|
| knowledge answer | 6.6 / 9.7 s | $0.0047 |
| account action | 7.1 / 10.6 s | $0.0091 |
| escalation | 5.1 / 11.3 s | $0.0043 |
| repeated question (answer cache) | 2.3 s | $0.0003 |

Prompt caching cut the cost by 41 %, starting the knowledge search in parallel with the
classifier saved ~0.9 s, and a pruned keyword query made full-text search at 100k chunks 28×
faster (p95 1.9 s → 68 ms). The latency target (p50 ≤ 3 s) is not met: a knowledge answer needs
three model calls of ≥ 1.5 s each, and one of them, the groundedness check, does not yet carry
signal. Analysis and next steps: [design/PERFORMANCE.md](design/PERFORMANCE.md),
[ADR-009](design/adr/ADR-009-observability-and-performance.md).

## Quick start (development)

```bash
cp .env.example .env                     # fill in one profile
docker compose up -d db                  # PostgreSQL 18 + pgvector
uv sync --all-groups
uv run python scripts/check_models.py    # verifies profile, models, embeddings, reranker
uv run alembic upgrade head              # schemas app + kb
uv run python scripts/seed_db.py         # load committed synthetic data (idempotent)
uv run python scripts/ingest.py          # chunk + embed + index the knowledge base (incremental)
uv run python scripts/eval.py --suite retrieval   # ablation report in reports/
uv run python scripts/eval.py --suite routing     # LLM evaluations (paid), then:
uv run python scripts/eval.py --suite answers
uv run python scripts/calibrate.py       # fit confidence + thresholds (no API calls)
uv run python scripts/eval.py --suite conversations  # multi-turn scenarios on a DB copy
uv run python scripts/benchmark_latency.py   # latency and cost per route (paid, ~25 min)
uv run pytest                            # deterministic tests, no API key needed
uv run python scripts/chat.py            # talk to the agent graph (real models)
uv run python -m support_agent.api       # API on :8000 (docs at /docs)
uv run --group ui streamlit run ui/app.py   # demo UI on :8501
```

## License

MIT
