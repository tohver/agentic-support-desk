# Agentic Support Desk

Production-style multi-agent customer support for **PulseFit**, a fictional fitness-club chain.
A LangGraph supervisor classifies each ticket, then answers from the knowledge base (hybrid RAG with
re-ranking and calibrated confidence), performs account operations through customer-bound tools with
human-in-the-loop confirmation, or escalates with a structured hand-off, and remembers customers
across sessions.

> Work in progress: milestone status is tracked in the project's progress log. Results, diagrams and
> the demo will be added as milestones complete.

## Stack

Python 3.14 · LangGraph 1.2 · LangChain 1.5 · PostgreSQL 18 + pgvector 0.8 (HNSW, full-text search,
checkpointer, memory store) · SQLAlchemy 2.1 + Alembic · FastAPI · FastMCP 4 · sentence-transformers
cross-encoder · Langfuse · Streamlit · uv, ruff, mypy (strict), pytest.

## Model connection profiles

One variable selects how models are reached; all clients are built in `src/support_agent/llm.py`.

| `MODEL_PROFILE` | Endpoint | Key |
|---|---|---|
| `vocareum` (default) | `https://openai.vocareum.com/v1` (OpenAI-compatible proxy) | `VOCAREUM_API_KEY` |
| `openai` | OpenAI API (optional `OPENAI_BASE_URL`) | `OPENAI_API_KEY` |
| `anthropic` | Anthropic API for chat; embeddings via OpenAI key or local model | `ANTHROPIC_API_KEY` |

Any tier can point at another provider: `MODEL_LARGE=anthropic:claude-sonnet-5-5`.
Defaults: small `gpt-5.4-mini`, large `gpt-5.5`, embeddings `text-embedding-3-small` @ 512 dims.

## Agent graph

```
message → preprocess (PII mask, small talk) → classifier ║ context loader ║ query builder
        → supervisor (11 routing rules in code) → knowledge agent | account agent ⇄ tools | escalation
        → persist (ticket, messages, tags in one transaction)
```

* **The LLM describes, code decides.** The classifier returns structured fields; routing, priority,
  escalation team and response time are Python rules with a logged reason.
* **Human-in-the-loop.** Booking, cancelling and membership changes pause the graph with
  `interrupt()`. The customer confirms a summary built by code from the account data (class, time,
  fee), and the thread resumes in any process, also after a restart (PostgreSQL checkpointer).
* **Bounded.** One hand-off between specialists, a tool-round limit, repeated-failure detection, and
  an evidence gate that escalates without calling the answer model when nothing relevant is found.
* **Tested without an API key.** 31 graph tests run the real graph with scripted models; 82 unit
  tests cover the rules and helpers.

Design, rules and failure handling: [design/GRAPH.md](design/GRAPH.md),
[ADR-005](design/adr/ADR-005-human-in-the-loop.md). Try it in the terminal:

```bash
uv run python scripts/chat.py --customer cus_0002      # interactive; y/n for confirmations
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
**Recall@5 0.996, MRR 0.960**, ~0.4 s search latency (re-ranking dominates). Ablation, analysis and limitations:
[design/RAG.md](design/RAG.md).

Scale: an [ANN benchmark](reports/ann_benchmark_2026-11-28.md) (10k–1M vectors) shows HNSW at
recall 0.99 in 1.4 ms at 100k vectors (12× faster than exact search) and the settings needed at 1M
([ADR-003](design/adr/ADR-003-hybrid-retrieval-and-ann-index.md)). It also found that the full-text
query does not yet scale to 100k chunks (tracked, with a measured fix).

![recall vs latency](reports/ann/recall_latency_2026-11-28.png)

## Quick start

```bash
cp .env.example .env                     # fill in one profile
docker compose up -d db                  # PostgreSQL 18 + pgvector
uv sync --all-groups
uv run python scripts/check_models.py    # verifies profile, models, embeddings, reranker
uv run alembic upgrade head              # schemas app + kb
uv run python scripts/seed_db.py         # load committed synthetic data (idempotent)
uv run python scripts/ingest.py          # chunk + embed + index the knowledge base (incremental)
uv run python scripts/eval.py --suite retrieval   # ablation report in reports/
uv run pytest                            # deterministic tests, no API key needed
uv run python scripts/chat.py            # talk to the agent graph (real models)
```

## License

MIT
