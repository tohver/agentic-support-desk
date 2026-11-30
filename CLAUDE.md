# CLAUDE.md – Support Decision Agent (portfolio project)

## What this project is

An optimised, production-style multi-agent customer-support system built with LangGraph. It reads
support tickets, classifies them, routes them, answers from a knowledge base (RAG), performs account
operations through tools, escalates to humans when needed, and remembers customers across sessions.

It is a **portfolio project**. Besides working, it must show engineering judgment: measured quality,
measured performance, clear trade-offs, clean code and documentation that a hiring manager can scan in
five minutes.

Specification: `docs/01`–`docs/06`. Read them before writing code. If something in the docs is wrong or
outdated (library APIs change), follow the current official documentation, and record the deviation in
`docs/DECISIONS.md`.

## Communication

* Write code, comments, commit messages and docs in **English**.
* Before starting, ask the "Decisions to confirm" below in one batch, each with a recommendation.
* After each milestone: short summary in Polish, what was verified and how, what is left.
* Report problems honestly (failed tests, skipped steps, metrics below target).

## Decisions to confirm (ask the user first)

| # | Question | Recommendation |
|---|---|---|
| D1 | Business domain of the fictional company | An original domain (e.g. a fitness-club chain or a SaaS invoicing tool). Do **not** reuse the Udacity CultPass data: a portfolio should contain original content. |
| D2 | Default model connection profile | **Both** profiles must be implemented and switchable by one setting (see "Model connection profiles"). Ask only which one is the default in `.env.example` and which models each tier uses. Check the provider's docs for current model names. |
| D3 | Embedding model | Through the active profile (OpenAI embeddings work through Vocareum too), with reduced dimensions (e.g. 512). Optional third choice: a local model (e.g. BGE) for zero API cost. Changing the embedding model requires re-indexing: store the model name + dimensions with the index and refuse to query a mismatched index. |
| D4 | Re-ranker | Behind an interface. Options: hosted (Cohere Rerank), local cross-encoder (bge-reranker via sentence-transformers, or a lightweight ONNX one), or LLM-based. Recommend a local cross-encoder if the machine can run it, otherwise hosted. |
| D5 | Tracing | Langfuse (open source, self-hosted in Docker) or LangSmith (hosted, free tier). |
| D6 | Demo UI | Minimal web chat with a side panel showing routing/sources/confidence (e.g. Chainlit or Streamlit), or API + Swagger only. |
| D7 | Deployment target | `docker compose up` locally is required. Optional: a public demo deployment. |
| D8 | Repository visibility / license | Public GitHub repo, MIT license. |

## Model connection profiles

The user must be able to choose, with one environment variable, how models are reached:

| `MODEL_PROFILE` | Meaning | Settings |
|---|---|---|
| `vocareum` | OpenAI models through the Udacity/Vocareum OpenAI-compatible proxy | `VOCAREUM_API_KEY`, `VOCAREUM_BASE_URL` (default `https://openai.vocareum.com/v1`) |
| `openai` | Direct OpenAI API | `OPENAI_API_KEY` (optional `OPENAI_BASE_URL`) |
| *(optional)* `anthropic`, others | Direct provider for chat models; embeddings still from OpenAI or local | provider key |

Requirements:

* One factory module (`src/support_agent/llm.py`) builds all chat models, embeddings and (if
  API-based) the reranker from the active profile. No other module reads keys or base URLs.
* Model names per tier (`MODEL_SMALL`, `MODEL_LARGE`, `EMBEDDING_MODEL`) can be set per profile.
* At startup, a check (`uv run python scripts/check_models.py`) calls each configured model once and
  prints which profile, base URL (no key) and models are active.
* The proxy may not support every endpoint or parameter (it is limited to OpenAI models and has a usage
  budget). Detect unsupported features at startup and fall back with a clear message; for example, use a
  local reranker if a hosted one is not reachable. Document the limits found.
* Tracing records the profile and model for each call; cost reports are per profile.
* `.env.example` contains both profiles, commented, with no real keys.

## Tech stack (defaults)

**Use current library versions.** Do not copy versions from v1 or from these docs. At M0:

1. Check the latest stable releases (PyPI, release notes) of the core libraries: LangGraph,
   LangChain, the provider integrations, FastAPI, SQLAlchemy, pgvector (Python package and the
   Postgres extension/Docker image), FastMCP / MCP SDK, Alembic, pytest, ruff, mypy, and the
   Python version they all support.
2. Add dependencies with `uv add <package>` (no manual pins), so that `uv.lock` holds the resolved
   latest versions; use `>=` lower bounds in `pyproject.toml`.
3. Verify compatibility between packages that depend on each other (e.g. MCP adapters vs the MCP SDK
   major version, LangGraph checkpointer/store packages vs LangGraph), and read the migration notes of
   major versions. APIs named in these docs may have changed: follow the current docs and note
   deviations in `docs/DECISIONS.md`.
4. Record the chosen Python version and the resolved versions of the main libraries in
   `docs/DECISIONS.md` and the README.
5. Use the newest Python version that all dependencies support.

Default components:

* Python (latest supported, see above), **uv** for environments and dependencies (`uv sync`, `uv run`).
* LangGraph (graph, `interrupt`, checkpointer, store), LangChain core integrations.
* **PostgreSQL 16+ with pgvector** as the single data store: app data, vectors (HNSW index), full-text
  search, LangGraph checkpointer (`PostgresSaver`) and long-term memory store (`PostgresStore`).
* SQLAlchemy 2.x (async) + Alembic migrations.
* FastAPI service, async end to end.
* FastMCP server for support tools.
* pytest (+ pytest-asyncio), ruff, mypy (strict on `src/`), pre-commit.
* Docker Compose for Postgres, the app and tracing.

## Repository layout (target)

```
.
├── CLAUDE.md
├── README.md                  # portfolio front page (diagram, metrics, demo GIF, quick start)
├── pyproject.toml / uv.lock
├── docker-compose.yml
├── .env.example               # never commit .env
├── docs/                      # specification + DECISIONS.md + PROGRESS.md + ADRs
├── data/
│   ├── seed/                  # generated synthetic data (JSONL), committed
│   └── eval/                  # labelled evaluation sets, committed
├── migrations/                # Alembic
├── scripts/                   # generate_data, ingest, eval, benchmark
├── src/support_agent/
│   ├── config.py
│   ├── api/                   # FastAPI routes, auth
│   ├── graph/                 # state, workflow, nodes (one file per agent)
│   ├── rag/                   # chunking, ingestion, retrieval, rerank, confidence, cache
│   ├── tools/                 # domain services, tool registry, MCP server
│   ├── memory/                # long-term memory (LangGraph store) helpers
│   ├── db/                    # models, session, repositories
│   └── observability/         # logging, tracing, metrics, PII redaction
├── ui/                        # demo UI (if chosen)
└── tests/
    ├── unit/  integration/  graph/   # deterministic, no real LLM
    └── eval/                         # LLM-based, run separately
```

## Commands (keep these working and documented in README)

```bash
docker compose up -d db               # Postgres + pgvector
uv sync
uv run alembic upgrade head
uv run python scripts/generate_data.py   # once; output committed
uv run python scripts/ingest.py          # chunk + embed + index the knowledge base
uv run pytest                            # fast deterministic tests (no API key needed)
uv run python scripts/eval.py            # LLM evaluation, writes reports/eval_<date>.md
uv run python scripts/benchmark_ann.py   # HNSW vs exact search benchmark
uv run uvicorn support_agent.api.main:app --reload
```

## Engineering rules

1. **The LLM understands and writes; code decides.** Routing, thresholds, permissions and business
   rules are Python, unit-tested, with a logged `reason`.
2. **Structured output** for every LLM decision (Pydantic models). Never parse free text to decide.
3. **Tools are bound to the authenticated customer.** The LLM never supplies a customer id.
4. **Destructive tools require confirmation** through LangGraph `interrupt()`; all writes are
   idempotent (idempotency key).
5. **Every threshold is calibrated on the evaluation set**, and the evaluation report states how.
6. **No secrets or personal data** in git, logs or memories (redaction layer).
7. Async I/O; independent steps run in parallel.
8. Each state field has one meaning; outcomes are explicit enums.
9. Default tests never call a real LLM or embedding API (use fakes); LLM evaluation is separate.
10. Small commits per logical change; the message is an imperative verb and a few words (e.g. "Add guest pass questions"), no type prefix and no milestone names.

## Definition of done (per milestone)

* Acceptance criteria in `docs/05_IMPLEMENTATION_PLAN.md` are met and were actually run.
* `uv run pytest`, `ruff check`, `mypy src` pass.
* Docs updated (README section, `docs/PROGRESS.md`, ADR if a decision was made).
* No TODOs left without an issue in `docs/PROGRESS.md`.
