# ADR-002: PostgreSQL + pgvector as the single data store

* Status: accepted (2026-11-27)

## Context

The system stores business data (customers, bookings, payments), tickets and an audit log, knowledge
base vectors and full-text indexes, LangGraph checkpoints (durable conversations) and long-term
memories. The first prototype used two SQLite files, an embeddings JSON cache and an in-memory checkpointer, and lost
sessions on restart.

## Options

1. **One PostgreSQL** with pgvector: relational data, HNSW vector index, full-text search (tsvector +
   GIN), LangGraph `PostgresSaver` and `PostgresStore`.
2. PostgreSQL for data + a dedicated vector database (Qdrant, Weaviate, Pinecone) + Redis for state.
3. SQLite + FAISS files (the first prototype's approach).

## Decision

Option 1.

## Consequences

* One service to run, back up and secure (`docker compose up -d db`).
* A tool write and its audit entry (`action_log`) commit in one transaction; idempotency keys are
  enforced by a unique constraint.
* Hybrid retrieval (dense + full-text) runs in one database with the same tenant filter, so tenant
  isolation is one `WHERE` clause, tested in the integration suite.
* HNSW in pgvector is mature; iterative index scans (pgvector ≥ 0.8) keep filtered search complete.
  The ANN benchmark (ADR-003) measures recall/latency up to 1M vectors.
* Trade-off: a dedicated vector database scales further (billions of vectors, sharding) and offers
  built-in hybrid ranking. At this project's scale (hundreds of chunks, up to millions in the
  benchmark) that is not needed, and it would add a second consistency boundary.
