"""Hybrid retrieval: dense (HNSW) + sparse (full-text) → RRF → re-rank → parent expansion.

Every stage can be switched off through `RetrievalConfig`, which is how the ablation table in the
evaluation report is produced. Timings are recorded per stage.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from typing import Any

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.rag.chunking import count_tokens
from support_agent.rag.fusion import lost_in_the_middle_order, reciprocal_rank_fusion
from support_agent.rag.rerank import Reranker

log = logging.getLogger(__name__)


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model/dimension than the active one."""


@dataclass(frozen=True)
class RetrievalConfig:
    use_dense: bool = True
    use_sparse: bool = True
    use_rerank: bool = True
    dense_k: int = 30
    sparse_k: int = 30
    fused_k: int = 20
    final_k: int = 5
    rrf_k: int = 60
    ef_search: int = 40
    # Pruned full-text query (I-5): keep at most `sparse_max_terms` query lexemes that occur in
    # at most `sparse_max_df` of the chunks, rarest first. None = every lexeme (plain OR query).
    sparse_max_df: float | None = 0.05
    sparse_max_terms: int = 4
    expand_parents: bool = True
    max_context_tokens: int = 2000

    @property
    def method(self) -> str:
        parts = [p for p, on in (("dense", self.use_dense), ("sparse", self.use_sparse)) if on]
        name = "+".join(parts) or "none"
        return f"{name}+rerank" if self.use_rerank else name


class RetrievedChunk(BaseModel):
    chunk_id: int
    document_slug: str
    title: str
    category: str
    section_path: str
    text: str
    contextual_header: str
    parent_text: str
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.rrf_score

    @property
    def citation(self) -> str:
        return f"{self.title} › {self.section_path}"


class ContextBlock(BaseModel):
    """One unit of evidence sent to the LLM (a parent section/article) with its cited chunks."""

    document_slug: str
    title: str
    chunk_ids: list[int]
    sections: list[str]
    text: str
    score: float
    tokens: int


class RetrievalResult(BaseModel):
    query: str
    method: str
    kb_version: int
    chunks: list[RetrievedChunk]
    context: list[ContextBlock]
    timings_ms: dict[str, float]
    cache_hit: bool = False
    category_filter: str | None = None

    @property
    def top_score(self) -> float:
        return self.chunks[0].score if self.chunks else 0.0

    @property
    def margin(self) -> float:
        if len(self.chunks) < 2:
            return self.top_score
        return self.chunks[0].score - self.chunks[1].score

    @property
    def ranked_slugs(self) -> list[str]:
        seen: list[str] = []
        for c in self.chunks:
            if c.document_slug not in seen:
                seen.append(c.document_slug)
        return seen


class _LRU[K, V]:
    def __init__(self, size: int, ttl_s: float | None = None) -> None:
        self.size, self.ttl_s = size, ttl_s
        self._data: OrderedDict[K, tuple[float, V]] = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key: K) -> V | None:
        item = self._data.get(key)
        if item is None or (self.ttl_s is not None and time.monotonic() - item[0] > self.ttl_s):
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return item[1]

    def put(self, key: K, value: V) -> None:
        self._data[key] = (time.monotonic(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.size:
            self._data.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def compact_vector(vector: list[float]) -> list[float]:
    """Round to 4 significant digits before sending a query vector to PostgreSQL.

    halfvec stores ~3.3 significant digits, so nothing is lost, but the text payload shrinks from
    ~9 KB to ~4 KB. Measured on Docker/Windows: 52 ms -> 11 ms per dense query, identical top-30.
    """
    return [float(f"{x:.4g}") for x in vector]


def normalise_query(q: str) -> str:
    return " ".join(q.lower().split())


# OR-semantics full-text query over the stemmed query lexemes, quoted, joined with '|'.
# websearch_to_tsquery uses AND, which matches almost nothing for natural-language questions.
# The pruned variant keeps only the rarest lexemes that occur in the index (document frequency
# from kb.lexeme_stats): frequent words match most chunks and make the OR query slow at scale
# (p95 1.7 s at 100k chunks, benchmark), while adding little to the ranking.
_SPARSE_HEAD = """
    WITH lex AS (
        SELECT l AS lex, s.ndoc
        FROM unnest(tsvector_to_array(to_tsvector('english', :query))) AS l
        LEFT JOIN kb.lexeme_stats s ON s.tenant_id = :tenant AND s.word = l
    ), q AS (
        SELECT NULLIF(array_to_string(ARRAY(
            SELECT quote_literal(lex) FROM lex
            WHERE CAST(:max_df AS integer) IS NULL OR ndoc BETWEEN 1 AND :max_df
            ORDER BY ndoc NULLS LAST, lex
            LIMIT :max_terms
        ), ' | '), '') AS expr
    )
"""
_SPARSE_SQL = text(
    _SPARSE_HEAD
    + """
    SELECT c.id, ts_rank_cd(c.tsv, q.expr::tsquery, 32) AS rank
    FROM kb.chunks c, q
    WHERE q.expr IS NOT NULL
      AND c.tenant_id = :tenant
      AND c.deleted_at IS NULL
      AND (CAST(:category AS text) IS NULL OR c.category = :category)
      AND c.tsv @@ q.expr::tsquery
    ORDER BY rank DESC, c.id
    LIMIT :k
    """
)


class Retriever:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embeddings: Embeddings,
        reranker: Reranker,
        tenant_id: str,
        embedding_identity: str,
        config: RetrievalConfig | None = None,
        *,
        cache_size: int = 512,
        cache_ttl_s: float = 600.0,
    ) -> None:
        self.sf = session_factory
        self.embeddings = embeddings
        self.reranker = reranker
        self.tenant_id = tenant_id
        self.embedding_identity = embedding_identity
        self.config = config or RetrievalConfig()
        self.embedding_cache: _LRU[str, list[float]] = _LRU(cache_size)
        self.result_cache: _LRU[str, RetrievalResult] = _LRU(cache_size, cache_ttl_s)
        self._kb_version: tuple[float, int] | None = None
        self._chunk_count = 0
        self._inflight: dict[str, asyncio.Future[RetrievalResult]] = {}
        self._prefetches: set[asyncio.Future[None]] = set()
        self.prefetch_joins = 0

    # ------------------------------------------------------------------ index metadata

    async def kb_version(self, max_age_s: float = 30.0) -> int:
        now = time.monotonic()
        if self._kb_version and now - self._kb_version[0] < max_age_s:
            return self._kb_version[1]
        async with self.sf() as session:
            meta = await session.get(m.IndexMeta, self.tenant_id)
        if meta is None:
            raise IndexMismatchError(f"no index for tenant {self.tenant_id}; run scripts/ingest.py")
        if meta.embedding_identity != self.embedding_identity:
            raise IndexMismatchError(
                f"index built with {meta.embedding_identity}, active embeddings are "
                f"{self.embedding_identity}; re-run scripts/ingest.py"
            )
        self._kb_version = (now, meta.kb_version)
        self._chunk_count = meta.chunk_count
        return meta.kb_version

    async def embed_query(self, query: str) -> list[float]:
        key = normalise_query(query)
        cached = self.embedding_cache.get(key)
        if cached is not None:
            return cached
        vector = await self.embeddings.aembed_query(query)
        self.embedding_cache.put(key, vector)
        return vector

    # ------------------------------------------------------------------ stages

    async def _dense(
        self, vector: list[float], category: str | None, cfg: RetrievalConfig
    ) -> list[int]:
        dist = m.Chunk.embedding.cosine_distance(compact_vector(vector))
        stmt = (
            select(m.Chunk.id)
            .where(
                m.Chunk.tenant_id == self.tenant_id,
                m.Chunk.deleted_at.is_(None),
                m.Chunk.embedding.is_not(None),
            )
            .order_by(dist, m.Chunk.id)
            .limit(cfg.dense_k)
        )
        if category:
            stmt = stmt.where(m.Chunk.category == category)
        async with self.sf() as session, session.begin():
            # one round trip for both transaction-local settings
            await session.execute(
                text(
                    "SELECT set_config('hnsw.ef_search', :ef, true), "
                    "set_config('hnsw.iterative_scan', 'relaxed_order', true)"
                ),
                {"ef": str(int(cfg.ef_search))},
            )
            return list(await session.scalars(stmt))

    def _max_df(self, cfg: RetrievalConfig) -> tuple[int | None, int]:
        """(document-frequency cap, lexeme limit); no pruning without lexeme statistics."""
        if cfg.sparse_max_df is None or self._chunk_count <= 0:
            return None, 64
        return max(1, int(cfg.sparse_max_df * self._chunk_count)), cfg.sparse_max_terms

    async def _sparse(self, query: str, category: str | None, cfg: RetrievalConfig) -> list[int]:
        max_df, max_terms = self._max_df(cfg)
        async with self.sf() as session:
            rows = await session.execute(
                _SPARSE_SQL,
                {
                    "query": query,
                    "tenant": self.tenant_id,
                    "category": category,
                    "k": cfg.sparse_k,
                    "max_df": max_df,
                    "max_terms": max_terms,
                },
            )
            return [int(r[0]) for r in rows]

    async def _load(self, ids: list[int]) -> dict[int, RetrievedChunk]:
        if not ids:
            return {}
        async with self.sf() as session:
            rows = await session.execute(
                select(m.Chunk, m.Document.slug, m.Document.title)
                .join(m.Document, m.Chunk.document_id == m.Document.id)
                .where(m.Chunk.id.in_(ids))
            )
            return {
                c.id: RetrievedChunk(
                    chunk_id=c.id,
                    document_slug=slug,
                    title=title,
                    category=c.category,
                    section_path=c.section_path,
                    text=c.text,
                    contextual_header=c.contextual_header,
                    parent_text=c.parent_section,
                )
                for c, slug, title in rows
            }

    def _assemble(self, chunks: list[RetrievedChunk], cfg: RetrievalConfig) -> list[ContextBlock]:
        """Parent expansion + dedup (one block per parent), ordering and token budget."""
        blocks: dict[str, ContextBlock] = {}
        for c in chunks:
            key = (
                hashlib.sha1(c.parent_text.encode()).hexdigest()
                if cfg.expand_parents
                else str(c.chunk_id)
            )
            body = c.parent_text if cfg.expand_parents else f"{c.contextual_header}\n{c.text}"
            if key in blocks:
                blocks[key].chunk_ids.append(c.chunk_id)
                blocks[key].sections.append(c.section_path)
                continue
            blocks[key] = ContextBlock(
                document_slug=c.document_slug,
                title=c.title,
                chunk_ids=[c.chunk_id],
                sections=[c.section_path],
                text=body,
                score=c.score,
                tokens=count_tokens(body),
            )
        ranked = list(blocks.values())  # insertion order = best chunk first
        kept: list[ContextBlock] = []
        used = 0
        for block in ranked:  # drop the weakest evidence when over budget
            if used + block.tokens > cfg.max_context_tokens and kept:
                break
            kept.append(block)
            used += block.tokens
        return lost_in_the_middle_order(kept)

    # ------------------------------------------------------------------ public API

    async def retrieve(
        self,
        query: str,
        *,
        query_embedding: list[float] | None = None,
        category: str | None = None,
        config: RetrievalConfig | None = None,
        use_cache: bool = True,
    ) -> RetrievalResult:
        cfg = config or self.config
        version = await self.kb_version()
        cache_key = hashlib.sha256(
            repr((normalise_query(query), category, asdict(cfg), version)).encode()
        ).hexdigest()
        if not use_cache:
            return await self._search(query, query_embedding, category, cfg, version)
        if (hit := self.result_cache.get(cache_key)) is not None:
            return hit.model_copy(update={"cache_hit": True})
        # single flight: a request for the same search joins the running one (e.g. the
        # knowledge agent joining the prefetch started by the query builder)
        running = self._inflight.get(cache_key)
        if running is None:
            running = asyncio.ensure_future(
                self._search(query, query_embedding, category, cfg, version)
            )
            self._inflight[cache_key] = running
            running.add_done_callback(lambda _: self._inflight.pop(cache_key, None))
        else:
            self.prefetch_joins += 1
        result = await asyncio.shield(running)
        self.result_cache.put(cache_key, result)
        return result

    def prefetch(self, query: str, *, query_embedding: list[float] | None = None) -> None:
        """Start the default search in the background (speculative, results go to the cache).

        The query builder calls this in parallel with the classifier; if the supervisor then
        picks the knowledge agent, its search joins this one instead of starting from zero.
        """

        async def run() -> None:
            try:
                await self.retrieve(query, query_embedding=query_embedding)
            except Exception as exc:  # the knowledge agent retries and handles the error
                log.debug("prefetch failed: %r", exc)

        task = asyncio.ensure_future(run())
        self._prefetches.add(task)
        task.add_done_callback(self._prefetches.discard)

    async def _search(
        self,
        query: str,
        query_embedding: list[float] | None,
        category: str | None,
        cfg: RetrievalConfig,
        version: int,
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        vector = query_embedding
        if cfg.use_dense and vector is None:
            vector = await self.embed_query(query)
        timings["embed"] = (time.perf_counter() - t0) * 1000

        async def timed(name: str, coro: Any) -> list[int]:
            start = time.perf_counter()
            out: list[int] = await coro
            timings[name] = (time.perf_counter() - start) * 1000
            return out

        async def search(cat: str | None) -> tuple[list[int], list[int]]:
            tasks = []
            if cfg.use_dense:
                assert vector is not None
                tasks.append(timed("dense", self._dense(vector, cat, cfg)))
            if cfg.use_sparse:
                tasks.append(timed("sparse", self._sparse(query, cat, cfg)))
            results = await asyncio.gather(*tasks)
            dense = results[0] if cfg.use_dense else []
            sparse = results[-1] if cfg.use_sparse else []
            return dense, sparse

        dense_ids, sparse_ids = await search(category)
        used_category = category
        if category and len(set(dense_ids) | set(sparse_ids)) < cfg.final_k:
            dense_ids, sparse_ids = await search(None)  # soft filter: fall back to all categories
            used_category = None

        t1 = time.perf_counter()
        rankings = [r for r in (dense_ids, sparse_ids) if r]
        fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)[: cfg.fused_k]
        loaded = await self._load([cid for cid, _ in fused])
        candidates: list[RetrievedChunk] = []
        dense_rank = {cid: i for i, cid in enumerate(dense_ids, 1)}
        sparse_rank = {cid: i for i, cid in enumerate(sparse_ids, 1)}
        for cid, score in fused:
            chunk = loaded.get(cid)
            if chunk is None:
                continue
            chunk.rrf_score = score
            chunk.dense_rank = dense_rank.get(cid)
            chunk.sparse_rank = sparse_rank.get(cid)
            candidates.append(chunk)
        timings["fusion"] = (time.perf_counter() - t1) * 1000

        if cfg.use_rerank and candidates:
            t2 = time.perf_counter()
            passages = [f"{c.contextual_header}\n{c.text}" for c in candidates]
            scores = await asyncio.to_thread(self.reranker.score, query, passages)
            for c, s in zip(candidates, scores, strict=True):
                c.rerank_score = s
            candidates.sort(key=lambda c: -(c.rerank_score or 0.0))
            timings["rerank"] = (time.perf_counter() - t2) * 1000

        final = candidates[: cfg.final_k]
        context = self._assemble(final, cfg)
        timings["total"] = (time.perf_counter() - t0) * 1000
        result = RetrievalResult(
            query=query,
            method=cfg.method,
            kb_version=version,
            chunks=final,
            context=context,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
            category_filter=used_category,
        )
        return result

    def with_config(self, **changes: Any) -> RetrievalConfig:
        return replace(self.config, **changes)
