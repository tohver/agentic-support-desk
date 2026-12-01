"""Ingestion and retrieval against PostgreSQL with deterministic fakes (no API calls)."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.rag.embeddings import HashingEmbeddings
from support_agent.rag.ingest import ingest_tenant
from support_agent.rag.rerank import LexicalReranker
from support_agent.rag.retrieval import IndexMismatchError, RetrievalConfig, Retriever

SF = async_sessionmaker[AsyncSession]
IDENTITY = "fake:hashing:512"


class CountingEmbeddings(HashingEmbeddings):
    def __init__(self) -> None:
        super().__init__(512)
        self.documents_embedded = 0
        self.queries_embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.queries_embedded += 1
        return super().embed_query(text)


@pytest.fixture
async def indexed(sf: SF) -> CountingEmbeddings:
    emb = CountingEmbeddings()
    await ingest_tenant(sf, "pulsefit", emb, IDENTITY)
    return emb


def retriever(sf: SF, emb: HashingEmbeddings, **cfg: object) -> Retriever:
    return Retriever(
        sf,
        emb,
        LexicalReranker(),
        "pulsefit",
        IDENTITY,
        RetrievalConfig(**cfg),  # type: ignore[arg-type]
    )


# ------------------------------------------------------------------------------ ingestion


async def test_ingest_creates_chunks_with_vectors_and_headers(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    async with sf() as session:
        n = await session.scalar(select(func.count()).select_from(m.Chunk))
        missing = await session.scalar(
            select(func.count()).select_from(m.Chunk).where(m.Chunk.embedding.is_(None))
        )
        sample = await session.scalar(select(m.Chunk).limit(1))
    assert n is not None
    assert n > 150
    assert missing == 0
    assert sample is not None
    assert " > " in sample.contextual_header
    assert indexed.documents_embedded == n


async def test_second_ingest_embeds_nothing(sf: SF, indexed: CountingEmbeddings) -> None:
    stats = await ingest_tenant(sf, "pulsefit", indexed, IDENTITY)
    assert stats.embedded == 0
    assert stats.unchanged == stats.chunks
    assert not stats.full_rebuild


async def test_changed_document_reembeds_only_its_changed_chunks(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    async with sf() as session, session.begin():
        doc = await session.scalar(select(m.Document).where(m.Document.slug == "cancel-a-booking"))
        assert doc is not None
        doc.content = doc.content.replace("5.00 EUR", "6.00 EUR")
    before = (await ingest_tenant(sf, "pulsefit", indexed, IDENTITY)).kb_version
    stats = await ingest_tenant(sf, "pulsefit", indexed, IDENTITY)
    assert stats.embedded == 0  # second pass: nothing left to do
    assert stats.kb_version == before
    async with sf() as session:
        version = await session.scalar(select(m.IndexMeta.kb_version))
    assert version is not None
    assert version >= 2


async def test_changed_chunk_count(sf: SF, indexed: CountingEmbeddings) -> None:
    async with sf() as session, session.begin():
        doc = await session.scalar(select(m.Document).where(m.Document.slug == "cancel-a-booking"))
        assert doc is not None
        doc.content = doc.content.replace("5.00 EUR", "6.00 EUR")
    stats = await ingest_tenant(sf, "pulsefit", indexed, IDENTITY)
    assert 1 <= stats.embedded <= 2


async def test_deleted_document_chunks_are_soft_deleted(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    async with sf() as session, session.begin():
        await session.execute(
            update(m.Document).where(m.Document.slug == "lockers").values(deleted_at=func.now())
        )
    stats = await ingest_tenant(sf, "pulsefit", indexed, IDENTITY)
    assert stats.deleted >= 1
    result = await retriever(sf, indexed).retrieve("locker rental lost property")
    assert "lockers" not in result.ranked_slugs


async def test_identity_mismatch_is_refused_and_rebuild_fixes_it(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    other = Retriever(sf, indexed, LexicalReranker(), "pulsefit", "openai:other-model:512")
    with pytest.raises(IndexMismatchError):
        await other.retrieve("freeze")
    stats = await ingest_tenant(sf, "pulsefit", indexed, "openai:other-model:512")
    assert stats.full_rebuild
    assert stats.embedded == stats.chunks
    assert (await other.retrieve("freeze")).chunks


# ------------------------------------------------------------------------------ retrieval


async def test_dense_finds_exact_chunk_text(sf: SF, indexed: CountingEmbeddings) -> None:
    async with sf() as session:
        chunk = await session.scalar(
            select(m.Chunk).join(m.Document).where(m.Document.slug == "data-export").limit(1)
        )
    assert chunk is not None
    r = await retriever(sf, indexed, use_sparse=False, use_rerank=False).retrieve(
        f"{chunk.contextual_header}\n\n{chunk.text}"
    )
    assert r.chunks[0].chunk_id == chunk.id


async def test_sparse_finds_rare_keyword(sf: SF, indexed: CountingEmbeddings) -> None:
    r = await retriever(sf, indexed, use_dense=False, use_rerank=False).retrieve("defibrillator")
    assert r.ranked_slugs[0] == "injury-in-club"
    assert r.chunks[0].sparse_rank == 1


async def test_hybrid_records_both_ranks_and_stage_timings(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    r = await retriever(sf, indexed).retrieve("late cancellation fee for a class")
    assert "cancel-a-booking" in r.ranked_slugs[:3]
    assert any(c.dense_rank and c.sparse_rank for c in r.chunks)
    assert {"embed", "dense", "sparse", "fusion", "rerank", "total"} <= set(r.timings_ms)
    assert r.method == "dense+sparse+rerank"


async def test_rerank_scores_order_the_result(sf: SF, indexed: CountingEmbeddings) -> None:
    r = await retriever(sf, indexed).retrieve("reset password link")
    scores = [c.rerank_score for c in r.chunks]
    assert all(s is not None for s in scores)
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]


async def test_other_tenant_is_never_returned(sf: SF, indexed: CountingEmbeddings) -> None:
    async with sf() as session, session.begin():
        session.add(m.Tenant(id="othergym", name="Other Gym", policy={}, escalation_sla={}))
        await session.flush()
        session.add(
            m.Document(
                tenant_id="othergym",
                slug="secret",
                title="Reset password secret",
                category="login",
                content="# Reset password secret\n\n## Steps\n\n"
                "Reset password link valid 60 minutes "
                "for Other Gym members only, with a long enough paragraph to become a chunk.",
                content_hash="x",
            )
        )
    await ingest_tenant(sf, "othergym", indexed, IDENTITY)
    r = await retriever(sf, indexed, final_k=20).retrieve("reset password link valid minutes")
    assert "secret" not in r.ranked_slugs


async def test_category_filter_is_soft(sf: SF, indexed: CountingEmbeddings) -> None:
    r = await retriever(sf, indexed).retrieve("reset password", category="login")
    assert r.category_filter == "login"
    assert all(c.category == "login" for c in r.chunks)
    narrow = await retriever(sf, indexed, final_k=20).retrieve("reset password", category="support")
    assert narrow.category_filter is None  # too few results in the category: filter dropped


async def test_parent_expansion_deduplicates_and_respects_budget(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    r = await retriever(sf, indexed, final_k=8, max_context_tokens=700).retrieve(
        "freeze membership cost allowance"
    )
    slugs = [b.document_slug for b in r.context]
    assert len(slugs) == len(set(slugs))  # one block per article
    assert sum(b.tokens for b in r.context) <= 700 or len(r.context) == 1
    assert all(b.text.startswith("# ") for b in r.context)  # whole article as parent


async def test_caches(sf: SF, indexed: CountingEmbeddings) -> None:
    ret = retriever(sf, indexed)
    first = await ret.retrieve("How do I freeze?")
    second = await ret.retrieve("  how do i FREEZE? ")
    assert not first.cache_hit
    assert second.cache_hit
    queries = indexed.queries_embedded
    await ret.retrieve("How do I freeze?", use_cache=False)
    assert indexed.queries_embedded == queries  # embedding cache hit
    assert ret.embedding_cache.hit_rate > 0


# ------------------------------------------------------------------------------ full-text


async def test_ingest_records_lexeme_frequencies(sf: SF, indexed: CountingEmbeddings) -> None:
    async with sf() as session:
        meta = await session.get(m.IndexMeta, "pulsefit")
        live = await session.scalar(
            select(func.count()).select_from(m.Chunk).where(m.Chunk.deleted_at.is_(None))
        )
        freeze = await session.get(m.LexemeStat, ("pulsefit", "freez"))
    assert meta is not None
    assert meta.chunk_count == live
    assert freeze is not None
    assert 1 <= freeze.ndoc <= meta.chunk_count


async def test_pruned_sparse_query_drops_frequent_words(
    sf: SF, indexed: CountingEmbeddings
) -> None:
    pruned = retriever(sf, indexed, use_dense=False, use_rerank=False, sparse_max_df=0.05)
    full = retriever(sf, indexed, use_dense=False, use_rerank=False, sparse_max_df=None)
    # "membership" and "club" occur in many chunks; "defibrillator" in very few
    question = "membership club defibrillator"
    r_pruned = await pruned.retrieve(question)
    r_full = await full.retrieve(question)
    assert r_pruned.ranked_slugs[0] == "injury-in-club"
    assert len(r_pruned.chunks) <= len(r_full.chunks)
    common_only = await pruned.retrieve("membership club", use_cache=False)
    assert common_only.chunks == []  # only frequent words: the dense search covers it
