"""Knowledge-base ingestion: chunk → contextual header → embed (batched) → upsert.

Incremental: a chunk whose `content_hash` and position are unchanged keeps its embedding and header;
only new or changed chunks are contextualised and embedded. Chunks of removed documents are
soft-deleted. The embedding identity (model + dimensions) is stored per tenant in `kb.index_meta`;
if it changes, everything is re-embedded, and retrieval refuses to query a mismatched index.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.rag.chunking import ChunkDraft, chunk_markdown

log = logging.getLogger(__name__)


class Contextualizer(Protocol):
    async def __call__(self, title: str, document: str, chunk: ChunkDraft) -> str:
        """One sentence situating the chunk within its document ('' = no context)."""
        ...


async def no_context(title: str, document: str, chunk: ChunkDraft) -> str:
    return ""


class ChunkContext(BaseModel):
    context: str = Field(description="one sentence, max 30 words")
    questions: list[str] = Field(
        default_factory=list,
        description="3 short customer questions in everyday words that this chunk answers",
    )


# Version of the header recipe: part of the cache key and of the stored chunk hash, so a new
# recipe re-contextualises and re-embeds every chunk on the next incremental ingest.
# v2 (I-17): customer questions in everyday words (doc2query), because the re-ranker scored
# "bring a friend" 0.00 against the guest-pass article.
CONTEXT_VERSION = 2

CONTEXT_PROMPT = """<document title="{title}">
{document}
</document>
Here is a chunk from the document, section "{section}":
<chunk>
{chunk}
</chunk>
1. context: one short sentence (max 30 words) that situates this chunk within the document, to
   improve search retrieval of the chunk (mention the topic, the product/plan and the situation it
   covers).
2. questions: three short questions a customer could type that this chunk answers. Customers do
   not know the help centre's terms: describe the situation in everyday words and avoid the
   chunk's own product, feature and policy names (for example "the machine kept my card" rather
   than "card retention"). Only questions the chunk really answers."""

QUESTIONS_LABEL = "Customers ask:"


class CachedLLMContextualizer:
    """Contextual retrieval headers from an LLM, cached in a JSONL file by input hash.

    The cache file is committed, so a fresh clone re-ingests without calling the LLM and the
    evaluation numbers stay reproducible.
    """

    def __init__(self, model_factory: Callable[[], object], cache_path: Path, concurrency: int = 8):
        self._model_factory = model_factory
        self._model: object | None = None
        self.cache_path = cache_path
        self._cache: dict[str, str] = {}
        self._version: dict[str, int] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line:
                    row = json.loads(line)
                    self._cache[row["key"]] = row["context"]
                    self._version[row["key"]] = int(row.get("v", 1))
        self._sem = asyncio.Semaphore(concurrency)
        self._new: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(title: str, chunk: ChunkDraft) -> str:
        raw = f"v{CONTEXT_VERSION}\n{title}\n{chunk.content_hash}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    async def __call__(self, title: str, document: str, chunk: ChunkDraft) -> str:
        k = self.key(title, chunk)
        if k in self._cache:
            self.hits += 1
            return self._cache[k]
        self.misses += 1
        if self._model is None:
            self._model = self._model_factory()
        async with self._sem:
            result = await self._model.ainvoke(  # type: ignore[attr-defined]
                CONTEXT_PROMPT.format(
                    title=title, document=document, section=chunk.section_path, chunk=chunk.text
                )
            )
        context = (
            format_context(result.context, result.questions)
            if isinstance(result, ChunkContext)
            else str(result).strip()
        )
        self._cache[k] = self._new[k] = context
        self._version[k] = CONTEXT_VERSION
        return context

    def save(self) -> None:
        """Write the cache; entries of an older header recipe are dropped."""
        if not self._new:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        rows = sorted(
            (k, v) for k, v in self._cache.items() if self._version.get(k) == CONTEXT_VERSION
        )
        with self.cache_path.open("w", encoding="utf-8", newline="\n") as f:
            for k, v in rows:
                row = {"key": k, "context": v, "v": CONTEXT_VERSION}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._new.clear()


def format_context(context: str, questions: list[str]) -> str:
    """The situating sentence plus the customer questions, as stored in the header."""
    asked = " ".join(q.strip() for q in questions if q.strip())
    context = context.strip()
    return f"{context} {QUESTIONS_LABEL} {asked}" if asked else context


def contextual_header(title: str, chunk: ChunkDraft, context: str) -> str:
    head = f"{title} > {chunk.section_path}"
    return f"{head}. {context}" if context else head


def stored_hash(title: str, chunk: ChunkDraft) -> str:
    """Change detector for a chunk: header recipe + title (part of the header) + section path +
    text."""
    raw = f"v{CONTEXT_VERSION}\n{title}\n{chunk.content_hash}"
    return hashlib.sha256(raw.encode()).hexdigest()


def embedding_text(header: str, text: str) -> str:
    return f"{header}\n\n{text}"


_LEXEME_STATS_SQL = text(
    """
    INSERT INTO kb.lexeme_stats (tenant_id, word, ndoc)
    SELECT CAST(:tenant AS text), word, ndoc
    FROM ts_stat(format(
        'SELECT tsv FROM kb.chunks WHERE tenant_id = %L AND deleted_at IS NULL',
        CAST(:tenant AS text)
    ))
    """
)


async def refresh_lexeme_stats(session: AsyncSession, tenant_id: str) -> int:
    """Rebuild the tenant's lexeme document frequencies; returns the number of live chunks.

    Cheap enough to run on every ingestion (ts_stat over 100k chunks took ~2 s in the benchmark).
    """
    await session.execute(delete(m.LexemeStat).where(m.LexemeStat.tenant_id == tenant_id))
    await session.execute(_LEXEME_STATS_SQL, {"tenant": tenant_id})
    count = await session.scalar(
        select(func.count())
        .select_from(m.Chunk)
        .where(m.Chunk.tenant_id == tenant_id, m.Chunk.deleted_at.is_(None))
    )
    return int(count or 0)


@dataclass
class IngestStats:
    documents: int = 0
    chunks: int = 0
    unchanged: int = 0
    embedded: int = 0
    deleted: int = 0
    full_rebuild: bool = False
    kb_version: int = 0
    timings_s: dict[str, float] = field(default_factory=dict)


async def ingest_tenant(
    session_factory: async_sessionmaker[AsyncSession],
    tenant_id: str,
    embeddings: Embeddings,
    embedding_identity: str,
    contextualizer: Contextualizer | Callable[[str, str, ChunkDraft], Awaitable[str]] = no_context,
    *,
    force: bool = False,
) -> IngestStats:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    stats = IngestStats()
    async with session_factory() as session:
        meta = await session.get(m.IndexMeta, tenant_id)
        docs = list(
            await session.scalars(
                select(m.Document).where(
                    m.Document.tenant_id == tenant_id, m.Document.deleted_at.is_(None)
                )
            )
        )
        existing = {
            (c.document_id, c.ordinal): (c.content_hash, c.contextual_header)
            for c in await session.scalars(
                select(m.Chunk).where(m.Chunk.tenant_id == tenant_id, m.Chunk.deleted_at.is_(None))
            )
        }
    stats.full_rebuild = force or meta is None or meta.embedding_identity != embedding_identity
    stats.documents = len(docs)

    # 1. chunk
    plan: list[tuple[m.Document, str, ChunkDraft]] = []
    for doc in docs:
        title, drafts = chunk_markdown(doc.content)
        plan.extend((doc, title or doc.title, d) for d in drafts)
    stats.chunks = len(plan)

    # 2. find changed chunks
    todo: list[tuple[m.Document, str, ChunkDraft]] = []
    for doc, title, draft in plan:
        old = existing.get((doc.id, draft.ordinal))
        if not stats.full_rebuild and old is not None and old[0] == stored_hash(title, draft):
            stats.unchanged += 1
        else:
            todo.append((doc, title, draft))
    t1 = loop.time()

    # 3. contextual headers (parallel, cached) and embeddings (batched by the client)
    contexts = await asyncio.gather(*(contextualizer(t, d.content, c) for d, t, c in todo))
    headers = [contextual_header(t, c, ctx) for (_, t, c), ctx in zip(todo, contexts, strict=True)]
    t2 = loop.time()
    texts = [embedding_text(h, c.text) for h, (_, _, c) in zip(headers, todo, strict=True)]
    vectors = await embeddings.aembed_documents(texts) if texts else []
    stats.embedded = len(vectors)
    t3 = loop.time()

    # 4. write in one transaction
    keep = {(doc.id, d.ordinal) for doc, _, d in plan}
    async with session_factory() as session, session.begin():
        rows = [
            {
                "document_id": doc.id,
                "tenant_id": tenant_id,
                "category": doc.category,
                "ordinal": draft.ordinal,
                "section_path": draft.section_path,
                "parent_section": draft.parent_text,
                "text": draft.text,
                "contextual_header": header,
                "token_count": draft.token_count,
                "content_hash": stored_hash(title, draft),
                "embedding": vector,
            }
            for (doc, title, draft), header, vector in zip(todo, headers, vectors, strict=True)
        ]
        for start in range(0, len(rows), 200):  # multi-row upserts instead of one per chunk
            stmt = insert(m.Chunk).values(rows[start : start + 200])
            excluded = stmt.excluded
            stmt = stmt.on_conflict_do_update(
                index_elements=["document_id", "ordinal"],
                set_={
                    col: excluded[col]
                    for col in rows[0]
                    if col not in ("document_id", "ordinal", "tenant_id")
                }
                | {"deleted_at": None},
            )
            await session.execute(stmt)
        stale = [key for key in existing if key not in keep]
        for doc_id, ordinal in stale:
            await session.execute(
                update(m.Chunk)
                .where(m.Chunk.document_id == doc_id, m.Chunk.ordinal == ordinal)
                .values(deleted_at=func.now())
            )
        stats.deleted = len(stale)
        changed = bool(todo or stale)
        if meta is None:
            meta_row = m.IndexMeta(
                tenant_id=tenant_id, embedding_identity=embedding_identity, kb_version=1
            )
            session.add(meta_row)
            stats.kb_version = 1
        else:
            locked = await session.get(m.IndexMeta, tenant_id, with_for_update=True)
            assert locked is not None
            meta_row = locked
            meta_row.embedding_identity = embedding_identity
            if changed:
                meta_row.kb_version += 1
                meta_row.updated_at = func.now()
            stats.kb_version = meta_row.kb_version
        await session.flush()
        meta_row.chunk_count = await refresh_lexeme_stats(session, tenant_id)
    stats.timings_s = {
        "chunk": round(t1 - t0, 3),
        "contextualise": round(t2 - t1, 3),
        "embed": round(t3 - t2, 3),
        "write": round(loop.time() - t3, 3),
    }
    log.info("ingest %s: %s", tenant_id, stats)
    return stats
