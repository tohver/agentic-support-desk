"""Long-term memory per customer in the LangGraph store (PostgresStore with a vector index).

Namespaces (02 §5), optionally under a prefix (evaluation runs):

    (tenant, customer, "memories")     one summary per ticket, vector-indexed on "text"
    (tenant, customer, "preferences")  key/value, key = PreferenceKey, newest statement wins
    (tenant, customer, "tickets")      ticket -> memory key + transcript digest (idempotency)

Consolidation runs when a ticket is resolved or escalated (graph node, in the background) or has
been idle for `memory_idle_hours` (`consolidate_idle`). Re-running it on an unchanged transcript
costs nothing; a changed transcript replaces the ticket's summary. A stored summary that the new
one repeats becomes part of one memory (the newest text, all ticket ids): candidates come from the
vector index (`memory_dedup_min_similarity`, tuned for recall) and the small model confirms them,
because embeddings alone cannot tell "yoga at Kreuzberg" from "yoga at Mitte". Retention uses the
store's TTL.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore, Item
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.config import Settings
from support_agent.db import models as m
from support_agent.llm import resilient
from support_agent.memory.consolidation import (
    SameMemory,
    TicketMemory,
    confirm_duplicates,
    extract_memory,
    transcript_text,
)

if TYPE_CHECKING:
    from langgraph.store.postgres.aio import AsyncPostgresStore

log = logging.getLogger(__name__)

MEMORIES = "memories"
PREFERENCES = "preferences"
TICKETS = "tickets"
TERMINAL = frozenset({m.TicketStatus.RESOLVED, m.TicketStatus.ESCALATED})
OPEN = frozenset({m.TicketStatus.OPEN, m.TicketStatus.AWAITING_CUSTOMER})

Action = Literal[
    "written",
    "unchanged",
    "missing",
    "anonymous",
    "still_open",
    "empty",
    "failed",
]


class MemoryIndexMismatchError(RuntimeError):
    """The memory store was built with another embedding model or dimension."""


@dataclass(frozen=True)
class ConsolidationResult:
    ticket_id: str
    action: Action
    memory_key: str | None = None
    merged: list[str] = field(default_factory=list)  # other tickets folded into this memory
    preferences: dict[str, str | None] = field(default_factory=dict)  # applied (None = removed)
    ignored_preferences: list[str] = field(default_factory=list)  # a newer statement exists
    error: str | None = None


def _when(value: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(value["stated_at"]))


class LongTermMemory:
    """Reads and writes one tenant's customer memories; implements the graph's memory port."""

    def __init__(
        self,
        store: BaseStore,
        model: BaseChatModel,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        prefix: tuple[str, ...] = (),
        background: bool = True,
    ) -> None:
        self.store = store
        self.session_factory = session_factory
        self.settings = settings
        self.prefix = prefix
        self.background = background
        self._extract = resilient(model.with_structured_output(TicketMemory))
        self._same = resilient(model.with_structured_output(SameMemory))
        self._tasks: set[asyncio.Task[ConsolidationResult]] = set()
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def ns(self, tenant_id: str, customer_id: str, kind: str) -> tuple[str, ...]:
        return (*self.prefix, tenant_id, customer_id, kind)

    def _ttl(self, days: int) -> float | None:
        """Retention in the store's unit (minutes); stores without TTL (tests) keep items."""
        return days * 24 * 60.0 if self.store.supports_ttl else None

    # ------------------------------------------------------------------ read

    async def recall(self, tenant_id: str, customer_id: str, query: str) -> list[str]:
        """All preferences plus the ticket summaries most similar to the message."""
        prefs = await self.store.asearch(self.ns(tenant_id, customer_id, PREFERENCES), limit=50)
        lines = [
            f"Preference ({p.key.replace('_', ' ')}): {p.value['value']} "
            f"(stated {_when(p.value).date().isoformat()})"
            for p in sorted(prefs, key=lambda p: p.key)
        ]
        ns = self.ns(tenant_id, customer_id, MEMORIES)
        limit = self.settings.memory_recall_limit
        hits = await self.store.asearch(ns, query=query or None, limit=limit)
        lines += [
            f"Earlier ticket ({h.value['date']}, {h.value['status']}): {h.value['text']}"
            for h in hits
        ]
        return lines

    # ------------------------------------------------------------------ write

    async def after_turn(self, ticket_id: str) -> None:
        """Graph hook after a resolved or escalated turn: consolidate (in the background)."""
        if not self.settings.memory_enabled:
            return
        if self.background:
            task = asyncio.create_task(self._safe(ticket_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        else:
            await self._safe(ticket_id)

    async def drain(self) -> None:
        """Wait for background consolidations (shutdown, tests, evaluation)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _safe(self, ticket_id: str) -> ConsolidationResult:
        try:
            return await self.consolidate(ticket_id)
        except Exception as exc:  # memory must never break a conversation
            log.warning("memory consolidation of %s failed: %r", ticket_id, exc)
            return ConsolidationResult(ticket_id, "failed", error=repr(exc)[:300])

    async def consolidate(self, ticket_id: str, *, idle: bool = False) -> ConsolidationResult:
        """Write the ticket's summary and preferences. `idle` also accepts open tickets."""
        async with self.session_factory() as session:
            ticket = await session.get(m.Ticket, ticket_id)
            if ticket is None:
                return ConsolidationResult(ticket_id, "missing")
            if ticket.customer_id is None:
                return ConsolidationResult(ticket_id, "anonymous")
            if ticket.status not in TERMINAL and not idle:
                return ConsolidationResult(ticket_id, "still_open")
            messages = (
                await session.scalars(
                    select(m.TicketMessage)
                    .where(m.TicketMessage.ticket_id == ticket_id)
                    .order_by(m.TicketMessage.created_at, m.TicketMessage.id)
                )
            ).all()
            tenant_id, customer_id = ticket.tenant_id, ticket.customer_id
            status = ticket.status.value
            stated_at = max([ticket.created_at, *(msg.created_at for msg in messages)])
        if not messages:
            return ConsolidationResult(ticket_id, "empty")
        transcript = transcript_text([(msg.role.value, msg.content) for msg in messages])
        digest = hashlib.sha256(f"{status}\n{transcript}".encode()).hexdigest()[:16]

        lock = self._locks.setdefault((tenant_id, customer_id), asyncio.Lock())
        async with lock:  # one customer's memories are updated one ticket at a time
            index_ns = self.ns(tenant_id, customer_id, TICKETS)
            seen = await self.store.aget(index_ns, ticket_id)
            if seen is not None and seen.value.get("digest") == digest:
                return ConsolidationResult(ticket_id, "unchanged", seen.value.get("memory_key"))
            memory = await extract_memory(self._extract, transcript)
            key, merged = await self._write_summary(
                tenant_id, customer_id, ticket_id, memory.summary, status, stated_at, seen
            )
            await self.store.aput(
                index_ns,
                ticket_id,
                {"memory_key": key, "digest": digest},
                index=False,
                ttl=self._ttl(self.settings.memory_summary_ttl_days),
            )
            applied, ignored = await self._write_preferences(
                tenant_id, customer_id, ticket_id, memory, stated_at
            )
        log.info(
            "memory consolidated ticket=%s key=%s merged=%s preferences=%s ignored=%s",
            ticket_id,
            key,
            merged,
            sorted(applied),
            ignored,
        )
        return ConsolidationResult(ticket_id, "written", key, merged, applied, ignored)

    async def _write_summary(
        self,
        tenant_id: str,
        customer_id: str,
        ticket_id: str,
        summary: str,
        status: str,
        stated_at: datetime,
        seen: Item | None,
    ) -> tuple[str, list[str]]:
        """Store the summary; fold near-duplicates into one memory keyed by the newest ticket."""
        ns = self.ns(tenant_id, customer_id, MEMORIES)
        if seen is not None:  # the ticket was consolidated before: drop its old entry first
            old_key = str(seen.value.get("memory_key") or "")
            old = await self.store.aget(ns, old_key) if old_key else None
            if old is not None and old.value["tickets"] == [ticket_id]:
                await self.store.adelete(ns, old_key)
        dups = await self._duplicates(ns, summary)
        entries = [
            {
                "text": summary,
                "ticket_id": ticket_id,
                "tickets": [ticket_id],
                "date": stated_at.date().isoformat(),
                "stated_at": stated_at.isoformat(),
                "status": status,
            },
            *(h.value for h in dups),
        ]
        newest = max(entries, key=_when)
        tickets = sorted({t for e in entries for t in e["tickets"]})
        key = str(newest["ticket_id"])
        for h in dups:
            if h.key != key:
                await self.store.adelete(ns, h.key)
        await self.store.aput(
            ns,
            key,
            {**newest, "tickets": tickets},
            index=["text"],
            ttl=self._ttl(self.settings.memory_summary_ttl_days),
        )
        # every folded ticket now points at the merged memory
        index_ns = self.ns(tenant_id, customer_id, TICKETS)
        for other in tickets:
            if other == ticket_id:
                continue
            item = await self.store.aget(index_ns, other)
            if item is not None and item.value.get("memory_key") != key:
                await self.store.aput(
                    index_ns,
                    other,
                    {**item.value, "memory_key": key},
                    index=False,
                    ttl=self._ttl(self.settings.memory_summary_ttl_days),
                )
        return key, [t for t in tickets if t != ticket_id]

    async def _duplicates(self, ns: tuple[str, ...], summary: str) -> list[Item]:
        """Two stages: similar stored summaries (embedding pre-filter, tuned for recall), then
        the small model keeps only true repeats. If that call fails, nothing is merged."""
        threshold = self.settings.memory_dedup_min_similarity
        hits = await self.store.asearch(ns, query=summary, limit=5)
        candidates = [h for h in hits if h.score is not None and h.score >= threshold]
        if not candidates:
            return []
        try:
            keep = await confirm_duplicates(
                self._same, summary, [h.value["text"] for h in candidates]
            )
        except Exception as exc:
            log.warning("memory dedup check failed, nothing merged: %r", exc)
            return []
        return [candidates[i] for i in keep]

    async def _write_preferences(
        self,
        tenant_id: str,
        customer_id: str,
        ticket_id: str,
        memory: TicketMemory,
        stated_at: datetime,
    ) -> tuple[dict[str, str | None], list[str]]:
        """Newest statement wins, also when an older ticket is consolidated later."""
        ns = self.ns(tenant_id, customer_id, PREFERENCES)
        applied: dict[str, str | None] = {}
        ignored: list[str] = []
        for pref in memory.preferences:
            current = await self.store.aget(ns, pref.key.value)
            if (
                current is not None
                and current.value.get("ticket_id") != ticket_id
                and _when(current.value) > stated_at
            ):
                ignored.append(pref.key.value)
                continue
            if pref.value is None:
                if current is not None:
                    await self.store.adelete(ns, pref.key.value)
                applied[pref.key.value] = None
                continue
            await self.store.aput(
                ns,
                pref.key.value,
                {"value": pref.value, "ticket_id": ticket_id, "stated_at": stated_at.isoformat()},
                index=False,
                ttl=self._ttl(self.settings.memory_preference_ttl_days),
            )
            applied[pref.key.value] = pref.value
        return applied, ignored

    # ------------------------------------------------------------------ maintenance

    async def consolidate_idle(self, now: datetime) -> list[ConsolidationResult]:
        """Consolidate open tickets without activity for `memory_idle_hours`."""
        cutoff = now - timedelta(hours=self.settings.memory_idle_hours)
        async with self.session_factory() as session:
            ids = (
                await session.scalars(
                    select(m.Ticket.id).where(
                        m.Ticket.status.in_(list(OPEN)),
                        m.Ticket.customer_id.is_not(None),
                        m.Ticket.updated_at < cutoff,
                    )
                )
            ).all()
        return [await self.consolidate(ticket_id, idle=True) for ticket_id in ids]

    async def forget(self, tenant_id: str, customer_id: str) -> int:
        """Delete everything remembered about a customer (erasure request). Returns the count."""
        deleted = 0
        for kind in (MEMORIES, PREFERENCES, TICKETS):
            ns = self.ns(tenant_id, customer_id, kind)
            while items := await self.store.asearch(ns, limit=100):
                for item in items:
                    await self.store.adelete(item.namespace, item.key)
                deleted += len(items)
        return deleted


# ---------------------------------------------------------------------- PostgreSQL store

IDENTITY_NS = ("_system", "memory")


async def check_identity(store: BaseStore, identity: str) -> None:
    """Record the embedding identity on first use; refuse a store built with another one."""
    item = await store.aget(IDENTITY_NS, "embedding")
    if item is None:
        await store.aput(IDENTITY_NS, "embedding", {"identity": identity}, index=False)
    elif item.value.get("identity") != identity:
        raise MemoryIndexMismatchError(
            f"memory store built with {item.value.get('identity')}, active embeddings are "
            f"{identity}; re-embed the memories or use the original embedding settings"
        )


@asynccontextmanager
async def postgres_store(settings: Settings) -> AsyncIterator[AsyncPostgresStore]:
    """`AsyncPostgresStore` with an HNSW halfvec index (cosine) and TTL; creates its tables."""
    from langgraph.store.postgres.aio import AsyncPostgresStore
    from langgraph.store.postgres.base import PostgresIndexConfig

    from support_agent import llm

    index: PostgresIndexConfig = {
        "dims": settings.embedding_dimensions,
        "embed": llm.embeddings(settings),
        "fields": ["text"],
        "ann_index_config": {"kind": "hnsw", "vector_type": "halfvec"},
        "distance_type": "cosine",
    }
    async with AsyncPostgresStore.from_conn_string(
        settings.psycopg_dsn,
        index=index,
        ttl={"refresh_on_read": False, "sweep_interval_minutes": 60},
    ) as store:
        await store.setup()
        await check_identity(store, llm.embedding_identity(settings))
        yield store
