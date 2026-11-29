"""What the API does, independent of HTTP: tickets, turns with progress events, confirmations.

`AppServices` holds the long-lived objects (graph with its checkpointer, memory, database). The
routes only translate HTTP to these calls, so tests can build the same services with fake models.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.api.metrics import Metrics
from support_agent.api.security import RateLimiter
from support_agent.auth import Identity
from support_agent.config import Settings
from support_agent.db import models as m
from support_agent.graph.deps import Memory, NoMemory
from support_agent.graph.nodes.account import ConfirmationRequest
from support_agent.graph.runner import (
    TurnResult,
    current_result,
    pending_confirmation,
    thread_config,
)
from support_agent.graph.state import Outcome, TicketInfo
from support_agent.graph.workflow import SupportGraph

# Progress shown to the customer while a turn runs (node -> label); other nodes are internal.
PROGRESS: dict[str, str] = {
    "classifier": "Understanding your message",
    "context_loader": "Loading your account",
    "query_builder": "Preparing the search",
    "knowledge": "Searching the help centre",
    "account": "Checking your account",
    "tools": "Working on your account",
    "escalation": "Handing over to a colleague",
}


class TicketNotFoundError(Exception):
    """The ticket does not exist or belongs to someone else (indistinguishable on purpose)."""


class InvalidRequestError(Exception):
    """The request is well-formed JSON but not acceptable (e.g. a message that is too long)."""


class TicketConflictError(Exception):
    """The request does not fit the ticket's state (busy, confirmation pending or missing)."""


class ConfirmationExpiredError(Exception):
    def __init__(self, result: TurnResult) -> None:
        super().__init__("confirmation expired; the action was not performed")
        self.result = result


Event = tuple[str, dict[str, Any]]


@dataclass
class AppServices:
    settings: Settings
    graph: SupportGraph
    session_factory: async_sessionmaker[AsyncSession]
    now: Callable[[], datetime]
    memory: Memory = field(default_factory=NoMemory)
    metrics: Metrics = field(default_factory=Metrics)
    limiter: RateLimiter = field(init=False)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.limiter = RateLimiter(self.settings.rate_limit_per_minute)

    # ------------------------------------------------------------------ tickets

    async def create_ticket(self, who: Identity, channel: str, subject: str | None) -> str:
        ticket_id = f"tkt_{uuid.uuid4().hex[:16]}"
        async with self.session_factory() as session, session.begin():
            session.add(
                m.Ticket(
                    id=ticket_id,
                    tenant_id=who.tenant_id,
                    customer_id=who.customer_id,
                    channel=channel,
                    subject=subject,
                    status=m.TicketStatus.OPEN,
                    created_at=self.now(),
                )
            )
        return ticket_id

    async def owned_ticket(self, who: Identity, ticket_id: str) -> m.Ticket:
        async with self.session_factory() as session:
            row = await session.get(m.Ticket, ticket_id)
        if row is None or row.tenant_id != who.tenant_id or row.customer_id != who.customer_id:
            raise TicketNotFoundError(ticket_id)
        return row

    async def list_tickets(self, who: Identity, limit: int = 20) -> list[m.Ticket]:
        async with self.session_factory() as session:
            rows = await session.scalars(
                select(m.Ticket)
                .where(m.Ticket.tenant_id == who.tenant_id, m.Ticket.customer_id == who.customer_id)
                .order_by(m.Ticket.updated_at.desc())
                .limit(limit)
            )
            return list(rows)

    async def ticket_details(
        self, who: Identity, ticket_id: str
    ) -> tuple[m.Ticket, list[m.TicketMessage], dict[str, str], ConfirmationRequest | None]:
        row = await self.owned_ticket(who, ticket_id)
        async with self.session_factory() as session:
            messages = list(
                await session.scalars(
                    select(m.TicketMessage)
                    .where(m.TicketMessage.ticket_id == ticket_id)
                    .order_by(m.TicketMessage.created_at, m.TicketMessage.id)
                )
            )
            tags = {
                t.key: t.value
                for t in await session.scalars(
                    select(m.TicketMetadata).where(m.TicketMetadata.ticket_id == ticket_id)
                )
            }
        pending = await pending_confirmation(self.graph, ticket_id)
        return row, messages, tags, pending

    # ------------------------------------------------------------------ turns

    def _lock(self, ticket_id: str) -> asyncio.Lock:
        lock = self._locks.setdefault(ticket_id, asyncio.Lock())
        if lock.locked():
            raise TicketConflictError("this ticket is processing another message")
        return lock

    async def _already_processed(self, ticket_id: str, message_id: str | None) -> bool:
        if message_id is None:
            return False
        async with self.session_factory() as session:
            found = await session.scalar(
                select(m.TicketMessage.id).where(
                    m.TicketMessage.ticket_id == ticket_id,
                    m.TicketMessage.channel_message_id == message_id,
                )
            )
        return found is not None

    async def message_events(
        self, who: Identity, ticket_id: str, text: str, message_id: str | None
    ) -> AsyncIterator[Event]:
        """Run one customer message; yields progress events and finally the result."""
        row = await self.owned_ticket(who, ticket_id)
        if len(text) > self.settings.max_message_chars:
            raise InvalidRequestError(
                f"message longer than {self.settings.max_message_chars} characters"
            )
        lock = self._lock(ticket_id)
        async with lock:
            if await self._already_processed(ticket_id, message_id):  # client retry
                yield (
                    "result",
                    (await current_result(self.graph, ticket_id)).model_dump(mode="json"),
                )
                return
            if await pending_confirmation(self.graph, ticket_id) is not None:
                raise TicketConflictError("answer the pending confirmation first")
            ticket = TicketInfo(
                ticket_id=row.id,
                tenant_id=row.tenant_id,
                customer_id=row.customer_id,
                channel=row.channel,
                platform_urgency=row.platform_urgency,
                created_at=row.created_at,
                subject=row.subject,
            )
            message = HumanMessage(content=text, id=message_id or f"msg_{uuid.uuid4().hex[:16]}")
            started = time.perf_counter()
            async for event in self._run({"messages": [message], "ticket": ticket}, ticket_id):
                yield event
            yield "result", await self._finish(ticket_id, started)

    async def confirm_events(
        self, who: Identity, ticket_id: str, approved: bool, tool_call_id: str | None
    ) -> AsyncIterator[Event]:
        """Answer the pending confirmation (owner only; expires after the configured time)."""
        await self.owned_ticket(who, ticket_id)
        lock = self._lock(ticket_id)
        async with lock:
            pending = await pending_confirmation(self.graph, ticket_id)
            if pending is None:
                raise TicketConflictError("no confirmation is pending on this ticket")
            if tool_call_id is not None and tool_call_id != pending.tool_call_id:
                raise TicketConflictError("another action is waiting for confirmation")
            ttl = timedelta(minutes=self.settings.confirmation_ttl_minutes)
            expired = pending.requested_at is not None and self.now() - pending.requested_at > ttl
            decision = approved and not expired
            self.metrics.confirmations.labels("expired" if expired else str(approved).lower()).inc()
            started = time.perf_counter()
            async for event in self._run(Command(resume={"approved": decision}), ticket_id):
                yield event
            result = await self._finish(ticket_id, started)
            if expired:
                raise ConfirmationExpiredError(TurnResult.model_validate(result))
            yield "result", result

    async def _run(self, payload: Any, ticket_id: str) -> AsyncIterator[Event]:
        seen: set[str] = set()
        async for chunk in self.graph.astream(
            payload, thread_config(ticket_id), stream_mode="updates"
        ):
            for node in chunk:
                if node in PROGRESS and node not in seen:
                    seen.add(node)
                    yield "progress", {"node": node, "label": PROGRESS[node]}

    async def _finish(self, ticket_id: str, started: float) -> dict[str, Any]:
        result = await current_result(self.graph, ticket_id)
        route = result.handled_by.value if result.handled_by else "none"
        if result.outcome is not Outcome.AWAITING_CONFIRMATION:
            self.metrics.messages.labels(route, result.outcome.value).inc()
            self.metrics.turn_seconds.labels(route).observe(time.perf_counter() - started)
        if result.escalation:
            self.metrics.escalations.labels(result.escalation.team).inc()
        return result.model_dump(mode="json")
