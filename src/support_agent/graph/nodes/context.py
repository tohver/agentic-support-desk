"""context_loader (no LLM) and query_builder (small model for follow-ups and translation).

Both run in parallel with the classifier.
"""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import select

from support_agent.db import models as m
from support_agent.graph.common import log_decision, transcript, turn_of
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.state import CustomerContext, GraphState, TicketInfo
from support_agent.llm import resilient
from support_agent.rag.query import StandaloneQuestion, needs_rewrite, standalone_question
from support_agent.tools.services import CustomerServices

RECENT_TICKETS = 5


class TicketOwnershipError(PermissionError):
    """The ticket id belongs to another customer or tenant."""


async def _recent_tickets(deps: GraphDeps, ticket: TicketInfo) -> list[dict[str, Any]]:
    async with deps.session_factory() as session:
        existing = await session.get(m.Ticket, ticket.ticket_id)
        if existing is not None and (
            existing.tenant_id != ticket.tenant_id or existing.customer_id != ticket.customer_id
        ):
            raise TicketOwnershipError(f"ticket {ticket.ticket_id} belongs to another customer")
        rows = await session.scalars(
            select(m.Ticket)
            .where(
                m.Ticket.tenant_id == ticket.tenant_id,
                m.Ticket.customer_id == ticket.customer_id,
                m.Ticket.id != ticket.ticket_id,
            )
            .order_by(m.Ticket.created_at.desc())
            .limit(RECENT_TICKETS)
        )
        return [
            {
                "ticket_id": t.id,
                "date": t.created_at.date().isoformat(),
                "subject": t.subject,
                "status": t.status.value,
                "summary": (t.summary or "")[:200],
            }
            for t in rows
        ]


def build_context_loader(deps: GraphDeps) -> NodeFn:
    async def context_loader(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        if ticket.customer_id is None:
            log_decision(state, "context_loader", "anonymous")
            return {"customer": CustomerContext(known=False)}
        services = CustomerServices(
            deps.session_factory, ticket.tenant_id, ticket.customer_id, ticket.ticket_id, deps.now
        )
        # Ownership check first, then the two small reads one after another (a few ms): a failed
        # check must not cancel a concurrent write-capable session midway. Memory recall uses
        # its own store and runs in parallel.
        memory_task = asyncio.create_task(
            deps.memory.recall(ticket.tenant_id, ticket.customer_id, turn_of(state).text)
        )
        try:
            recent = await _recent_tickets(deps, ticket)
            profile = await services.get_profile()
        except BaseException:
            memory_task.cancel()
            raise
        memories = await memory_task
        if not profile.ok:
            log_decision(state, "context_loader", "unknown_customer", error=profile.error)
            return {"customer": CustomerContext(known=False, recent_tickets=recent)}
        data = dict(profile.data)
        customer = CustomerContext(
            known=True,
            first_name=data.pop("first_name", None),
            account_status=data.get("account_status"),
            status_reason=data.get("status_reason"),
            language=data.get("language"),
            profile={k: v for k, v in data.items() if v is not None},
            recent_tickets=recent,
            memories=memories,
        )
        log_decision(
            state,
            "context_loader",
            "loaded",
            account_status=customer.account_status,
            recent_tickets=len(recent),
            memories=len(memories),
        )
        return {"customer": customer}

    return context_loader


def build_query_builder(deps: GraphDeps) -> NodeFn:
    rewriter = resilient(deps.small.with_structured_output(StandaloneQuestion))

    async def query_builder(state: GraphState) -> dict[str, Any]:
        turn = turn_of(state)
        history = transcript(state["messages"], max_turns=3)
        query = turn.text
        kb_language = deps.settings.kb_language
        if needs_rewrite(history, turn.language, kb_language, turn.text):
            translate = kb_language if turn.language not in (None, kb_language) else None
            try:
                query = await standalone_question(
                    rewriter, history, turn.text, translate_to=translate
                )
            except Exception as exc:  # the raw message is a usable fallback
                log_decision(state, "query_builder", "rewrite_failed", error=repr(exc)[:300])
        try:
            embedding: list[float] | None = await deps.knowledge.embed_query(query)
        except Exception as exc:  # retrieval embeds again (or falls back) later
            log_decision(state, "query_builder", "embedding_failed", error=repr(exc)[:300])
            embedding = None
        # Speculative search while the classifier runs: most tickets end in the knowledge agent,
        # which then joins this search (local retrieval: costs CPU, not money).
        if embedding is not None and deps.settings.retrieval_prefetch:
            deps.knowledge.prefetch(query, query_embedding=embedding)
        log_decision(state, "query_builder", "built", rewritten=query != turn.text, query=query)
        return {"turn": {"standalone_query": query, "query_embedding": embedding}}

    return query_builder
