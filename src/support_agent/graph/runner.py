"""Entry points used by the API, the UI and the tests: send a message, confirm an action."""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel

from support_agent.graph.nodes.account import ConfirmationRequest
from support_agent.graph.state import (
    Citation,
    EscalationInfo,
    Outcome,
    Route,
    TicketInfo,
    TurnState,
)
from support_agent.graph.workflow import SupportGraph
from support_agent.observability.redaction import redact


class PendingConfirmationError(RuntimeError):
    """A new message arrived while the thread waits for a yes/no on an action."""


class TurnResult(BaseModel):
    ticket_id: str
    outcome: Outcome
    reply: str | None
    planned_route: Route | None
    handled_by: Route | None
    route_reason: str | None
    priority: str | None
    confidence: float | None
    citations: list[Citation]
    escalation: EscalationInfo | None
    confirmation: ConfirmationRequest | None = None
    tools_used: list[str]
    trace_id: str | None = None  # links the reply to its logs and trace (set by the API)


def thread_config(ticket_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": ticket_id}}


def customer_message(text: str, message_id: str | None = None) -> HumanMessage:
    """The graph input, masked here: LangGraph checkpoints it before the first node runs."""
    return HumanMessage(content=redact(text), id=message_id or f"msg_{uuid.uuid4().hex[:16]}")


async def pending_confirmation(graph: SupportGraph, ticket_id: str) -> ConfirmationRequest | None:
    """The action waiting for the customer's yes/no, if any."""
    return await _pending(graph, ticket_id)


async def _pending(graph: SupportGraph, ticket_id: str) -> ConfirmationRequest | None:
    snapshot = await graph.aget_state(thread_config(ticket_id))
    for intr in snapshot.interrupts:
        if isinstance(intr.value, dict) and intr.value.get("type") == "confirm_action":
            return ConfirmationRequest.model_validate(intr.value)
    return None


async def current_result(graph: SupportGraph, ticket_id: str) -> TurnResult:
    snapshot = await graph.aget_state(thread_config(ticket_id))
    values: dict[str, Any] = snapshot.values
    turn: TurnState = values["turn"]
    pending = await _pending(graph, ticket_id)
    outcome = Outcome.AWAITING_CONFIRMATION if pending else turn.outcome
    if outcome is None:
        raise RuntimeError(f"turn of {ticket_id} has no outcome")
    return TurnResult(
        ticket_id=ticket_id,
        outcome=outcome,
        reply=None if pending else turn.reply,
        planned_route=turn.planned_route,
        # only the account agent pauses for a confirmation; its node has not finished yet
        handled_by=Route.ACCOUNT if pending else turn.handled_by,
        route_reason=turn.route_reason,
        priority=turn.priority,
        confidence=turn.confidence,
        citations=turn.citations,
        escalation=turn.escalation,
        confirmation=pending,
        tools_used=[r.tool for r in turn.tool_calls],
    )


async def send_message(
    graph: SupportGraph, ticket: TicketInfo, text: str, *, message_id: str | None = None
) -> TurnResult:
    """Run one customer message through the graph (thread = ticket)."""
    if await _pending(graph, ticket.ticket_id) is not None:
        raise PendingConfirmationError("answer the pending confirmation first")
    message = customer_message(text, message_id)
    await graph.ainvoke({"messages": [message], "ticket": ticket}, thread_config(ticket.ticket_id))
    return await current_result(graph, ticket.ticket_id)


async def confirm(graph: SupportGraph, ticket_id: str, approved: bool) -> TurnResult:
    """Answer the pending confirmation and let the turn finish."""
    if await _pending(graph, ticket_id) is None:
        raise RuntimeError(f"no confirmation pending on {ticket_id}")
    await graph.ainvoke(Command(resume={"approved": approved}), thread_config(ticket_id))
    return await current_result(graph, ticket_id)
