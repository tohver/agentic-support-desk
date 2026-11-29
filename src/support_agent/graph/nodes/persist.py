"""persist_outcome (no LLM): ticket, messages and tags in one transaction, idempotently.

Re-running a turn (retry, resumed thread) does not duplicate anything: messages are keyed by
`(ticket_id, channel_message_id)` and tags have replace semantics (one value per key).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert

from support_agent.db import models as m
from support_agent.graph.common import log_decision, turn_of
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.nodes.context import TicketOwnershipError
from support_agent.graph.state import GraphState, Outcome, TurnState

STATUS: dict[Outcome, m.TicketStatus] = {
    Outcome.RESOLVED: m.TicketStatus.RESOLVED,
    Outcome.NEEDS_INFO: m.TicketStatus.AWAITING_CUSTOMER,
    Outcome.ESCALATED: m.TicketStatus.ESCALATED,
    Outcome.AWAITING_CONFIRMATION: m.TicketStatus.AWAITING_CUSTOMER,
}


TURN_TAGS = frozenset(
    {
        "route",
        "handled_by",
        "outcome",
        "route_reason",
        "priority",
        "issue_type",
        "sentiment",
        "confidence",
        "team",
        "escalation_reason",
    }
)


def ticket_tags(turn: TurnState) -> dict[str, str]:
    tags: dict[str, str | None] = {
        "route": turn.planned_route.value if turn.planned_route else None,
        "handled_by": turn.handled_by.value if turn.handled_by else None,
        "outcome": turn.outcome.value if turn.outcome else None,
        "route_reason": turn.route_reason,
        "priority": turn.priority,
        "issue_type": turn.classification.issue_type.value if turn.classification else None,
        "sentiment": turn.classification.sentiment if turn.classification else None,
        "confidence": f"{turn.confidence:.3f}" if turn.confidence is not None else None,
        "team": turn.escalation.team if turn.escalation else None,
        "escalation_reason": turn.escalation.reason if turn.escalation else None,
    }
    return {k: v for k, v in tags.items() if v is not None}


def build_persist(deps: GraphDeps) -> NodeFn:
    async def persist(state: GraphState) -> dict[str, Any]:
        turn = turn_of(state)
        ticket = state["ticket"]
        if turn.outcome is None:
            raise RuntimeError("persist reached without an outcome")
        status = STATUS[turn.outcome]
        summary = turn.classification.summary if turn.classification else None
        async with deps.session_factory() as session, session.begin():
            row = await session.get(m.Ticket, ticket.ticket_id, with_for_update=True)
            if row is None:
                row = m.Ticket(
                    id=ticket.ticket_id,
                    tenant_id=ticket.tenant_id,
                    customer_id=ticket.customer_id,
                    channel=ticket.channel,
                    subject=(ticket.subject or summary or turn.text)[:200],
                    status=status,
                    platform_urgency=ticket.platform_urgency,
                    language=(turn.language or "en")[:5],
                    summary=summary,
                    created_at=ticket.created_at,
                )
                session.add(row)
                await session.flush()
            elif row.tenant_id != ticket.tenant_id or row.customer_id != ticket.customer_id:
                raise TicketOwnershipError(f"ticket {ticket.ticket_id} belongs to another customer")
            else:
                row.status = status
                if summary:
                    row.summary = summary
                if row.subject is None:  # created empty by the API
                    row.subject = (ticket.subject or summary or turn.text)[:200]
            messages = [
                {
                    "ticket_id": ticket.ticket_id,
                    "role": m.MessageRole.CUSTOMER,
                    "content": turn.text,
                    "channel_message_id": turn.message_id,
                }
            ]
            if turn.reply:
                messages.append(
                    {
                        "ticket_id": ticket.ticket_id,
                        "role": m.MessageRole.AGENT,
                        "content": turn.reply,
                        "channel_message_id": f"{turn.message_id}:reply",
                    }
                )
            await session.execute(
                insert(m.TicketMessage)
                .values(messages)
                .on_conflict_do_nothing(index_elements=["ticket_id", "channel_message_id"])
            )
            tags = ticket_tags(turn)
            # tags describe the latest turn: drop the ones this turn did not set
            await session.execute(
                delete(m.TicketMetadata).where(
                    m.TicketMetadata.ticket_id == ticket.ticket_id,
                    m.TicketMetadata.key.in_(TURN_TAGS - tags.keys()),
                )
            )
            stmt = insert(m.TicketMetadata).values(
                [{"ticket_id": ticket.ticket_id, "key": k, "value": v} for k, v in tags.items()]
            )
            await session.execute(
                stmt.on_conflict_do_update(
                    index_elements=["ticket_id", "key"], set_={"value": stmt.excluded.value}
                )
            )
        log_decision(state, "persist", "saved", status=status.value, tags=sorted(tags))
        return {}

    return persist
