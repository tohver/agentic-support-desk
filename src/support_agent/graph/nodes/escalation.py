"""escalation_agent: team and priority by rules, hand-off note by the LLM, reply from a template.

The customer-facing time frame comes from the tenant's configuration, never from the model.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from support_agent.db import models as m
from support_agent.graph.common import (
    company_of,
    for_company,
    format_lines,
    log_decision,
    transcript,
    turn_of,
)
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.rules import SLA_LEVEL, TEAM_LABELS, compute_priority, select_team
from support_agent.graph.state import (
    CustomerContext,
    EscalationInfo,
    GraphState,
    Outcome,
    Route,
    ToolCallRecord,
)
from support_agent.llm import resilient
from support_agent.tools.registry import SPECS

SYSTEM = """You write internal hand-off notes for {company} support specialists. Be factual and
short. Do not include e-mail addresses, phone numbers or payment details. Do not promise anything
to the customer."""

DEFAULT_SLA = {
    "P1": "within 2 hours",
    "P2": "within 8 business hours",
    "P3": "within 2 business days",
}

REPLY = (
    "{greeting}I have passed your request to our {team} team, together with everything you told "
    "me, so you will not need to repeat it. A specialist will get back to you {response_time}. "
    "Your reference is {ticket_id}."
)
# after a partial KB answer (I-11): the answered part first, then the hand-off for the rest
PARTIAL_REPLY = (
    "{answer}\n\nFor the rest of your question, I have passed your request to our {team} team. "
    "A specialist will get back to you {response_time}. Your reference is {ticket_id}."
)


class HandoffNote(BaseModel):
    summary: str = Field(description="2-3 sentences: what the customer wants and why")
    next_step: str = Field(description="the concrete next step for the specialist")


def actions_taken(records: list[ToolCallRecord]) -> list[str]:
    """Writes attempted this turn, described from the tool results (code, not the LLM)."""
    out = []
    for r in records:
        spec = SPECS.get(r.tool)
        if spec is None or not spec.writes:
            continue
        status = "declined by customer" if r.confirmed is False else ("ok" if r.ok else r.error)
        out.append(f"{r.tool}({', '.join(f'{k}={v}' for k, v in r.args.items())}): {status}")
    return out


def build_escalation_agent(deps: GraphDeps) -> NodeFn:
    model = resilient(deps.large.with_structured_output(HandoffNote))

    async def escalation(state: GraphState) -> dict[str, Any]:
        turn = turn_of(state)
        ticket = state["ticket"]
        customer = state.get("customer") or CustomerContext()
        reason = turn.escalation_trigger or turn.route_reason or "needs a specialist"
        team = select_team(turn.classification, customer, reason)
        priority = turn.priority or compute_priority(
            turn.classification,
            platform_urgency=ticket.platform_urgency,
            ticket_created_at=ticket.created_at,
            now=deps.now(),
            recent_escalations=0,
        )
        level = SLA_LEVEL[priority]
        async with deps.session_factory() as session:
            tenant = await session.get(m.Tenant, ticket.tenant_id)
        sla = {**DEFAULT_SLA, **(tenant.escalation_sla if tenant else {})}
        actions = actions_taken(turn.tool_calls)

        history = [*transcript(state["messages"], max_turns=4), ("customer", turn.text)]
        prompt = (
            f"Escalation reason: {reason}\nTeam: {team}\nPriority: {level}\n"
            f"Classifier summary: {turn.classification.summary if turn.classification else '-'}\n"
            f"Actions taken: {actions or 'none'}\n\nConversation:\n{format_lines(history)}"
        )
        try:
            company = await company_of(deps.session_factory, ticket.tenant_id)
            note = await model.ainvoke(
                [SystemMessage(for_company(SYSTEM, company)), HumanMessage(prompt)]
            )
            if not isinstance(note, HandoffNote):
                raise TypeError(type(note).__name__)
        except Exception as exc:  # template note: the hand-off must never fail
            log_decision(state, "escalation", "note_failed", error=repr(exc)[:300])
            note = HandoffNote(
                summary=turn.classification.summary if turn.classification else turn.text[:300],
                next_step="Review the conversation and contact the customer.",
            )
        info = EscalationInfo(
            team=team,
            priority=level,
            reason=reason,
            summary=note.summary,
            actions_taken=actions,
            next_step=note.next_step,
            response_time=sla[level],
        )
        greeting = f"Thanks, {customer.first_name}. " if customer.first_name else ""
        template = PARTIAL_REPLY if turn.partial_reply else REPLY
        reply = template.format(
            answer=(turn.partial_reply or "").strip(),
            greeting=greeting,
            team=TEAM_LABELS.get(team, team),
            response_time=info.response_time,
            ticket_id=ticket.ticket_id,
        )
        log_decision(state, "escalation", "handed_off", team=team, priority=level, reason=reason)
        return {
            "messages": [AIMessage(content=reply, name="escalation")],
            "turn": {
                "escalation": info,
                "reply": reply,
                "handled_by": Route.ESCALATION,
                "outcome": Outcome.ESCALATED,
            },
        }

    return escalation
