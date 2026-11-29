"""supervisor (no LLM): applies the routing rules, computes priority, bounds re-routing."""

from __future__ import annotations

from typing import Any

from support_agent.graph.common import log_decision, turn_of
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.rules import (
    RoutingLimits,
    compute_priority,
    decide_reroute,
    decide_route,
)
from support_agent.graph.state import CustomerContext, GraphState, Route


def build_supervisor(deps: GraphDeps) -> NodeFn:
    limits = RoutingLimits(
        max_turns=deps.settings.max_turns_per_ticket,
        min_classifier_confidence=deps.calibration.classifier_min_confidence,
    )

    async def supervisor(state: GraphState) -> dict[str, Any]:
        turn = turn_of(state)
        ticket = state["ticket"]
        customer = state.get("customer") or CustomerContext()
        patch: dict[str, Any] = {}
        if turn.handoff is not None:
            decision = decide_reroute(turn.handoff, turn.reroute_count, customer, limits)
            patch.update(handoff=None, reroute_count=turn.reroute_count + 1)
        else:
            decision = decide_route(
                turn.classification,
                customer,
                platform_urgency=ticket.platform_urgency,
                turn_count=state.get("turn_count", 1),
                limits=limits,
                classification_error=turn.classification_error,
            )
            patch["priority"] = compute_priority(
                turn.classification,
                platform_urgency=ticket.platform_urgency,
                ticket_created_at=ticket.created_at,
                now=deps.now(),
                recent_escalations=sum(
                    t.get("status") == "escalated" for t in customer.recent_tickets
                ),
            )
        patch.update(planned_route=decision.route, route_reason=decision.reason)
        if decision.route == Route.ESCALATION:
            patch["escalation_trigger"] = decision.reason
        log_decision(
            state,
            "supervisor",
            "routed",
            route=decision.route,
            rule=decision.rule,
            reason=decision.reason,
            priority=patch.get("priority", turn.priority),
        )
        return {"turn": patch}

    return supervisor


def after_supervisor(state: GraphState) -> str:
    route = turn_of(state).planned_route
    return {Route.KNOWLEDGE: "knowledge", Route.ACCOUNT: "account"}.get(
        route or Route.ESCALATION, "escalation"
    )
