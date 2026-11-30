"""Deterministic decisions: routing, priority, escalation team. Pure functions, unit-tested.

The LLM only describes the message (classification); these rules decide what happens, and every
decision returns a `reason` that is logged and stored in the turn.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from support_agent.graph.state import (
    CustomerContext,
    Handoff,
    IssueType,
    PlatformUrgency,
    Priority,
    Route,
    TicketClassification,
)

# Issues that a blocked account may not resolve through self-service.
BLOCKED_SENSITIVE: frozenset[IssueType] = frozenset(
    {
        IssueType.ACCOUNT,
        IssueType.BILLING,
        IssueType.BOOKINGS,
        IssueType.LOGIN,
        IssueType.MEMBERSHIP,
        IssueType.PERSONAL_TRAINING,
        IssueType.REFUNDS,
    }
)
URGENCY_RANK = {"low": 0, "normal": 1, "medium": 1, "high": 2, "critical": 3}
PRIORITIES: tuple[Priority, ...] = ("low", "normal", "high", "urgent")


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reason: str
    rule: str  # short id of the rule that fired, for metrics and tests


@dataclass(frozen=True)
class RoutingLimits:
    max_turns: int
    min_classifier_confidence: float
    max_reroutes: int = 1


def decide_route(
    classification: TicketClassification | None,
    customer: CustomerContext,
    *,
    platform_urgency: PlatformUrgency,
    turn_count: int,
    limits: RoutingLimits,
    classification_error: str | None = None,
) -> RouteDecision:
    """Rules 1-10 (02 §3), checked in order. Re-routing (rule 11) is `decide_reroute`."""
    c = classification
    if c is not None and customer.blocked and c.issue_type in BLOCKED_SENSITIVE:
        return RouteDecision(
            Route.ESCALATION,
            f"blocked account and a {c.issue_type} issue: needs a human review",
            "blocked_sensitive",
        )
    # I-10: a blocked account gets no self-service account action, whatever the issue type
    # (an app problem that needs the account went to the account agent before).
    if c is not None and customer.blocked and c.requires_account_action:
        return RouteDecision(
            Route.ESCALATION,
            "blocked account and an account action: needs a human review",
            "blocked_sensitive",
        )
    if c is not None and c.human_requested:
        return RouteDecision(Route.ESCALATION, "customer asked for a human", "human_requested")
    critical = c is not None and "critical" in (c.urgency, platform_urgency)
    if c is not None and critical and c.sentiment in ("negative", "angry"):
        return RouteDecision(
            Route.ESCALATION, "critical urgency with negative sentiment", "critical_negative"
        )
    if c is not None and c.complexity == "complex" and c.sentiment == "angry":
        return RouteDecision(
            Route.ESCALATION, "complex issue and an angry customer", "complex_angry"
        )
    if turn_count > limits.max_turns:
        return RouteDecision(
            Route.ESCALATION,
            f"more than {limits.max_turns} messages without resolution",
            "turn_limit",
        )
    if c is None:
        reason = f"classification failed: {classification_error or 'no result'}"
        return RouteDecision(Route.ESCALATION, reason, "classifier_failed")
    if c.issue_type == IssueType.REFUNDS:
        if not customer.known:
            return RouteDecision(
                Route.ESCALATION, "refund for an unknown customer", "unknown_customer"
            )
        return RouteDecision(Route.ACCOUNT, "refund: check payments and apply policy", "refund")
    if c.requires_account_action:
        if not customer.known:
            return RouteDecision(
                Route.ESCALATION, "account action for an unknown customer", "unknown_customer"
            )
        return RouteDecision(
            Route.ACCOUNT, f"{c.issue_type}: needs the customer's account", "account_action"
        )
    if c.confidence < limits.min_classifier_confidence and customer.known:
        return RouteDecision(
            Route.ACCOUNT,
            f"classifier unsure ({c.confidence:.2f}): account agent can also read the KB",
            "low_confidence",
        )
    return RouteDecision(Route.KNOWLEDGE, f"{c.issue_type}: answer from the KB", "knowledge")


def decide_reroute(
    handoff: Handoff, reroute_count: int, customer: CustomerContext, limits: RoutingLimits
) -> RouteDecision:
    """Rule 11: one hand-off to the other specialist; a second one escalates."""
    if reroute_count >= limits.max_reroutes:
        return RouteDecision(
            Route.ESCALATION,
            f"second hand-off ({handoff.from_route} -> {handoff.to_route}): {handoff.reason}",
            "reroute_limit",
        )
    if handoff.to_route == Route.ACCOUNT and not customer.known:
        return RouteDecision(
            Route.ESCALATION,
            "hand-off to account agent for an unknown customer",
            "unknown_customer",
        )
    return RouteDecision(handoff.to_route, f"hand-off: {handoff.reason}", "reroute")


def compute_priority(
    classification: TicketClassification | None,
    *,
    platform_urgency: PlatformUrgency,
    ticket_created_at: datetime,
    now: datetime,
    recent_escalations: int,
) -> Priority:
    """Urgency (max of classifier and platform), raised by negative mood, age and history."""
    score = URGENCY_RANK[platform_urgency]
    if classification is not None:
        score = max(score, URGENCY_RANK[classification.urgency])
        if classification.sentiment in ("negative", "angry"):
            score += 1
    if (now - ticket_created_at).total_seconds() > 24 * 3600:
        score += 1
    if recent_escalations:
        score += 1
    return PRIORITIES[min(score, 3)]


# --- escalation -----------------------------------------------------------------------------

TEAM_BY_ISSUE: dict[IssueType, str] = {
    IssueType.BILLING: "billing",
    IssueType.REFUNDS: "billing",
    IssueType.PROMOTIONS: "billing",
    IssueType.LOGIN: "technical_support",
    IssueType.APP: "technical_support",
    IssueType.PRIVACY: "data_protection",
}
TEAM_LABELS = {
    "trust_and_safety": "Trust & Safety",
    "billing": "Billing",
    "technical_support": "Technical Support",
    "data_protection": "Data Protection",
    "member_services": "Member Services",
}
SLA_LEVEL: dict[Priority, str] = {"urgent": "P1", "high": "P1", "normal": "P2", "low": "P3"}


def select_team(
    classification: TicketClassification | None, customer: CustomerContext, reason: str
) -> str:
    if customer.blocked:
        return "trust_and_safety"
    if classification is None:
        return "member_services"
    if "refund" in reason.lower():
        return "billing"
    return TEAM_BY_ISSUE.get(classification.issue_type, "member_services")
