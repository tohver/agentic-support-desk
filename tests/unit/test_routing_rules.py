"""Routing, priority and team rules: pure functions, every rule and its order."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from support_agent.graph.rules import (
    RoutingLimits,
    compute_priority,
    decide_reroute,
    decide_route,
    select_team,
)
from support_agent.graph.state import (
    CustomerContext,
    Handoff,
    IssueType,
    Route,
    TicketClassification,
)

LIMITS = RoutingLimits(max_turns=8, min_classifier_confidence=0.6)
KNOWN = CustomerContext(known=True, account_status="active")
BLOCKED = CustomerContext(known=True, account_status="blocked")
UNKNOWN = CustomerContext(known=False)
NOW = datetime(2026, 11, 28, 12, tzinfo=UTC)


def cls(**overrides: Any) -> TicketClassification:
    base: dict[str, Any] = {
        "issue_type": IssueType.PLANS,
        "urgency": "low",
        "sentiment": "neutral",
        "complexity": "simple",
        "requires_account_action": False,
        "human_requested": False,
        "summary": "s",
        "confidence": 0.9,
    }
    return TicketClassification(**(base | overrides))


def route(
    c: TicketClassification | None,
    customer: CustomerContext = KNOWN,
    *,
    platform: str = "normal",
    turn: int = 1,
) -> tuple[Route, str]:
    d = decide_route(
        c,
        customer,
        platform_urgency=platform,  # type: ignore[arg-type]
        turn_count=turn,
        limits=LIMITS,
        classification_error="boom" if c is None else None,
    )
    return d.route, d.rule


@pytest.mark.parametrize(
    ("c", "customer", "kwargs", "expected"),
    [
        (cls(issue_type=IssueType.BOOKINGS), BLOCKED, {}, (Route.ESCALATION, "blocked_sensitive")),
        (cls(issue_type=IssueType.CLUBS), BLOCKED, {}, (Route.KNOWLEDGE, "knowledge")),
        (  # I-10: an app issue that needs the account is not self-service for a blocked account
            cls(issue_type=IssueType.APP, requires_account_action=True),
            BLOCKED,
            {},
            (Route.ESCALATION, "blocked_sensitive"),
        ),
        (
            cls(issue_type=IssueType.APP, requires_account_action=True),
            KNOWN,
            {},
            (Route.ACCOUNT, "account_action"),
        ),
        (cls(human_requested=True), KNOWN, {}, (Route.ESCALATION, "human_requested")),
        (
            cls(urgency="critical", sentiment="negative"),
            KNOWN,
            {},
            (Route.ESCALATION, "critical_negative"),
        ),
        (
            cls(sentiment="angry"),
            KNOWN,
            {"platform": "critical"},
            (Route.ESCALATION, "critical_negative"),
        ),
        (cls(urgency="critical"), KNOWN, {}, (Route.KNOWLEDGE, "knowledge")),
        (
            cls(complexity="complex", sentiment="angry"),
            KNOWN,
            {},
            (Route.ESCALATION, "complex_angry"),
        ),
        (
            cls(complexity="complex", sentiment="negative"),
            KNOWN,
            {},
            (Route.KNOWLEDGE, "knowledge"),
        ),
        (cls(), KNOWN, {"turn": 9}, (Route.ESCALATION, "turn_limit")),
        (cls(), KNOWN, {"turn": 8}, (Route.KNOWLEDGE, "knowledge")),
        (None, KNOWN, {}, (Route.ESCALATION, "classifier_failed")),
        (cls(issue_type=IssueType.REFUNDS), KNOWN, {}, (Route.ACCOUNT, "refund")),
        (cls(issue_type=IssueType.REFUNDS), UNKNOWN, {}, (Route.ESCALATION, "unknown_customer")),
        (cls(requires_account_action=True), KNOWN, {}, (Route.ACCOUNT, "account_action")),
        (cls(requires_account_action=True), UNKNOWN, {}, (Route.ESCALATION, "unknown_customer")),
        (cls(confidence=0.4), KNOWN, {}, (Route.ACCOUNT, "low_confidence")),
        (cls(confidence=0.4), UNKNOWN, {}, (Route.KNOWLEDGE, "knowledge")),
        (cls(), KNOWN, {}, (Route.KNOWLEDGE, "knowledge")),
    ],
)
def test_routing_rules(
    c: TicketClassification | None,
    customer: CustomerContext,
    kwargs: dict[str, Any],
    expected: tuple[Route, str],
) -> None:
    assert route(c, customer, **kwargs) == expected


def test_rule_order_blocked_beats_human_request() -> None:
    c = cls(issue_type=IssueType.BILLING, human_requested=True)
    assert route(c, BLOCKED) == (Route.ESCALATION, "blocked_sensitive")


def test_rule_order_human_request_beats_refund() -> None:
    assert route(cls(issue_type=IssueType.REFUNDS, human_requested=True))[1] == "human_requested"


def test_every_decision_has_a_reason() -> None:
    d = decide_route(
        cls(requires_account_action=True),
        KNOWN,
        platform_urgency="normal",
        turn_count=1,
        limits=LIMITS,
    )
    assert "account" in d.reason


@pytest.mark.parametrize(
    ("count", "customer", "expected"),
    [
        (0, KNOWN, (Route.ACCOUNT, "reroute")),
        (1, KNOWN, (Route.ESCALATION, "reroute_limit")),
        (0, UNKNOWN, (Route.ESCALATION, "unknown_customer")),
    ],
)
def test_reroute(count: int, customer: CustomerContext, expected: tuple[Route, str]) -> None:
    handoff = Handoff(from_route=Route.KNOWLEDGE, to_route=Route.ACCOUNT, reason="needs data")
    d = decide_reroute(handoff, count, customer, LIMITS)
    assert (d.route, d.rule) == expected


@pytest.mark.parametrize(
    ("c", "platform", "age_h", "escalations", "expected"),
    [
        (cls(), "normal", 1, 0, "normal"),
        (cls(), "low", 1, 0, "low"),
        (cls(urgency="high"), "low", 1, 0, "high"),
        (cls(urgency="high", sentiment="angry"), "normal", 1, 0, "urgent"),
        (cls(), "normal", 30, 0, "high"),
        (cls(), "normal", 1, 1, "high"),
        (cls(urgency="critical", sentiment="angry"), "critical", 48, 2, "urgent"),
        (None, "normal", 1, 0, "normal"),
    ],
)
def test_priority(
    c: TicketClassification | None, platform: str, age_h: int, escalations: int, expected: str
) -> None:
    assert (
        compute_priority(
            c,
            platform_urgency=platform,  # type: ignore[arg-type]
            ticket_created_at=NOW - timedelta(hours=age_h),
            now=NOW,
            recent_escalations=escalations,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("c", "customer", "reason", "team"),
    [
        (cls(issue_type=IssueType.BOOKINGS), BLOCKED, "x", "trust_and_safety"),
        (cls(issue_type=IssueType.BILLING), KNOWN, "x", "billing"),
        (cls(issue_type=IssueType.MEMBERSHIP), KNOWN, "refund above 30.00 EUR", "billing"),
        (cls(issue_type=IssueType.LOGIN), KNOWN, "x", "technical_support"),
        (cls(issue_type=IssueType.PRIVACY), KNOWN, "x", "data_protection"),
        (cls(issue_type=IssueType.CLUBS), KNOWN, "x", "member_services"),
        (None, KNOWN, "x", "member_services"),
    ],
)
def test_team(
    c: TicketClassification | None, customer: CustomerContext, reason: str, team: str
) -> None:
    assert select_team(c, customer, reason) == team
