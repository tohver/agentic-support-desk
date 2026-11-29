"""The conversation scenarios file is well-formed, and turn checks work as documented."""

from __future__ import annotations

from support_agent.config import PROJECT_ROOT
from support_agent.evaluation.conversations import check_turn, load_scenarios
from support_agent.graph.runner import TurnResult
from support_agent.graph.state import Outcome, Route

TURN_KEYS = {
    "handled_by",
    "outcome",
    "tools",
    "mentions",
    "args_mention",
    "absent",
    "confirm",
    "then",
}
TICKET_KEYS = {"turns", "memory"}


def test_scenarios_file_is_valid() -> None:
    scenarios = load_scenarios(PROJECT_ROOT / "data" / "eval" / "conversations.yaml")
    assert len(scenarios) >= 15
    ids = [s["id"] for s in scenarios]
    assert len(ids) == len(set(ids))
    for s in scenarios:
        assert s["customer"].startswith("cus_")
        for ticket in s["tickets"]:
            assert set(ticket) <= TICKET_KEYS
            for turn in ticket["turns"]:
                assert turn["say"].strip()
                assert set(turn.get("expect") or {}) <= TURN_KEYS, s["id"]
    assert sum(1 for s in scenarios if s["id"].startswith("m")) >= 5  # returning customers


def result(outcome: Outcome, handled_by: Route | None, reply: str) -> TurnResult:
    return TurnResult(
        ticket_id="t",
        outcome=outcome,
        reply=reply,
        planned_route=handled_by,
        handled_by=handled_by,
        route_reason=None,
        priority=None,
        confidence=None,
        citations=[],
        escalation=None,
        tools_used=[],
    )


def test_check_turn_accepts_one_of_several_values_and_mentions() -> None:
    r = result(Outcome.RESOLVED, Route.ACCOUNT, "Here are classes at Kreuzberg.")
    expect = {
        "handled_by": "account",
        "outcome": ["resolved", "needs_info"],
        "tools": ["search_classes"],
        "mentions": ["kreuzberg"],
        "absent": ["Mitte"],
    }
    checks = check_turn(expect, r, r.reply or "", ["search_classes"])
    assert all(c.ok for c in checks), checks


def test_check_turn_reports_failures() -> None:
    r = result(Outcome.ESCALATED, Route.ESCALATION, "A colleague will contact you.")
    checks = check_turn({"outcome": "resolved", "mentions": ["Kreuzberg"]}, r, "", [])
    assert [c.ok for c in checks] == [False, False]
