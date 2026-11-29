"""Pure helpers of the graph: redaction, small talk, language, history trimming, decisions."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from support_agent.graph.common import llm_history, split_turns, transcript
from support_agent.graph.nodes.account import approved, summarise_action
from support_agent.graph.nodes.knowledge import KnowledgeAnswer, decide_knowledge
from support_agent.graph.nodes.preprocess import detect_language, detect_smalltalk
from support_agent.graph.nodes.smalltalk import smalltalk_text
from support_agent.graph.state import Outcome, TurnState, merge_turn
from support_agent.observability.redaction import redact

# ------------------------------------------------------------------------------ redaction


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail me at anna.k+gym@example.co.uk", "mail me at [EMAIL]"),
        ("call +49 170 1234567 please", "call [PHONE] please"),
        ("call 0176-12345678", "call [PHONE]"),
        ("card 4111 1111 1111 1111 was charged", "card [CARD] was charged"),
        ("IBAN DE89 3704 0044 0532 0130 00", "IBAN [IBAN]"),
        # not personal data: kept
        ("booking bkg_00042 on 2026-01-05 at 18:00", "booking bkg_00042 on 2026-01-05 at 18:00"),
        ("order 1234 5678 9012 3456", "order 1234 5678 9012 3456"),  # fails the Luhn check
        ("I paid 49.90 EUR on 05.01.2026", "I paid 49.90 EUR on 05.01.2026"),
    ],
)
def test_redact(text: str, expected: str) -> None:
    assert redact(text) == expected


# ------------------------------------------------------------------------------ small talk


@pytest.mark.parametrize(
    ("text", "previous", "kind"),
    [
        ("Hi!", None, "greeting"),
        ("Guten Morgen", None, "greeting"),
        ("Thanks a lot!", None, "thanks"),
        ("ok, thanks", None, "thanks"),
        ("Danke schön", None, "thanks"),
        ("Bye", None, "goodbye"),
        ("ok", Outcome.RESOLVED, "acknowledgement"),
        ("ok", Outcome.NEEDS_INFO, None),  # may answer our question
        ("Thank you, that helps.", None, "thanks"),
        ("ok great", Outcome.RESOLVED, "acknowledgement"),
        ("ok great", Outcome.NEEDS_INFO, None),
        ("ok, that is not what I asked", None, None),
        ("Hi, I want to cancel my membership", None, None),
        ("thanks, but how do I freeze my membership for two months?", None, None),
    ],
)
def test_smalltalk(text: str, previous: Outcome | None, kind: str | None) -> None:
    assert detect_smalltalk(text, previous) == kind


def test_smalltalk_templates_fall_back_to_english() -> None:
    assert smalltalk_text("thanks", "de").startswith("Gern")
    assert smalltalk_text("thanks", "xx") == smalltalk_text("thanks", "en")


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("How do I freeze my membership and what does it cost?", "en"),
        ("Wie kann ich meine Mitgliedschaft pausieren und ist das kostenlos?", "de"),
        ("Jak mogę zamrozić członkostwo i czy to jest płatne?", "pl"),
        ("Gdzie w aplikacji można pobrać kopię danych?", "pl"),  # one stop word, but "ż"
        ("Größe der Schließfächer?", "de"),
        ("ok", None),
    ],
)
def test_language(text: str, lang: str | None) -> None:
    assert detect_language(text) == lang


# ------------------------------------------------------------------------------ history


def _conversation() -> list[AnyMessage]:
    msgs: list[AnyMessage] = []
    for i in range(1, 5):
        msgs.append(HumanMessage(f"question {i}", id=f"h{i}"))
        msgs.append(
            AIMessage("", tool_calls=[{"name": "list_bookings", "args": {}, "id": f"c{i}"}])
        )
        msgs.append(ToolMessage("x" * 5000 + f" bkg_{i}", tool_call_id=f"c{i}"))
        msgs.append(AIMessage(f"answer {i}"))
    return msgs


def test_split_turns_and_transcript() -> None:
    msgs = _conversation()
    assert len(split_turns(msgs)) == 4
    lines = transcript([*msgs, HumanMessage("latest")], max_turns=2)
    assert lines == [
        ("customer", "question 3"),
        ("agent", "answer 3"),
        ("customer", "question 4"),
        ("agent", "answer 4"),
    ]


def test_llm_history_digests_old_turns_and_keeps_recent_tool_traffic() -> None:
    msgs = [*_conversation(), HumanMessage("cancel the first one", id="h5")]
    digest, recent = llm_history(msgs, max_turns=2)
    assert digest is not None
    assert "question 1" in digest
    assert "answer 3" in digest
    assert "question 4" not in digest
    assert [m.type for m in recent] == ["human", "ai", "tool", "ai", "human"]
    tool = next(m for m in recent if isinstance(m, ToolMessage))
    assert len(str(tool.content)) < 5000
    assert str(tool.content).endswith("(truncated)")


def test_llm_history_drops_unanswered_tool_calls_and_orphans() -> None:
    msgs: list[AnyMessage] = [
        HumanMessage("hi", id="h1"),
        AIMessage("", tool_calls=[{"name": "get_profile", "args": {}, "id": "lost"}]),
        ToolMessage("orphan", tool_call_id="nobody"),
        AIMessage("hello"),
    ]
    _, recent = llm_history(msgs, max_turns=5)
    assert [m.type for m in recent] == ["human", "ai"]
    assert recent[1].content == "hello"


# ------------------------------------------------------------------------------ decisions


def kb(**overrides: Any) -> KnowledgeAnswer:
    base: dict[str, Any] = {
        "answer": "a",
        "cited_sources": [1],
        "answerable": True,
        "needs_clarification": False,
        "policy_requires_human": False,
        "needs_account_data": False,
    }
    return KnowledgeAnswer(**(base | overrides))


@pytest.mark.parametrize(
    ("answer", "valid", "confidence", "action"),
    [
        (kb(), True, 0.9, "answer"),
        (kb(policy_requires_human=True), True, 0.9, "escalate"),
        (kb(needs_account_data=True), True, 0.9, "handoff"),
        (kb(), True, 0.01, "escalate"),
        (kb(needs_clarification=True), True, 0.01, "clarify"),
        (kb(answerable=False, needs_clarification=True), False, 0.9, "clarify"),
        (kb(answerable=False), True, 0.9, "escalate"),
        (kb(), False, 0.9, "escalate"),
    ],
)
def test_decide_knowledge(
    answer: KnowledgeAnswer, valid: bool, confidence: float, action: str
) -> None:
    assert decide_knowledge(answer, valid, confidence, min_confidence=0.02).action == action


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        ({"approved": True}, True),
        ({"approved": "yes"}, False),  # only a real boolean approves
        ("yes", True),
        ("no", False),
        (None, False),
        ({}, False),
    ],
)
def test_approval_values(value: object, expected: bool) -> None:
    assert approved(value) is expected


def test_action_summary() -> None:
    assert summarise_action("cancel_booking", {"booking_id": "bkg_1"}) == "Cancel booking bkg_1"
    assert summarise_action("unknown", {"a": 1}) == "unknown(a=1)"


def test_turn_reducer() -> None:
    first = TurnState(message_id="m1")
    patched = merge_turn(first, {"reply": "hi"})
    assert patched.reply == "hi"
    assert first.reply is None
    fresh = TurnState(message_id="m2")
    assert merge_turn(patched, fresh) is fresh
    with pytest.raises(ValueError, match="before preprocess"):
        merge_turn(None, {"reply": "x"})
