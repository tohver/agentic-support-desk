"""preprocess (no LLM): new turn, PII masking, language and small-talk detection."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage

from support_agent.graph.common import company_of, log_decision, text_of
from support_agent.graph.deps import GraphDeps, NodeFn
from support_agent.graph.state import GraphState, Outcome, TurnState
from support_agent.observability.redaction import MASKED, redact

_SMALLTALK: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(
        r"^(hi|hello|hey|hallo|servus|moin|hola|cześć|czesc|dzień dobry|dzien dobry|"
        r"good (morning|afternoon|evening)|guten (morgen|tag|abend))( there| team)?[\s!.,]*$"
    ),
    "thanks": re.compile(
        r"^((ok(ay)?|great|perfect|super|awesome|cool),? )?"
        r"(thanks?( you)?( so much| a lot| very much)?|thx|ty|cheers|"
        r"danke( schön| sehr)?|vielen dank|dziękuję|dziekuje|dzięki|dzieki|gracias|merci)"
        r"( for (your|the) help)?(,? (that|this) (helps|helped|is helpful|was helpful))?"
        r"[\s!.,]*$"
    ),
    "goodbye": re.compile(
        r"^(bye|goodbye|see you|tschüss|tschuss|ciao|do widzenia|have a (nice|good|great) day)"
        r"[\s!.,]*$"
    ),
    # an acknowledgement is only small talk if we did not just ask the customer something
    "acknowledgement": re.compile(
        r"^((ok(ay)?|got it|cool|great|perfect|alright|all good|sounds good|super)[\s!.,]*){1,3}$"
    ),
}

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        [
            "the",
            "and",
            "is",
            "my",
            "to",
            "i",
            "you",
            "can",
            "how",
            "do",
            "what",
            "a",
            "for",
            "it",
            "not",
            "of",
            "in",
        ]
    ),
    "de": frozenset(
        [
            "der",
            "die",
            "das",
            "und",
            "ist",
            "ich",
            "nicht",
            "mein",
            "meine",
            "ein",
            "eine",
            "wie",
            "kann",
            "ich",
            "zu",
            "mit",
        ]
    ),
    "pl": frozenset(
        [
            "nie",
            "jest",
            "się",
            "mój",
            "moja",
            "jak",
            "czy",
            "na",
            "w",
            "do",
            "mam",
            "to",
            "że",
            "co",
        ]
    ),
    "es": frozenset(
        [
            "el",
            "la",
            "los",
            "las",
            "y",
            "es",
            "mi",
            "no",
            "que",
            "de",
            "en",
            "por",
            "para",
            "cómo",
            "puedo",
        ]
    ),
    "fr": frozenset(
        [
            "le",
            "la",
            "les",
            "et",
            "est",
            "mon",
            "ma",
            "ne",
            "pas",
            "je",
            "de",
            "en",
            "pour",
            "comment",
        ]
    ),
    "nl": frozenset(
        ["de", "het", "een", "en", "is", "mijn", "niet", "ik", "hoe", "kan", "van", "voor", "met"]
    ),
}


def detect_smalltalk(text: str, previous_outcome: Outcome | None) -> str | None:
    t = " ".join(text.lower().split())
    if len(t.split()) > 6:
        return None
    for kind, pattern in _SMALLTALK.items():
        if pattern.match(t):
            if kind == "acknowledgement" and previous_outcome == Outcome.NEEDS_INFO:
                return None  # "ok" may answer our question: let the agents handle it
            return kind
    return None


_LETTERS = {"pl": "ąćęłńśźż", "de": "äöüß"}


def detect_language(text: str) -> str | None:
    """Cheap stop-word vote; None when unsure (agents then mirror the customer's language)."""
    lowered = text.lower()
    words = re.findall(r"[a-zà-ÿąćęłńóśźż]+", lowered)
    scores = {lang: sum(w in stop for w in words) for lang, stop in _STOPWORDS.items()}
    # Letters that only one of the supported languages uses are strong evidence on their own
    # (short questions often contain a single stop word).
    for lang, letters in _LETTERS.items():
        if any(ch in lowered for ch in letters):
            scores[lang] += 2
    lang, best = max(scores.items(), key=lambda kv: kv[1])
    second = sorted(scores.values())[-2]
    return lang if best >= 2 and best > second else None


async def preprocess(state: GraphState) -> dict[str, Any]:
    last = state["messages"][-1]
    if not isinstance(last, HumanMessage) or last.id is None:
        raise ValueError("each turn must start with a customer message")
    raw = text_of(last)
    masked = redact(raw)  # `customer_message` masks too; this covers direct graph calls
    previous = state.get("turn")
    turn = TurnState(
        message_id=last.id,
        text=masked,
        language=detect_language(masked),
        smalltalk=detect_smalltalk(masked, previous.outcome if previous else None),
    )
    update: dict[str, Any] = {"turn": turn, "turn_count": state.get("turn_count", 0) + 1}
    if masked != raw:  # keep only the masked text in the checkpoint and in prompts
        update["messages"] = [HumanMessage(content=masked, id=last.id)]
    log_decision(
        state,
        "preprocess",
        "turn_started",
        language=turn.language,
        smalltalk=turn.smalltalk,
        pii_masked=MASKED.search(masked) is not None,
    )
    return update


def build_preprocess(deps: GraphDeps) -> NodeFn:
    """`preprocess` plus loading the tenant profile once, before the parallel steps use it.

    The classifier, knowledge, account and escalation prompts name the company; reading
    it here keeps the database out of the parallel fan-out.
    """

    async def preprocess_turn(state: GraphState) -> dict[str, Any]:
        await company_of(deps.session_factory, state["ticket"].tenant_id)
        return await preprocess(state)

    return preprocess_turn
