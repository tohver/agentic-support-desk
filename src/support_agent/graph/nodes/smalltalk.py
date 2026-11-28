"""smalltalk_reply (no LLM): templated replies for greetings, thanks and goodbyes."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from support_agent.graph.common import log_decision, turn_of
from support_agent.graph.state import GraphState, Outcome, Route

TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "greeting": "Hi! How can I help you with your PulseFit membership today?",
        "thanks": "You're welcome! Is there anything else I can help you with?",
        "goodbye": "Thanks for getting in touch. Have a great workout!",
        "acknowledgement": "Great. Let me know if there is anything else I can do for you.",
    },
    "de": {
        "greeting": "Hallo! Wie kann ich dir heute bei deiner PulseFit-Mitgliedschaft helfen?",
        "thanks": "Gern geschehen! Kann ich sonst noch etwas für dich tun?",
        "goodbye": "Danke für deine Nachricht. Viel Spaß beim Training!",
        "acknowledgement": "Prima. Melde dich, wenn ich noch etwas für dich tun kann.",
    },
    "pl": {
        "greeting": "Cześć! W czym mogę dziś pomóc w sprawie członkostwa PulseFit?",
        "thanks": "Nie ma za co! Czy mogę pomóc w czymś jeszcze?",
        "goodbye": "Dziękujemy za kontakt. Udanego treningu!",
        "acknowledgement": "Świetnie. Daj znać, jeśli mogę jeszcze w czymś pomóc.",
    },
}


def smalltalk_text(kind: str, language: str | None) -> str:
    table = TEMPLATES.get(language or "en", TEMPLATES["en"])
    return table.get(kind, TEMPLATES["en"]["acknowledgement"])


async def smalltalk_reply(state: GraphState) -> dict[str, Any]:
    turn = turn_of(state)
    kind = turn.smalltalk or "acknowledgement"
    reply = smalltalk_text(kind, turn.language)
    log_decision(state, "smalltalk", "reply", kind=kind)
    return {
        "messages": [AIMessage(content=reply, name="smalltalk")],
        "turn": {
            "planned_route": Route.SMALLTALK,
            "route_reason": f"small talk: {kind}",
            "handled_by": Route.SMALLTALK,
            "reply": reply,
            "outcome": Outcome.RESOLVED,
        },
    }
