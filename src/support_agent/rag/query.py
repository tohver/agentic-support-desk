"""Query understanding (small model): standalone rewrite of follow-ups and translation into the
knowledge base's language, so dense, full-text and the (English) re-ranker see one language."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

LANGUAGE_NAMES = {
    "en": "English",
    "de": "German",
    "pl": "Polish",
    "es": "Spanish",
    "fr": "French",
    "nl": "Dutch",
}

REWRITE_PROMPT = """Rewrite the customer's last message as one standalone question that can be
understood without the conversation. Keep the customer's intent, plan names, dates and details.
{target} Do not answer it.

Conversation (oldest first):
{history}

Last customer message: <message>{question}</message>"""

SAME_LANGUAGE = "If the message is already standalone, return it unchanged."
# A measured failure: with "return it unchanged" in the same prompt, the model often kept a
# standalone German or Polish question untranslated, and the English re-ranker scored it ~0.
TRANSLATE = (
    "Always write the question in {language}, the language of the help centre: translate it, "
    "also when it is already standalone."
)


class StandaloneQuestion(BaseModel):
    question: str = Field(description="the standalone question")


def format_history(history: Sequence[tuple[str, str]], max_turns: int = 6) -> str:
    lines = [f"{role}: {text.strip()[:600]}" for role, text in history[-max_turns:]]
    return "\n".join(lines) if lines else "(no earlier messages)"


def needs_rewrite(
    history: Sequence[tuple[str, str]], language: str | None, kb_language: str
) -> bool:
    """Follow-ups need context; messages detected in another language need translating."""
    return bool(history) or (language is not None and language != kb_language)


async def standalone_question(
    model: Runnable[Any, Any],
    history: Sequence[tuple[str, str]],
    question: str,
    *,
    translate_to: str | None = None,
) -> str:
    """`model` is a chat model with `.with_structured_output(StandaloneQuestion)` applied."""
    if not history and translate_to is None:
        return question
    target = (
        TRANSLATE.format(language=LANGUAGE_NAMES.get(translate_to, translate_to))
        if translate_to
        else SAME_LANGUAGE
    )
    result = await model.ainvoke(
        REWRITE_PROMPT.format(history=format_history(history), question=question, target=target)
    )
    if isinstance(result, StandaloneQuestion) and result.question.strip():
        return result.question.strip()
    return question
