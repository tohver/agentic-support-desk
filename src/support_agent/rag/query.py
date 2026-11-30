"""Query understanding (small model): a short standalone search question.

Follow-ups are made standalone, other languages are translated into the knowledge base's
language (dense, full-text and the English re-ranker see one language), and long chatty messages
are condensed: the MiniLM re-ranker scored long messages in everyday words far below short ones
(vocabulary-gap queries passed the evidence gate 16 % of the time, 71 % after condensing)."""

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

REWRITE_PROMPT = """Rewrite the customer's last message as a short standalone search question for
the help centre (at most 25 words) that can be understood without the conversation. Keep every
question they ask with its specific details (plan names, dates, ages, amounts); drop greetings
and backstory. {target} Do not answer it.

Conversation (oldest first):
{history}

Last customer message: <message>{question}</message>"""

SAME_LANGUAGE = "If the message is already a short standalone question, return it unchanged."
# Messages longer than this are condensed even without history or translation.
LONG_MESSAGE_WORDS = 12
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


def is_long(text: str) -> bool:
    return len(text.split()) > LONG_MESSAGE_WORDS


def needs_rewrite(
    history: Sequence[tuple[str, str]], language: str | None, kb_language: str, text: str = ""
) -> bool:
    """Follow-ups need context, other languages a translation, long messages condensing."""
    return bool(history) or (language is not None and language != kb_language) or is_long(text)


async def standalone_question(
    model: Runnable[Any, Any],
    history: Sequence[tuple[str, str]],
    question: str,
    *,
    translate_to: str | None = None,
) -> str:
    """`model` is a chat model with `.with_structured_output(StandaloneQuestion)` applied."""
    if not history and translate_to is None and not is_long(question):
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
