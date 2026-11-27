"""Query understanding: rewrite a follow-up into a standalone question (small model)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

REWRITE_PROMPT = """Rewrite the customer's last message as one standalone question that can be
understood without the conversation. Keep the customer's intent, plan names, dates and details.
If the message is already standalone, return it unchanged. Do not answer it.

Conversation (oldest first):
{history}

Last customer message: <message>{question}</message>"""


class StandaloneQuestion(BaseModel):
    question: str = Field(description="the standalone question")


def format_history(history: Sequence[tuple[str, str]], max_turns: int = 6) -> str:
    lines = [f"{role}: {text.strip()[:600]}" for role, text in history[-max_turns:]]
    return "\n".join(lines) if lines else "(no earlier messages)"


async def standalone_question(
    model: Runnable[Any, Any], history: Sequence[tuple[str, str]], question: str
) -> str:
    """`model` is a chat model with `.with_structured_output(StandaloneQuestion)` applied."""
    if not history:
        return question
    result = await model.ainvoke(
        REWRITE_PROMPT.format(history=format_history(history), question=question)
    )
    if isinstance(result, StandaloneQuestion) and result.question.strip():
        return result.question.strip()
    return question
