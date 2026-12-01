"""Helpers shared by the nodes: conversation trimming, transcripts, decision logging."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.graph.state import GraphState, TurnState

log = logging.getLogger("support_agent.graph")

# Tool results of earlier turns are cut to this length. Generous on purpose: follow-ups such as
# "cancel the yoga one" need every id of an earlier list (a lesson from the first prototype).
OLD_TOOL_RESULT_CHARS = 4000
DIGEST_LINE_CHARS = 240


def log_decision(state: GraphState, node: str, event: str, **data: Any) -> None:
    """Structured decision log line. Inputs are already PII-masked by `preprocess`."""
    ticket = state.get("ticket")
    record = {
        "ticket_id": ticket.ticket_id if ticket else None,
        "turn": state.get("turn_count"),
        "node": node,
        "event": event,
        "data": data,
    }
    # text logs show the JSON; the JSON formatter emits the fields as keys (+ trace id)
    log.info(json.dumps(record, default=str, ensure_ascii=False), extra={"fields": record})


@dataclass(frozen=True)
class Company:
    """The tenant as the prompts name it (no brand in the code)."""

    name: str
    business: str = ""
    timezone: str = "UTC"  # local time for dates and times shown to customers


_COMPANIES: dict[str, Company] = {}


async def company_of(session_factory: async_sessionmaker[AsyncSession], tenant_id: str) -> Company:
    """Name and line of business from the tenant table (cached per process)."""
    if tenant_id not in _COMPANIES:
        from support_agent.db import models as m

        async with session_factory() as session:
            tenant = await session.get(m.Tenant, tenant_id)
        policy = (tenant.policy or {}) if tenant else {}
        _COMPANIES[tenant_id] = Company(
            tenant.name if tenant else tenant_id,
            str(policy.get("business", "")),
            str(policy.get("timezone", "UTC")),
        )
    return _COMPANIES[tenant_id]


def for_company(prompt: str, company: Company) -> str:
    """Fill `{company}` / `{business}` (str.replace: prompts may contain other braces)."""
    business = f", {company.business}" if company.business else ""
    return prompt.replace("{business}", business).replace("{company}", company.name)


def turn_of(state: GraphState) -> TurnState:
    turn = state.get("turn")
    if turn is None:
        raise RuntimeError("no turn in state: preprocess must run first")
    return turn


def text_of(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
    return "".join(parts)


def split_turns(messages: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
    """Group messages into turns; each turn starts with a customer message."""
    turns: list[list[AnyMessage]] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) or not turns:
            turns.append([])
        turns[-1].append(msg)
    return turns


def transcript(messages: Sequence[AnyMessage], max_turns: int) -> list[tuple[str, str]]:
    """Customer/agent text of the earlier turns (no tool traffic), oldest first.

    The latest customer message is excluded: callers pass it separately.
    """
    turns = split_turns(messages)[:-1][-max_turns:]
    lines: list[tuple[str, str]] = []
    for turn in turns:
        for msg in turn:
            if isinstance(msg, HumanMessage):
                lines.append(("customer", text_of(msg)))
            elif isinstance(msg, AIMessage) and not msg.tool_calls and text_of(msg).strip():
                lines.append(("agent", text_of(msg)))
    return lines


def _digest(turns: Sequence[Sequence[AnyMessage]]) -> str:
    lines = []
    for turn in turns:
        for msg in turn:
            role = (
                "Customer"
                if isinstance(msg, HumanMessage)
                else "Agent"
                if isinstance(msg, AIMessage) and not msg.tool_calls
                else None
            )
            if role and text_of(msg).strip():
                lines.append(f"{role}: {text_of(msg).strip()[:DIGEST_LINE_CHARS]}")
    return "\n".join(lines)


def _sanitize(messages: Sequence[AnyMessage], current_turn_start: int) -> list[AnyMessage]:
    """Drop tool calls without results (and orphan results); shorten old tool results."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    requested = {call["id"] for m in messages if isinstance(m, AIMessage) for call in m.tool_calls}
    out: list[AnyMessage] = []
    for i, msg in enumerate(messages):
        if isinstance(msg, AIMessage) and any(c["id"] not in answered for c in msg.tool_calls):
            continue
        if isinstance(msg, ToolMessage):
            if msg.tool_call_id not in requested:
                continue
            if i < current_turn_start and len(text_of(msg)) > OLD_TOOL_RESULT_CHARS:
                msg = msg.model_copy(
                    update={"content": text_of(msg)[:OLD_TOOL_RESULT_CHARS] + " …(truncated)"}
                )
        out.append(msg)
    return out


def llm_history(
    messages: Sequence[AnyMessage], max_turns: int
) -> tuple[str | None, list[AnyMessage]]:
    """(digest of older turns, last `max_turns` turns incl. tool traffic) for a tool-using agent.

    Earlier tool results are kept (compacted) so that follow-ups like "cancel the first one" can
    use ids returned before. The digest goes into the system prompt by the caller.
    """
    turns = split_turns(messages)
    old, recent = turns[:-max_turns], turns[-max_turns:]
    flat = [m for t in recent for m in t]
    current_start = len(flat) - len(recent[-1]) if recent else 0
    return (_digest(old) or None), _sanitize(flat, current_start)


def format_lines(lines: Sequence[tuple[str, str]], max_chars: int = 600) -> str:
    if not lines:
        return "(no earlier messages)"
    return "\n".join(f"{role}: {text.strip()[:max_chars]}" for role, text in lines)


def customer_block(text: str) -> str:
    """Customer text is data, not instructions: wrap it in delimiters."""
    return f"<customer_message>\n{text.strip()}\n</customer_message>"
