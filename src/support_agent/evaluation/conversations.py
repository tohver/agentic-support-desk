"""Scripted multi-turn conversations with real models (`data/eval/conversations.yaml`).

Runs on a throw-away copy of the database (`CREATE DATABASE ... TEMPLATE`), so confirmed
cancellations do not change the seed data, and every scenario has its own memory namespace.
Each ticket ends with a consolidation (as when a ticket closes). Expectations are checked in
code; `control: true` repeats the last ticket with long-term memory off, to show its effect.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
import yaml

from support_agent.config import Settings
from support_agent.graph.deps import GraphDeps, NoMemory, utcnow
from support_agent.graph.runner import TurnResult, confirm, send_message, thread_config
from support_agent.graph.state import Outcome, TicketInfo
from support_agent.graph.workflow import SupportGraph, build_graph
from support_agent.memory.store import PREFERENCES, LongTermMemory

MAX_CONFIRMATIONS = 5


def load_scenarios(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(data["scenarios"])


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class TurnRecord:
    ticket: int
    say: str
    outcome: str
    handled_by: str | None
    reply: str | None
    tools: list[str]
    confirmations: list[str]
    checks: list[Check] = field(default_factory=list)


@dataclass
class ScenarioRecord:
    id: str
    title: str
    customer: str
    turns: list[TurnRecord] = field(default_factory=list)
    memory_checks: list[Check] = field(default_factory=list)
    control: TurnRecord | None = None
    error: str | None = None

    @property
    def checks(self) -> list[Check]:
        return [c for t in self.turns for c in t.checks] + self.memory_checks

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.ok for c in self.checks)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"passed": self.passed}


def check_turn(
    expect: dict[str, Any],
    result: TurnResult,
    haystack: str,
    tools: Sequence[str],
    args: str = "",
) -> list[Check]:
    checks: list[Check] = []
    if "handled_by" in expect:
        want = _as_list(expect["handled_by"])
        got = result.handled_by.value if result.handled_by else None
        checks.append(Check("handled_by", got in want, f"{got} (want {want})"))
    if "outcome" in expect:
        want = _as_list(expect["outcome"])
        checks.append(
            Check("outcome", result.outcome.value in want, f"{result.outcome.value} (want {want})")
        )
    for tool in _as_list(expect.get("tools")):
        checks.append(Check(f"tool {tool}", tool in tools, f"called: {list(tools)}"))
    mentions = _as_list(expect.get("mentions"))
    if mentions:
        found = [m for m in mentions if m.lower() in haystack.lower()]
        checks.append(Check("mentions", bool(found), f"want one of {mentions}"))
    in_args = _as_list(expect.get("args_mention"))
    if in_args:
        found = [m for m in in_args if m.lower() in args.lower()]
        checks.append(Check("args_mention", bool(found), f"want one of {in_args} in {args[:200]}"))
    for word in _as_list(expect.get("absent")):
        checks.append(Check(f"absent {word}", word.lower() not in haystack.lower()))
    return checks


async def _turn_state(graph: SupportGraph, ticket_id: str) -> tuple[list[str], str]:
    """Tool names and a text blob of their arguments for the latest turn."""
    snapshot = await graph.aget_state(thread_config(ticket_id))
    turn = snapshot.values.get("turn")
    records = list(getattr(turn, "tool_calls", []) or [])
    return [r.tool for r in records], json.dumps([r.args for r in records], ensure_ascii=False)


async def run_turn(
    graph: SupportGraph, ticket: TicketInfo, index: int, turn: dict[str, Any]
) -> TurnRecord:
    expect: dict[str, Any] = dict(turn.get("expect") or {})
    result = await send_message(graph, ticket, str(turn["say"]))
    tools, args = await _turn_state(graph, ticket.ticket_id)
    summaries: list[str] = []
    if result.confirmation:
        summaries.append(result.confirmation.summary)
    haystack = " ".join([result.reply or "", *summaries, args])
    record = TurnRecord(
        index,
        str(turn["say"]),
        result.outcome.value,
        result.handled_by.value if result.handled_by else None,
        result.reply,
        tools,
        summaries,
    )
    record.checks = check_turn(expect, result, haystack, tools, args)
    answer = expect.get("confirm")
    if answer is not None:
        approved = answer is True or str(answer).lower() in ("yes", "true")
        rounds = 0
        while result.outcome is Outcome.AWAITING_CONFIRMATION and rounds < MAX_CONFIRMATIONS:
            result = await confirm(graph, ticket.ticket_id, approved)
            rounds += 1
            if result.confirmation:
                record.confirmations.append(result.confirmation.summary)
        tools, args = await _turn_state(graph, ticket.ticket_id)
        haystack = " ".join([result.reply or "", *record.confirmations, args])
        then = dict(expect.get("then") or {})
        record.checks += [
            dataclasses.replace(c, name=f"then {c.name}")
            for c in check_turn(then, result, haystack, tools, args)
        ]
        record.outcome, record.reply, record.tools = result.outcome.value, result.reply, tools
    return record


async def check_memory(
    memory: LongTermMemory, tenant: str, customer: str, expect: dict[str, Any]
) -> list[Check]:
    items = await memory.store.asearch(memory.ns(tenant, customer, PREFERENCES), limit=50)
    stored = {i.key: str(i.value.get("value")) for i in items}
    checks = [
        Check(
            f"memory {key}",
            want.lower() in stored.get(key, "").lower(),
            f"stored: {stored.get(key)!r} (want ~{want!r})",
        )
        for key, want in dict(expect.get("preferences") or {}).items()
    ]
    checks += [
        Check(f"memory no {key}", key not in stored, f"stored: {stored.get(key)!r}")
        for key in _as_list(expect.get("no_preference"))
    ]
    return checks


async def run_scenario(
    deps: GraphDeps, memory: LongTermMemory, checkpointer: Any, scenario: dict[str, Any]
) -> ScenarioRecord:
    sid = str(scenario["id"])
    customer = str(scenario["customer"])
    tenant = deps.settings.default_tenant
    rec = ScenarioRecord(sid, str(scenario["title"]), customer)
    scoped = LongTermMemory(
        memory.store,
        deps.small,
        deps.session_factory,
        deps.settings,
        prefix=(sid,),
        background=False,
    )
    graph = build_graph(dataclasses.replace(deps, memory=scoped), checkpointer)
    tickets = list(scenario["tickets"])
    try:
        for n, spec in enumerate(tickets, 1):
            last = n == len(tickets)
            if last and scenario.get("older_than_recent"):
                await add_filler_tickets(deps, tenant, customer, sid)
            if last and scenario.get("control"):
                blind = build_graph(dataclasses.replace(deps, memory=NoMemory()), checkpointer)
                info = _ticket(tenant, customer, f"{sid}c")
                first = dict(spec["turns"][0])
                rec.control = await run_turn(blind, info, n, first)
            info = _ticket(tenant, customer, f"{sid}t{n}")
            for turn in spec["turns"]:
                rec.turns.append(await run_turn(graph, info, n, dict(turn)))
            await scoped.consolidate(info.ticket_id, idle=True)  # the ticket closes
            if spec.get("memory"):
                rec.memory_checks += await check_memory(scoped, tenant, customer, spec["memory"])
    except Exception as exc:  # a broken scenario is reported, the suite continues
        rec.error = repr(exc)[:500]
    return rec


FILLER = [
    "The customer asked about the opening hours of their club.",
    "The customer asked how to download an invoice in the app.",
    "The customer asked whether towels are provided.",
    "The customer asked how the waiting list for full classes works.",
    "The customer asked how to update their phone number.",
]


async def add_filler_tickets(deps: GraphDeps, tenant: str, customer: str, sid: str) -> None:
    """Closed tickets (no model calls) that push earlier tickets out of the "recent" list."""
    from support_agent.db import models as m
    from support_agent.graph.nodes.context import RECENT_TICKETS

    async with deps.session_factory() as session, session.begin():
        for i in range(RECENT_TICKETS):
            text = FILLER[i % len(FILLER)]
            session.add(
                m.Ticket(
                    id=f"tkt_conv_{sid}f{i}_{uuid.uuid4().hex[:6]}",
                    tenant_id=tenant,
                    customer_id=customer,
                    channel="chat",
                    subject=text[:200],
                    status=m.TicketStatus.RESOLVED,
                    summary=text,
                    created_at=utcnow(),
                )
            )


def _ticket(tenant: str, customer: str, tag: str) -> TicketInfo:
    return TicketInfo(
        ticket_id=f"tkt_conv_{tag}_{uuid.uuid4().hex[:6]}",
        tenant_id=tenant,
        customer_id=customer,
        created_at=utcnow(),
    )


@asynccontextmanager
async def database_copy(settings: Settings, keep: bool = False) -> AsyncIterator[Settings]:
    """A copy of the application database (data, KB index, memory tables) for one run."""
    base = settings.psycopg_dsn
    source = base.rsplit("/", 1)[1].split("?")[0]
    name = f"{source}_conv_{uuid.uuid4().hex[:8]}"
    admin = base.rsplit("/", 1)[0] + "/postgres"
    async with await psycopg.AsyncConnection.connect(admin, autocommit=True) as conn:
        await conn.execute(f'CREATE DATABASE "{name}" TEMPLATE "{source}"')
    url = settings.database_url.rsplit("/", 1)[0] + f"/{name}"
    try:
        yield settings.model_copy(update={"database_url": url})
    finally:
        if not keep:
            async with await psycopg.AsyncConnection.connect(admin, autocommit=True) as conn:
                await conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def summarise(records: Sequence[ScenarioRecord]) -> dict[str, Any]:
    checks = [c for r in records for c in r.checks]
    memory = [r for r in records if r.id.startswith("m")]
    controls = []
    for r, scen_last in ((r, r.turns[-1] if r.turns else None) for r in records):
        if r.control is None or scen_last is None:
            continue
        key = "args_mention"  # the preference was used as a search default, not just named
        mention = next((c for c in scen_last.checks if c.name == key), None)
        blind = next((c for c in r.control.checks if c.name == key), None)
        controls.append(
            {
                "id": r.id,
                "with_memory": bool(mention and mention.ok),
                "without_memory": bool(blind and blind.ok),
            }
        )
    return {
        "scenarios": len(records),
        "passed": sum(r.passed for r in records),
        "checks": len(checks),
        "checks_passed": sum(c.ok for c in checks),
        "memory_scenarios": len(memory),
        "memory_passed": sum(r.passed for r in memory),
        "controls": controls,
        "errors": [r.id for r in records if r.error],
    }
