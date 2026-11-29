"""Talk to the support graph from the terminal (real models, persistent threads).

    uv run python scripts/chat.py --customer cus_0002                 # interactive
    uv run python scripts/chat.py --customer cus_0002 -m "Cancel my next class" --yes
    uv run python scripts/chat.py --ticket tkt_demo_1 --customer cus_0002   # continue a thread

Shows the route, the reason, citations and tool calls after every reply. Destructive actions ask
for confirmation (y/n) unless `--yes` / `--no` answers automatically. Long-term memory is on
(`MEMORY_ENABLED`): a resolved or escalated ticket is consolidated before the script exits.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
import uuid

from support_agent.compat import run
from support_agent.config import get_settings
from support_agent.db.session import get_sessionmaker
from support_agent.graph.deps import GraphDeps, utcnow
from support_agent.graph.runner import TurnResult, confirm, send_message
from support_agent.graph.state import Outcome, TicketInfo
from support_agent.graph.workflow import SupportGraph, build_graph, postgres_checkpointer
from support_agent.memory import LongTermMemory, postgres_store


def show(result: TurnResult) -> None:
    pending = result.confirmation
    print(f"\nagent> {result.reply or (pending and (pending.agent_message or pending.summary))}")
    meta = [
        f"outcome={result.outcome.value}",
        f"route={result.planned_route}",
        f"handled_by={result.handled_by}",
        f"priority={result.priority}",
    ]
    if result.confidence is not None:
        meta.append(f"confidence={result.confidence:.2f}")
    print("  [" + ", ".join(meta) + "]")
    print(f"  reason: {result.route_reason}")
    for c in result.citations:
        print(f"  source: {c.title} › {', '.join(c.sections)}")
    if result.tools_used:
        print(f"  tools: {', '.join(result.tools_used)}")
    if result.escalation:
        e = result.escalation
        print(f"  escalated to {e.team} ({e.priority}, {e.response_time}): {e.reason}")
    if result.confirmation:
        print(f"  CONFIRM? {result.confirmation.summary}")


async def answer_confirmations(
    graph: SupportGraph, result: TurnResult, auto: bool | None
) -> TurnResult:
    while result.outcome == Outcome.AWAITING_CONFIRMATION:
        if auto is None:
            answer = await asyncio.to_thread(input, "confirm (y/n)> ")
            choice = answer.strip().lower() in {"y", "yes"}
        else:
            choice = auto
            print(f"confirm> {'yes' if choice else 'no'} (automatic)")
        result = await confirm(graph, result.ticket_id, choice)
        show(result)
    return result


async def main(args: argparse.Namespace) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # Windows console
    settings = get_settings()
    deps = GraphDeps.from_settings(settings, get_sessionmaker())
    ticket = TicketInfo(
        ticket_id=args.ticket or f"tkt_cli_{uuid.uuid4().hex[:8]}",
        tenant_id=settings.default_tenant,
        customer_id=args.customer,
        channel="chat",
        platform_urgency=args.urgency,
        created_at=utcnow(),
    )
    auto = True if args.yes else False if args.no else None
    print(f"ticket {ticket.ticket_id}, customer {ticket.customer_id}, {settings.model_profile}")
    async with (
        postgres_checkpointer(settings.psycopg_dsn) as saver,
        postgres_store(settings) as store,
    ):
        memory = LongTermMemory(store, deps.small, deps.session_factory, settings)
        if settings.memory_enabled:
            deps = dataclasses.replace(deps, memory=memory)
        graph = build_graph(deps, saver)
        messages = args.message or []
        interactive = not messages
        while True:
            if messages:
                text = messages.pop(0)
                print(f"\ncustomer> {text}")
            elif interactive:
                try:
                    text = (await asyncio.to_thread(input, "\ncustomer> ")).strip()
                except EOFError:
                    break
                if not text or text in {"exit", "quit"}:
                    break
            else:
                break
            result = await send_message(graph, ticket, text)
            show(result)
            await answer_confirmations(graph, result, auto)
        await memory.drain()  # finish background consolidations before the store closes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--customer", default="cus_0001", help="authenticated customer id")
    parser.add_argument("--ticket", help="continue an existing thread")
    parser.add_argument(
        "--urgency", default="normal", choices=["low", "normal", "high", "critical"]
    )
    parser.add_argument("-m", "--message", action="append", help="message(s) to send, in order")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--yes", action="store_true", help="approve confirmations automatically")
    group.add_argument("--no", action="store_true", help="decline confirmations automatically")
    run(main(parser.parse_args()))
