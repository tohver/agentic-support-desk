"""Checkpoints in PostgreSQL: a thread survives a restart (new graph, new connection)."""

from __future__ import annotations

import logging

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.graph.deps import GraphDeps
from support_agent.graph.runner import confirm, send_message, thread_config
from support_agent.graph.state import Outcome, TurnState
from support_agent.graph.workflow import build_graph, postgres_checkpointer
from tests.conftest import TEST_DATABASE_URL
from tests.graph.conftest import ANNA, TicketFactory
from tests.graph.fakes import Brain, call, classification, reply
from tests.integration.conftest import upcoming_bookings

DSN = TEST_DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")


async def test_interrupted_thread_resumes_after_restart(
    deps: GraphDeps,
    brain: Brain,
    ticket: TicketFactory,
    sf: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    booking = (await upcoming_bookings(sf, ANNA))[0]
    brain.classification = classification(issue_type="bookings", requires_account_action=True)
    brain.agent_steps.extend(
        [
            [call("cancel_booking", booking_id=booking)],
            [reply("Your class is cancelled.")],
            [call("list_bookings")],
            [reply("Here is what is still booked.")],
        ]
    )
    t = ticket(ANNA)
    caplog.set_level(logging.WARNING)

    async with postgres_checkpointer(DSN) as saver:
        before = await send_message(build_graph(deps, saver), t, "Cancel my next class")
    assert before.outcome == Outcome.AWAITING_CONFIRMATION
    assert booking in await upcoming_bookings(sf, ANNA)

    # "restart": a new checkpointer connection and a new compiled graph
    async with postgres_checkpointer(DSN) as saver:
        graph = build_graph(deps, saver)
        snapshot = await graph.aget_state(thread_config(t.ticket_id))
        assert isinstance(snapshot.values["turn"], TurnState)  # revived, not a dict
        done = await confirm(graph, t.ticket_id, approved=True)
        assert done.outcome == Outcome.RESOLVED
        assert booking not in await upcoming_bookings(sf, ANNA)

        follow_up = await send_message(graph, t, "What else do I have booked?")
        assert follow_up.outcome == Outcome.RESOLVED
        state = await graph.aget_state(thread_config(t.ticket_id))
        assert state.values["turn_count"] == 2
        await saver.adelete_thread(t.ticket_id)

    unsafe = [r.getMessage() for r in caplog.records if "msgpack" in r.getMessage().lower()]
    assert unsafe == []  # every state type is on the serializer's allow-list
