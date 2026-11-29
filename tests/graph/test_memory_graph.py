"""Long-term memory in the graph: a preference stated in ticket 1 reaches the agent in ticket 2."""

from __future__ import annotations

import dataclasses

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.graph.deps import GraphDeps
from support_agent.graph.runner import send_message
from support_agent.graph.state import IssueType, Outcome
from support_agent.graph.workflow import SupportGraph, build_graph, serializer
from support_agent.memory import LongTermMemory, PreferenceKey, StatedPreference, TicketMemory
from support_agent.rag.embeddings import HashingEmbeddings
from tests.graph.conftest import ANNA, BEN, TENANT, TicketFactory
from tests.graph.fakes import Brain, ScriptedChatModel, classification, reply

SF = async_sessionmaker[AsyncSession]
ACCOUNT_ACTION = {"issue_type": IssueType.BOOKINGS, "requires_account_action": True}
KREUZBERG = StatedPreference(key=PreferenceKey.PREFERRED_CLUB, value="PulseFit Berlin Kreuzberg")


@pytest.fixture
def memory(sf: SF, brain: Brain, deps: GraphDeps) -> LongTermMemory:
    store = InMemoryStore(index={"dims": 512, "embed": HashingEmbeddings(512), "fields": ["text"]})
    return LongTermMemory(
        store, ScriptedChatModel(brain=brain), sf, deps.settings, background=False
    )


@pytest.fixture
def mgraph(deps: GraphDeps, memory: LongTermMemory) -> SupportGraph:
    return build_graph(dataclasses.replace(deps, memory=memory), InMemorySaver(serde=serializer()))


def agent_prompts(brain: Brain) -> list[str]:
    return [str(msgs[0].content) for name, msgs in brain.calls if name == "agent"]


async def test_preference_from_the_first_ticket_reaches_the_second(
    mgraph: SupportGraph, brain: Brain, ticket: TicketFactory, memory: LongTermMemory
) -> None:
    brain.classification = classification(**ACCOUNT_ACTION)
    brain.agent_steps.append([reply("Noted: I will suggest Kreuzberg first from now on.")])
    brain.memories.append(
        TicketMemory(
            summary="The customer asked to prefer the Kreuzberg club.", preferences=[KREUZBERG]
        )
    )
    first = await send_message(mgraph, ticket(ANNA), "I always train at Kreuzberg, remember that.")
    assert first.outcome == Outcome.RESOLVED
    assert brain.called("TicketMemory") == 1

    brain.agent_steps.append([reply("Here are yoga classes at Kreuzberg.")])
    await send_message(mgraph, ticket(ANNA), "Find me a yoga class this week.")
    second_prompt = agent_prompts(brain)[-1]
    assert "Preference (preferred club): PulseFit Berlin Kreuzberg" in second_prompt
    assert "prefer the Kreuzberg club" in second_prompt

    # another customer sees nothing of it
    brain.agent_steps.append([reply("Here are yoga classes.")])
    await send_message(mgraph, ticket(BEN), "Find me a yoga class this week.")
    assert "Kreuzberg" not in agent_prompts(brain)[-1]
    assert not any("Kreuzberg" in line for line in await memory.recall(TENANT, BEN, "yoga"))


async def test_only_closing_turns_are_consolidated(
    mgraph: SupportGraph, brain: Brain, ticket: TicketFactory
) -> None:
    brain.classification = classification(**ACCOUNT_ACTION)
    brain.agent_steps.append([reply("Which class do you mean?", outcome="needs_info")])
    result = await send_message(mgraph, ticket(ANNA), "Cancel my class.")
    assert result.outcome == Outcome.NEEDS_INFO
    assert brain.called("TicketMemory") == 0


async def test_anonymous_conversations_are_not_remembered(
    mgraph: SupportGraph, brain: Brain, ticket: TicketFactory
) -> None:
    result = await send_message(mgraph, ticket(None), "What are your opening hours?")
    assert result.outcome in (Outcome.RESOLVED, Outcome.ESCALATED)
    assert brain.called("TicketMemory") == 0
