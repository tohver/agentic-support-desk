"""Long-term memory: consolidation per ticket, dedup, newest preference wins, retention, isolation.

Uses the rolled-back test database for tickets, an in-memory LangGraph store with deterministic
hashing embeddings, and the scripted model for the extraction call. One test runs the real
`AsyncPostgresStore` (vector index, TTL).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.store.memory import InMemoryStore
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.config import EmbeddingProfile, Settings
from support_agent.db import models as m
from support_agent.memory import LongTermMemory, PreferenceKey, StatedPreference, TicketMemory
from support_agent.memory.consolidation import SameMemory
from support_agent.memory.store import (
    MEMORIES,
    PREFERENCES,
    MemoryIndexMismatchError,
    check_identity,
    postgres_store,
)
from support_agent.rag.embeddings import HashingEmbeddings
from tests.conftest import TEST_DATABASE_URL
from tests.graph.fakes import Brain, ScriptedChatModel
from tests.integration.conftest import ANNA, BEN, TENANT

SF = async_sessionmaker[AsyncSession]
T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
LOGIN = "The customer could not log in to the app; a password reset solved it."
FREEZE = "The customer asked how to freeze the membership for a month; the steps were explained."

TicketMaker = Callable[..., "object"]


def settings(**overrides: object) -> Settings:
    base: dict[str, object] = {"embedding_profile": EmbeddingProfile.FAKE}
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[call-arg]


@pytest.fixture
def brain() -> Brain:
    return Brain()


@pytest.fixture
def memory(sf: SF, brain: Brain) -> LongTermMemory:
    store = InMemoryStore(index={"dims": 512, "embed": HashingEmbeddings(512), "fields": ["text"]})
    return LongTermMemory(store, ScriptedChatModel(brain=brain), sf, settings(), background=False)


async def add_ticket(
    sf: SF,
    customer: str | None = ANNA,
    *,
    status: m.TicketStatus = m.TicketStatus.RESOLVED,
    at: datetime = T0,
    lines: tuple[str, ...] = ("I can't log in.", "Please reset your password."),
) -> str:
    ticket_id = f"tkt_mem_{uuid.uuid4().hex[:8]}"
    async with sf() as session, session.begin():
        session.add(
            m.Ticket(
                id=ticket_id,
                tenant_id=TENANT,
                customer_id=customer,
                channel="chat",
                subject="test",
                status=status,
                created_at=at,
            )
        )
        await session.flush()
        for i, text in enumerate(lines):
            session.add(
                m.TicketMessage(
                    ticket_id=ticket_id,
                    role=m.MessageRole.CUSTOMER if i % 2 == 0 else m.MessageRole.AGENT,
                    content=text,
                    channel_message_id=f"m{i}",
                    created_at=at + timedelta(minutes=i),
                )
            )
    return ticket_id


async def add_message(sf: SF, ticket_id: str, text: str) -> None:
    async with sf() as session, session.begin():
        session.add(
            m.TicketMessage(
                ticket_id=ticket_id,
                role=m.MessageRole.CUSTOMER,
                content=text,
                channel_message_id=f"extra_{uuid.uuid4().hex[:6]}",
                created_at=T0 + timedelta(hours=1),
            )
        )


def summaries(memory: LongTermMemory, customer: str = ANNA) -> list[dict[str, object]]:
    items = memory.store.search(memory.ns(TENANT, customer, MEMORIES), limit=50)
    return [i.value for i in items]


def preferences(memory: LongTermMemory, customer: str = ANNA) -> dict[str, object]:
    items = memory.store.search(memory.ns(TENANT, customer, PREFERENCES), limit=50)
    return {i.key: i.value["value"] for i in items}


def club(value: str | None) -> StatedPreference:
    return StatedPreference(key=PreferenceKey.PREFERRED_CLUB, value=value)


# ------------------------------------------------------------------------------ consolidation


async def test_closed_ticket_leaves_one_summary_and_its_preferences(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    ticket = await add_ticket(sf)
    brain.memories.append(TicketMemory(summary=LOGIN, preferences=[club("PulseFit Kreuzberg")]))
    result = await memory.consolidate(ticket)
    assert result.action == "written"
    assert result.preferences == {"preferred_club": "PulseFit Kreuzberg"}
    assert [s["text"] for s in summaries(memory)] == [LOGIN]
    assert preferences(memory) == {"preferred_club": "PulseFit Kreuzberg"}

    recalled = await memory.recall(TENANT, ANNA, "login problem")
    assert recalled[0].startswith("Preference (preferred club): PulseFit Kreuzberg")
    assert any(LOGIN in line for line in recalled)

    # same transcript again: no model call, nothing duplicated
    again = await memory.consolidate(ticket)
    assert again.action == "unchanged"
    assert brain.called("TicketMemory") == 1
    assert len(summaries(memory)) == 1


async def test_changed_transcript_replaces_the_tickets_summary(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    ticket = await add_ticket(sf)
    brain.memories.append(TicketMemory(summary=LOGIN))
    await memory.consolidate(ticket)
    await add_message(sf, ticket, "And how do I freeze my membership?")
    brain.memories.append(TicketMemory(summary=FREEZE))
    assert (await memory.consolidate(ticket)).action == "written"
    assert [s["text"] for s in summaries(memory)] == [FREEZE]


async def test_similar_summaries_of_two_tickets_become_one_memory(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    first = await add_ticket(sf, at=T0)
    second = await add_ticket(sf, at=T0 + timedelta(days=30))
    other = await add_ticket(sf, at=T0 + timedelta(days=40))
    brain.memories.extend(
        [TicketMemory(summary=LOGIN), TicketMemory(summary=LOGIN), TicketMemory(summary=FREEZE)]
    )
    brain.same.append(SameMemory(duplicates=[1]))  # the small model confirms the repeat
    await memory.consolidate(first)
    merged = await memory.consolidate(second)
    await memory.consolidate(other)
    assert merged.memory_key == second  # the newest ticket keeps the memory
    assert merged.merged == [first]
    stored = {str(s["ticket_id"]): s for s in summaries(memory)}
    assert set(stored) == {second, other}
    assert stored[second]["tickets"] == sorted([first, second])


async def test_similar_but_unconfirmed_summaries_stay_separate(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    yoga_kreuzberg = "The customer booked Yoga Flow at Kreuzberg for Saturday morning."
    yoga_mitte = "The customer booked Yoga Flow at Mitte for Saturday morning."
    first = await add_ticket(sf, at=T0)
    second = await add_ticket(sf, at=T0 + timedelta(days=7))
    brain.memories.extend([TicketMemory(summary=yoga_kreuzberg), TicketMemory(summary=yoga_mitte)])
    await memory.consolidate(first)
    result = await memory.consolidate(second)  # a candidate, but the model says "different"
    assert brain.called("SameMemory") == 1
    assert result.merged == []
    assert len(summaries(memory)) == 2


async def test_failed_dedup_check_merges_nothing(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    first = await add_ticket(sf, at=T0)
    second = await add_ticket(sf, at=T0 + timedelta(days=7))
    brain.memories.extend([TicketMemory(summary=LOGIN), TicketMemory(summary=LOGIN)])
    brain.same.append(RuntimeError("model down"))
    await memory.consolidate(first)
    assert (await memory.consolidate(second)).merged == []
    assert len(summaries(memory)) == 2


async def test_older_ticket_consolidated_later_does_not_override_a_newer_preference(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    old = await add_ticket(sf, at=T0)
    new = await add_ticket(sf, at=T0 + timedelta(days=10), lines=("I moved to Mitte.", "Noted."))
    brain.memories.extend(
        [
            TicketMemory(summary=FREEZE, preferences=[club("PulseFit Berlin Mitte")]),
            TicketMemory(summary=LOGIN, preferences=[club("PulseFit Kreuzberg")]),
        ]
    )
    await memory.consolidate(new)
    late = await memory.consolidate(old)  # e.g. picked up by the idle sweep
    assert late.ignored_preferences == ["preferred_club"]
    assert preferences(memory) == {"preferred_club": "PulseFit Berlin Mitte"}


async def test_withdrawn_preference_is_removed(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    first = await add_ticket(sf, at=T0)
    second = await add_ticket(sf, at=T0 + timedelta(days=5), lines=("Any club is fine now.",))
    brain.memories.extend(
        [
            TicketMemory(summary=LOGIN, preferences=[club("PulseFit Kreuzberg")]),
            TicketMemory(summary=FREEZE, preferences=[club(None)]),
        ]
    )
    await memory.consolidate(first)
    result = await memory.consolidate(second)
    assert result.preferences == {"preferred_club": None}
    assert preferences(memory) == {}


async def test_open_ticket_waits_until_it_is_idle(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    ticket = await add_ticket(sf, status=m.TicketStatus.AWAITING_CUSTOMER)
    assert (await memory.consolidate(ticket)).action == "still_open"
    assert brain.called("TicketMemory") == 0
    results = await memory.consolidate_idle(datetime.now(UTC) + timedelta(days=2))
    assert ticket in {r.ticket_id for r in results if r.action == "written"}


async def test_anonymous_ticket_is_not_remembered(sf: SF, memory: LongTermMemory) -> None:
    ticket = await add_ticket(sf, customer=None)
    assert (await memory.consolidate(ticket)).action == "anonymous"


async def test_memories_are_isolated_per_customer(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    brain.memories.append(TicketMemory(summary=LOGIN, preferences=[club("PulseFit Kreuzberg")]))
    await memory.consolidate(await add_ticket(sf, customer=ANNA))
    assert await memory.recall(TENANT, BEN, "login") == []


async def test_personal_data_is_masked_before_and_after_the_model(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    ticket = await add_ticket(sf, lines=("Write to anna.k@example.com or call +49 170 1234567",))
    brain.memories.append(TicketMemory(summary="Contact anna.k@example.com about the login."))
    await memory.consolidate(ticket)
    _, prompt = brain.calls[-1]
    sent = str(prompt[-1].content)
    assert "anna.k@example.com" not in sent
    assert "[EMAIL]" in sent
    assert "[PHONE]" in sent
    assert summaries(memory)[0]["text"] == "Contact [EMAIL] about the login."


async def test_forget_deletes_everything_about_a_customer(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    brain.memories.append(TicketMemory(summary=LOGIN, preferences=[club("PulseFit Kreuzberg")]))
    await memory.consolidate(await add_ticket(sf))
    assert await memory.forget(TENANT, ANNA) == 3  # summary, preference, ticket index
    assert await memory.recall(TENANT, ANNA, "login") == []


async def test_failed_extraction_does_not_raise_in_the_graph_hook(
    sf: SF, memory: LongTermMemory, brain: Brain
) -> None:
    ticket = await add_ticket(sf)
    brain.memories.append(RuntimeError("model down"))
    await memory.after_turn(ticket)  # logged, not raised
    assert summaries(memory) == []


# ------------------------------------------------------------------------------ PostgreSQL store


async def test_postgres_store_indexes_vectors_and_sets_retention() -> None:
    cfg = settings(database_url=TEST_DATABASE_URL, memory_summary_ttl_days=30)
    async with postgres_store(cfg) as store:
        prefix = ("test", uuid.uuid4().hex[:8])
        memory = LongTermMemory(store, ScriptedChatModel(brain=Brain()), None, cfg, prefix=prefix)  # type: ignore[arg-type]
        ns = memory.ns(TENANT, ANNA, MEMORIES)
        await store.aput(ns, "t1", {"text": LOGIN}, index=["text"], ttl=memory._ttl(30))
        await store.aput(ns, "t2", {"text": FREEZE}, index=["text"], ttl=memory._ttl(30))
        hits = await store.asearch(ns, query="password reset login", limit=2)
        assert hits[0].key == "t1"
        assert hits[0].score is not None
        assert hits[0].score > hits[1].score  # type: ignore[operator]
        async with store.conn.cursor() as cur:
            await cur.execute(
                "select count(*) as n from store where prefix like %s and expires_at is not null",
                (".".join(prefix) + "%",),
            )
            row = await cur.fetchone()
        assert row is not None
        assert row["n"] == 2  # type: ignore[call-overload]
        assert await memory.forget(TENANT, ANNA) == 2


async def test_store_refuses_another_embedding_model() -> None:
    store = InMemoryStore()
    await check_identity(store, "local:model-a:512")
    await check_identity(store, "local:model-a:512")  # same model: fine
    with pytest.raises(MemoryIndexMismatchError, match="model-a"):
        await check_identity(store, "openai:text-embedding-3-small:512")
