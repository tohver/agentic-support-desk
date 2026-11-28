"""Graph fixtures: fake models, stub knowledge search, real tool services on a rolled-back DB."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.config import Settings
from support_agent.graph.deps import GraphDeps, utcnow
from support_agent.graph.state import TicketInfo
from support_agent.graph.workflow import SupportGraph, build_graph, serializer
from tests.graph.fakes import Brain, ScriptedChatModel, StubKnowledge

TENANT = "pulsefit"
ANNA, BEN, CLARA, DAVID = "cus_0001", "cus_0002", "cus_0003", "cus_0004"


@pytest.fixture
def brain() -> Brain:
    return Brain()


@pytest.fixture
def knowledge() -> StubKnowledge:
    return StubKnowledge()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def deps(
    sf: async_sessionmaker[AsyncSession],
    brain: Brain,
    knowledge: StubKnowledge,
    settings: Settings,
) -> GraphDeps:
    model = ScriptedChatModel(brain=brain)
    return GraphDeps(
        settings=settings, small=model, large=model, knowledge=knowledge, session_factory=sf
    )


@pytest.fixture
def graph(deps: GraphDeps) -> SupportGraph:
    return build_graph(deps, InMemorySaver(serde=serializer()))


TicketFactory = Callable[..., TicketInfo]


@pytest.fixture
def ticket() -> TicketFactory:
    def make(customer_id: str | None = ANNA, **overrides: object) -> TicketInfo:
        data: dict[str, object] = {
            "ticket_id": f"tkt_g_{uuid.uuid4().hex[:10]}",
            "tenant_id": TENANT,
            "customer_id": customer_id,
            "created_at": utcnow(),
        }
        return TicketInfo.model_validate(data | overrides)

    return make
