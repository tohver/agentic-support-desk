"""API fixtures: the real FastAPI app with fake models, a stub knowledge search and the
rolled-back test database (no API key, no network)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import timedelta

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.api.main import create_app
from support_agent.api.service import AppServices
from support_agent.auth import issue_token
from support_agent.config import Settings
from support_agent.graph.deps import GraphDeps, utcnow
from support_agent.graph.workflow import build_graph, serializer
from tests.graph.fakes import Brain, ScriptedChatModel, StubKnowledge

TENANT = "pulsefit"
ANNA, BEN = "cus_0001", "cus_0002"


@pytest.fixture
def brain() -> Brain:
    return Brain()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, rate_limit_per_minute=1000)  # type: ignore[call-arg]


@pytest.fixture
def services(sf: async_sessionmaker[AsyncSession], brain: Brain, settings: Settings) -> AppServices:
    model = ScriptedChatModel(brain=brain)
    deps = GraphDeps(
        settings=settings, small=model, large=model, knowledge=StubKnowledge(), session_factory=sf
    )
    graph = build_graph(deps, InMemorySaver(serde=serializer()))
    return AppServices(settings=settings, graph=graph, session_factory=sf, now=utcnow)


@pytest.fixture
async def client(services: AppServices) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(services)
    app.state.services = services  # ASGITransport does not run the lifespan
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


Auth = Callable[..., dict[str, str]]


@pytest.fixture
def auth(settings: Settings) -> Auth:
    def make(
        customer: str = ANNA, *, tenant: str = TENANT, ttl: timedelta = timedelta(minutes=5)
    ) -> dict[str, str]:
        token = issue_token(customer, tenant, ttl=ttl, settings=settings)
        return {"Authorization": f"Bearer {token}"}

    return make
