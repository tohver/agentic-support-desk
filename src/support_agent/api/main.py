"""FastAPI application.

    uv run uvicorn support_agent.api.main:app --reload       # http://localhost:8000/docs

The lifespan builds the long-lived objects once: models and retriever (`GraphDeps`), the
PostgreSQL checkpointer and memory store, long-term memory and the compiled graph. Tests pass
ready-made `AppServices` (fake models, rolled-back database) to `create_app`.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from support_agent.api.routes import router
from support_agent.api.service import AppServices
from support_agent.compat import use_selector_loop_policy
from support_agent.config import get_settings
from support_agent.observability.logging import configure_logging

log = logging.getLogger(__name__)


@asynccontextmanager
async def production_services() -> AsyncIterator[AppServices]:
    from support_agent.db.session import get_engine, get_sessionmaker
    from support_agent.graph.deps import GraphDeps
    from support_agent.graph.workflow import build_graph, postgres_checkpointer
    from support_agent.memory import LongTermMemory, postgres_store

    settings = get_settings()
    sf = get_sessionmaker()
    deps = GraphDeps.from_settings(settings, sf)
    async with (
        postgres_checkpointer(settings.psycopg_dsn) as saver,
        postgres_store(settings) as store,
    ):
        memory = LongTermMemory(store, deps.small, sf, settings)
        if settings.memory_enabled:
            deps = dataclasses.replace(deps, memory=memory)
            await store.start_ttl_sweeper()
        svc = AppServices(
            settings=settings,
            graph=build_graph(deps, saver),
            session_factory=sf,
            now=deps.now,
            memory=deps.memory,
        )
        try:
            yield svc
        finally:
            await memory.drain()  # finish consolidations of tickets closed just before shutdown
            if settings.memory_enabled:
                await store.stop_ttl_sweeper()
    await get_engine().dispose()


def create_app(services: AppServices | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is not None:
            app.state.services = services
            yield
            return
        configure_logging(settings.log_level)
        async with production_services() as svc:
            app.state.services = svc
            log.info("API ready: profile %s", settings.model_profile.value)
            yield

    app = FastAPI(
        title="PulseFit Agentic Support Desk",
        version="0.1.0",
        description="Customer-support agent API. Every call needs a bearer JWT issued by the "
        "channel adapter; the customer id comes only from the token.",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


use_selector_loop_policy()  # psycopg async on Windows (uvicorn creates its own loop)
app = create_app()
