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
from support_agent.auth import require_private_jwt_secret
from support_agent.compat import use_selector_loop_policy
from support_agent.config import get_settings
from support_agent.graph.deps import GraphDeps
from support_agent.observability.logging import configure_logging
from support_agent.observability.tracing import flush_langfuse, langfuse_enabled

log = logging.getLogger(__name__)


def cache_stats(deps: GraphDeps) -> dict[str, tuple[int, int]]:
    """(hits, misses) of the in-process caches, read at scrape time."""
    out: dict[str, tuple[int, int]] = {}
    knowledge = deps.knowledge
    for name in ("embedding_cache", "result_cache"):
        cache = getattr(knowledge, name, None)
        if cache is not None:
            label = "query_embedding" if name == "embedding_cache" else "retrieval"
            out[label] = (cache.hits, cache.misses)
    if deps.answer_cache is not None:
        out["answer"] = (deps.answer_cache.hits, deps.answer_cache.misses)
    return out


@asynccontextmanager
async def production_services() -> AsyncIterator[AppServices]:
    from support_agent.db.session import get_engine, get_sessionmaker
    from support_agent.graph.workflow import build_graph, postgres_checkpointer
    from support_agent.memory import LongTermMemory, postgres_store

    settings = get_settings()
    require_private_jwt_secret(settings)  # before anything is loaded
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
        svc.metrics.add_cache_source(lambda: cache_stats(deps))
        try:
            yield svc
        finally:
            await memory.drain()  # finish consolidations of tickets closed just before shutdown
            if settings.memory_enabled:
                await store.stop_ttl_sweeper()
            flush_langfuse()
    await get_engine().dispose()


def create_app(services: AppServices | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is not None:
            app.state.services = services
            yield
            return
        configure_logging(settings.log_level, settings.log_format)
        async with production_services() as svc:
            app.state.services = svc
            log.info(
                "API ready: profile %s, tracing %s",
                settings.model_profile.value,
                "langfuse" if langfuse_enabled(settings) else "local only",
            )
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
