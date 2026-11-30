"""Shared fixtures. Integration tests use the `support_test` database of the compose service."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from support_agent.compat import use_selector_loop_policy
from support_agent.config import PROJECT_ROOT
from support_agent.db.seed import load_seed
from support_agent.db.session import make_engine

use_selector_loop_policy()

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://support:support@localhost:5432/support_test"
)


def _db_available() -> bool:
    try:
        dsn = TEST_DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
        with psycopg.connect(dsn, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


DB_AVAILABLE = _db_available()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("REQUIRE_TEST_DB") and not DB_AVAILABLE:  # CI must not skip silently
        raise pytest.UsageError(f"REQUIRE_TEST_DB is set but {TEST_DATABASE_URL} is unreachable")
    skip = pytest.mark.skip(reason="PostgreSQL test database not reachable")
    for item in items:
        # integration, graph and API tests (real tool services, rolled-back transactions)
        if {"integration", "graph", "api"} & set(item.nodeid.replace("\\", "/").split("/")):
            item.add_marker(pytest.mark.integration)
            if not DB_AVAILABLE:
                item.add_marker(skip)


def alembic_config() -> Config:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", TEST_DATABASE_URL)
    return cfg


@pytest.fixture(scope="session")
def migrated_db() -> str:
    """Fresh schema for the test session: downgrade to base, upgrade to head."""
    cfg = alembic_config()
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return TEST_DATABASE_URL


@pytest.fixture(scope="session")
async def engine(migrated_db: str) -> AsyncIterator[AsyncEngine]:
    eng = make_engine(migrated_db)
    await load_seed(eng, reset_first=True)
    yield eng
    await eng.dispose()


@pytest.fixture
async def sf(engine: AsyncEngine) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Every test runs inside a transaction that is rolled back.

    Services open their own sessions and call `session.begin()`; with `join_transaction_mode=
    "create_savepoint"` those become savepoints inside the outer test transaction.
    """
    async with engine.connect() as conn:
        outer = await conn.begin()
        factory = async_sessionmaker(
            bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        try:
            yield factory
        finally:
            await outer.rollback()
