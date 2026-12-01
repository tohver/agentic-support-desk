"""Migrations, idempotent seeding and a query against every table."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine

from support_agent.db import models as m
from support_agent.db.seed import load_seed, table_counts

EXPECTED_MIN = {
    "tenants": 1,
    "plans": 3,
    "clubs": 5,
    "customers": 50,
    "subscriptions": 50,
    "bookable_items": 300,
    "bookings": 100,
    "payments": 100,
    "refund_requests": 1,
    "tickets": 40,
    "ticket_messages": 80,
    "ticket_metadata": 40,
    "documents": 80,
}


async def test_every_table_is_populated(engine: AsyncEngine) -> None:
    counts = await table_counts(engine)
    for table, minimum in EXPECTED_MIN.items():
        assert counts[table] >= minimum, table


async def test_seed_twice_creates_no_duplicates(engine: AsyncEngine) -> None:
    before = await table_counts(engine)
    await load_seed(engine)
    assert await table_counts(engine) == before


async def test_kb_has_at_least_ten_categories(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        n = await conn.scalar(select(func.count(func.distinct(m.Document.category))))
    assert n is not None
    assert n >= 10


async def test_customers_cover_all_statuses(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        rows = (await conn.execute(select(m.Customer.status).distinct())).scalars().all()
    assert set(rows) == set(m.CustomerStatus)


async def test_timestamps_are_shifted_to_now(engine: AsyncEngine) -> None:
    now = datetime.now(UTC)
    async with engine.connect() as conn:
        upcoming = await conn.scalar(
            select(func.count())
            .select_from(m.Booking)
            .join(m.BookableItem)
            .where(m.Booking.status == m.BookingStatus.BOOKED, m.BookableItem.starts_at > now)
        )
    assert upcoming is not None
    assert upcoming > 10


async def test_classes_start_at_their_local_clock_time(engine: AsyncEngine) -> None:
    berlin = ZoneInfo("Europe/Berlin")
    async with engine.connect() as conn:
        starts = (await conn.execute(select(m.BookableItem.starts_at))).scalars().all()
    assert {s.astimezone(berlin).hour for s in starts} <= {7, 12, 16, 18, 19}


async def test_message_ingestion_is_idempotent(engine: AsyncEngine) -> None:
    from sqlalchemy.dialects.postgresql import insert

    async with engine.begin() as conn:
        stmt = (
            insert(m.TicketMessage)
            .values(ticket_id="tkt_h001", role="customer", content="dup", channel_message_id="m1")
            .on_conflict_do_nothing(index_elements=["ticket_id", "channel_message_id"])
        )
        inserted = (await conn.execute(stmt.returning(m.TicketMessage.id))).all()
    assert inserted == []


async def test_vector_and_fts_indexes_exist(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "select indexname, indexdef from pg_indexes "
                    "where schemaname='kb' and tablename='chunks'"
                )
            )
        ).all()
    defs = {name: d for name, d in rows}
    assert "hnsw" in defs["ix_chunks_embedding_hnsw"]
    assert "halfvec_cosine_ops" in defs["ix_chunks_embedding_hnsw"]
    assert "gin" in defs["ix_chunks_tsv"]


@pytest.mark.parametrize("table", ["app.customers", "kb.documents", "app.action_log"])
async def test_tables_are_queryable(engine: AsyncEngine, table: str) -> None:
    async with engine.connect() as conn:
        assert await conn.scalar(text(f"select count(*) from {table}")) is not None
