"""Helpers for integration tests (the rolled-back `sf` fixture lives in `tests/conftest.py`)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.tools.services import CustomerServices, utcnow

TENANT = "pulsefit"
ANNA, BEN, CLARA, DAVID, ELIF, FINN, GRETA, HAMID, INES, JAN = (
    f"cus_{i:04d}" for i in range(1, 11)
)


ServicesFactory = Callable[..., CustomerServices]


@pytest.fixture
def svc(sf: async_sessionmaker[AsyncSession]) -> ServicesFactory:
    def make(
        customer_id: str, *, now: Callable[[], datetime] = utcnow, ticket: str = "tkt_test"
    ) -> CustomerServices:
        return CustomerServices(sf, TENANT, customer_id, ticket_id=ticket, now=now)

    return make


async def scalar[T](sf: async_sessionmaker[AsyncSession], stmt: object) -> T:
    async with sf() as session:
        return await session.scalar(stmt)  # type: ignore[call-overload,no-any-return]


async def upcoming_bookings(sf: async_sessionmaker[AsyncSession], customer: str) -> list[str]:
    async with sf() as session:
        rows = await session.scalars(
            select(m.Booking.id)
            .join(m.BookableItem)
            .where(
                m.Booking.customer_id == customer,
                m.Booking.status == m.BookingStatus.BOOKED,
                m.BookableItem.starts_at > utcnow(),
            )
        )
        return list(rows)


async def find_item(
    sf: async_sessionmaker[AsyncSession],
    *,
    kind: str = "class",
    max_tier: int | None = None,
    tier: int | None = None,
    after: timedelta = timedelta(hours=13),
    before: timedelta = timedelta(days=13),
    free: bool = True,
    exclude_customer: str | None = None,
) -> m.BookableItem:
    now = utcnow()
    stmt = select(m.BookableItem).where(
        m.BookableItem.kind == kind,
        m.BookableItem.starts_at > now + after,
        m.BookableItem.starts_at < now + before,
    )
    if max_tier is not None:
        stmt = stmt.where(m.BookableItem.min_plan_tier <= max_tier)
    if tier is not None:
        stmt = stmt.where(m.BookableItem.min_plan_tier == tier)
    if free:
        stmt = stmt.where(m.BookableItem.booked_count < m.BookableItem.capacity)
    if exclude_customer:
        booked = select(m.Booking.item_id).where(m.Booking.customer_id == exclude_customer)
        stmt = stmt.where(m.BookableItem.id.not_in(booked))
    async with sf() as session:
        item = await session.scalar(stmt.order_by(m.BookableItem.starts_at).limit(1))
    assert item is not None, "no matching item in seed data"
    return item
