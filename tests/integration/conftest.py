"""Per-test transactional isolation: every test runs inside a transaction that is rolled back.

Services open their own sessions and call `session.begin()`; with `join_transaction_mode=
"create_savepoint"` those become savepoints inside the outer test transaction.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.tools.services import CustomerServices, utcnow

TENANT = "pulsefit"
ANNA, BEN, CLARA, DAVID, ELIF, FINN, GRETA, HAMID, INES, JAN = (
    f"cus_{i:04d}" for i in range(1, 11)
)


@pytest.fixture
async def sf(engine: AsyncEngine) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    async with engine.connect() as conn:
        outer = await conn.begin()
        factory = async_sessionmaker(
            bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint"
        )
        try:
            yield factory
        finally:
            await outer.rollback()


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
