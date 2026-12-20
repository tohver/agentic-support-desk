"""Business rules, idempotency and isolation of the customer services (real PostgreSQL)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.db import models as m
from support_agent.tools.envelope import ErrorCode
from support_agent.tools.services import CustomerServices, utcnow
from tests.integration.conftest import (
    ANNA,
    BEN,
    CLARA,
    DAVID,
    ELIF,
    FINN,
    GRETA,
    HAMID,
    INES,
    JAN,
    ServicesFactory,
    find_item,
    upcoming_bookings,
)

SF = async_sessionmaker[AsyncSession]


async def count(sf: SF, stmt: Any) -> int:
    async with sf() as session:
        return int(await session.scalar(stmt) or 0)


async def subscription(sf: SF, customer: str) -> m.Subscription:
    async with sf() as session:
        sub = await session.scalar(
            select(m.Subscription).where(m.Subscription.customer_id == customer)
        )
    assert sub is not None
    return sub


def at(moment: datetime) -> Any:
    return lambda: moment


# ------------------------------------------------------------------------------ reads


async def test_profile_reports_plan_and_quota(svc: ServicesFactory) -> None:
    r = await svc(ANNA).get_profile()
    assert r.ok
    assert r.data["plan"] == "Premium"
    assert r.data["class_quota"] == "unlimited"
    assert "email" not in r.data  # data minimisation


async def test_profile_of_blocked_customer_shows_reason(svc: ServicesFactory) -> None:
    r = await svc(DAVID).get_profile()
    assert r.data["account_status"] == "blocked"
    assert "QR" in r.data["status_reason"]


async def test_open_balance_for_past_due_customer(svc: ServicesFactory) -> None:
    r = await svc(INES).get_profile()
    assert Decimal(r.data["open_balance"]) > 0


async def test_search_marks_classes_outside_plan(svc: ServicesFactory) -> None:
    r = await svc(BEN).search_classes(title="Reformer")
    assert r.ok
    assert r.data["classes"]
    assert all(not c["included_in_plan"] for c in r.data["classes"])


async def test_search_filters_by_club_name(svc: ServicesFactory) -> None:
    r = await svc(BEN).search_classes(club="kreuzberg", limit=25)
    assert r.ok
    assert r.data["classes"]
    assert {c["club"] for c in r.data["classes"]} == {"PulseFit Berlin Kreuzberg"}


# ------------------------------------------------------------------------------ booking rules


async def test_book_class_success_counts_quota(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN)
    before = (await subscription(sf, BEN)).classes_used_this_period
    r = await svc(BEN).book_class(item.id, idempotency_key="k-book-1")
    assert r.ok, r
    assert (await subscription(sf, BEN)).classes_used_this_period == before + 1
    assert r.data["booking_id"] in await upcoming_bookings(sf, BEN)


async def test_quota_exhausted(svc: ServicesFactory, sf: SF) -> None:
    # Ben (Basic, 8 classes) has used 7
    first = await find_item(sf, max_tier=1, exclude_customer=BEN)
    assert (await svc(BEN).book_class(first.id, idempotency_key="q1")).ok
    second = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=2))
    r = await svc(BEN).book_class(second.id, idempotency_key="q2")
    assert r.error == ErrorCode.LIMIT_REACHED
    assert "quota" in r.message


async def test_plan_tier_required(svc: ServicesFactory, sf: SF) -> None:
    reformer = await find_item(sf, tier=3)
    r = await svc(BEN).book_class(reformer.id, idempotency_key="t1")
    assert r.error == ErrorCode.NOT_ALLOWED
    assert r.data["required_plan"] == "Premium"


async def test_booking_horizon(svc: ServicesFactory, sf: SF) -> None:
    # The clock is set from the class: the seed ends 14 days ahead, so in the evening no class
    # lies beyond the horizon in real time.
    item = await find_item(sf, max_tier=1, exclude_customer=ANNA)
    early = at(item.starts_at - timedelta(days=14, minutes=1))
    r = await svc(ANNA, now=early).book_class(item.id, idempotency_key="h1")
    assert r.error == ErrorCode.NOT_ALLOWED
    assert "14 days" in r.message


async def test_cannot_book_started_class(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1)
    r = await svc(ANNA, now=at(item.starts_at + timedelta(minutes=1))).book_class(
        item.id, idempotency_key="s1"
    )
    assert r.error == ErrorCode.TOO_LATE


async def test_full_class(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=ANNA)
    async with sf() as session, session.begin():
        await session.execute(
            update(m.BookableItem)
            .where(m.BookableItem.id == item.id)
            .values(booked_count=item.capacity)
        )
    r = await svc(ANNA).book_class(item.id, idempotency_key="f1")
    assert r.error == ErrorCode.LIMIT_REACHED
    assert "full" in r.message


async def test_duplicate_booking(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=FINN)
    assert (await svc(FINN).book_class(item.id, idempotency_key="d1")).ok
    r = await svc(FINN).book_class(item.id, idempotency_key="d2")  # new key, same class
    assert r.error == ErrorCode.CONFLICT


async def test_max_active_bookings(svc: ServicesFactory, sf: SF) -> None:
    active = len(await upcoming_bookings(sf, ANNA))
    results = []
    for i in range(7 - active):
        item = await find_item(sf, max_tier=3, exclude_customer=ANNA, after=timedelta(hours=13 + i))
        results.append(await svc(ANNA).book_class(item.id, idempotency_key=f"max{i}"))
    assert results[-1].error == ErrorCode.LIMIT_REACHED
    assert len(await upcoming_bookings(sf, ANNA)) == 6


async def test_account_states_block_booking(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1)
    for customer, status in [
        (CLARA, "blocked"),
        (DAVID, "blocked"),
        (ELIF, "paused"),
        (HAMID, "cancelled"),
        (INES, "past_due"),
    ]:
        r = await svc(customer).book_class(item.id, idempotency_key=f"acc-{customer}")
        assert r.error == ErrorCode.ACCOUNT_STATE, customer
        assert r.data["status"] == status, customer


async def test_paid_personal_training_creates_payment(svc: ServicesFactory, sf: SF) -> None:
    pt = await find_item(sf, kind="personal_training", after=timedelta(days=2))
    r = await svc(BEN).book_class(pt.id, idempotency_key="pt1")
    assert r.ok
    assert r.data["charged"] == "49.00"


# ------------------------------------------------------------------------------ cancellation


async def _book(
    svc: ServicesFactory, sf: SF, customer: str, item: m.BookableItem, now: datetime
) -> str:
    r = await svc(customer, now=at(now)).book_class(item.id, idempotency_key=f"b-{item.id}")
    assert r.ok, r
    return str(r.data["booking_id"])


async def test_cancel_in_time_is_free_and_returns_quota(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    used = (await subscription(sf, BEN)).classes_used_this_period
    r = await svc(BEN).cancel_booking(booking, idempotency_key="c1")
    assert r.ok
    assert r.data["late"] is False
    assert (await subscription(sf, BEN)).classes_used_this_period == used - 1


async def test_late_cancel_charges_fee_and_keeps_quota(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    used = (await subscription(sf, BEN)).classes_used_this_period
    late_now = item.starts_at - timedelta(hours=11)
    r = await svc(BEN, now=at(late_now)).cancel_booking(booking, idempotency_key="c2")
    assert r.ok
    assert r.data["late"] is True
    assert r.data["fee"] == "5.00"
    assert (await subscription(sf, BEN)).classes_used_this_period == used
    fees = await count(
        sf,
        select(func.count())
        .select_from(m.Payment)
        .where(m.Payment.customer_id == BEN, m.Payment.kind == "fee"),
    )
    assert fees >= 1


async def test_window_boundary_is_exactly_twelve_hours(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    r = await svc(BEN, now=at(item.starts_at - timedelta(hours=12))).cancel_booking(
        booking, idempotency_key="c3"
    )
    assert r.data["late"] is False


async def test_late_sauna_cancellation_is_free(svc: ServicesFactory, sf: SF) -> None:
    sauna = await find_item(sf, kind="sauna", after=timedelta(days=1))
    booking = await _book(svc, sf, ANNA, sauna, utcnow())
    r = await svc(ANNA, now=at(sauna.starts_at - timedelta(hours=2))).cancel_booking(
        booking, idempotency_key="c4"
    )
    assert r.ok
    assert r.data.get("fee") is None
    assert "free" in r.message


async def test_late_personal_training_is_charged_in_full(svc: ServicesFactory, sf: SF) -> None:
    pt = await find_item(sf, kind="personal_training", after=timedelta(days=2))
    booking = await _book(svc, sf, BEN, pt, utcnow())
    r = await svc(BEN, now=at(pt.starts_at - timedelta(hours=20))).cancel_booking(
        booking, idempotency_key="c5"
    )
    assert "charged in full" in r.message


async def test_timely_personal_training_cancellation_refunds_payment(
    svc: ServicesFactory, sf: SF
) -> None:
    pt = await find_item(sf, kind="personal_training", after=timedelta(days=2))
    booking = await _book(svc, sf, BEN, pt, utcnow())
    assert (await svc(BEN).cancel_booking(booking, idempotency_key="c6")).ok
    status = await count(
        sf,
        select(func.count())
        .select_from(m.Payment)
        .where(
            m.Payment.description.contains(booking), m.Payment.status == m.PaymentStatus.REFUNDED
        ),
    )
    assert status == 1


async def test_cannot_cancel_after_start(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    r = await svc(BEN, now=at(item.starts_at + timedelta(minutes=5))).cancel_booking(
        booking, idempotency_key="c7"
    )
    assert r.error == ErrorCode.TOO_LATE


async def test_cancel_twice_conflicts(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    assert (await svc(BEN).cancel_booking(booking, idempotency_key="c8")).ok
    r = await svc(BEN).cancel_booking(booking, idempotency_key="c9")
    assert r.error == ErrorCode.CONFLICT


# ------------------------------------------------------------------------------ idempotency


async def test_same_key_twice_has_one_effect(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    booking = await _book(svc, sf, BEN, item, utcnow())
    late = at(item.starts_at - timedelta(hours=1))
    first = await svc(BEN, now=late).cancel_booking(booking, idempotency_key="same-key")
    second = await svc(BEN, now=late).cancel_booking(booking, idempotency_key="same-key")
    assert first.ok
    assert second.ok
    assert second.replayed
    assert second.message == first.message
    fees = await count(
        sf,
        select(func.count())
        .select_from(m.Payment)
        .where(
            m.Payment.description == f"Late cancellation fee: {item.title}",
            m.Payment.customer_id == BEN,
        ),
    )
    assert fees == 1
    logged = await count(
        sf,
        select(func.count())
        .select_from(m.ActionLog)
        .where(m.ActionLog.idempotency_key == "same-key"),
    )
    assert logged == 1


async def test_action_log_records_before_and_after(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    await _book(svc, sf, BEN, item, utcnow())
    async with sf() as session:
        entry = await session.scalar(
            select(m.ActionLog).where(m.ActionLog.idempotency_key == f"b-{item.id}")
        )
    assert entry is not None
    assert entry.tool == "book_class"
    assert entry.ticket_id == "tkt_test"
    assert entry.before is not None
    assert entry.after is not None
    assert entry.after["classes_used"] == entry.before["classes_used"] + 1


async def test_rejected_write_changes_nothing_and_is_not_logged(
    svc: ServicesFactory, sf: SF
) -> None:
    reformer = await find_item(sf, tier=3)
    r = await svc(BEN).book_class(reformer.id, idempotency_key="rejected")
    assert not r.ok
    logged = await count(
        sf,
        select(func.count())
        .select_from(m.ActionLog)
        .where(m.ActionLog.idempotency_key == "rejected"),
    )
    assert logged == 0


# ------------------------------------------------------------------------------ isolation


async def test_cannot_cancel_another_customers_booking(svc: ServicesFactory, sf: SF) -> None:
    anna_booking = (await upcoming_bookings(sf, ANNA))[0]
    r = await svc(BEN).cancel_booking(anna_booking, idempotency_key="iso1")
    assert r.error == ErrorCode.NOT_FOUND
    assert anna_booking in await upcoming_bookings(sf, ANNA)


async def test_cannot_refund_another_customers_payment(svc: ServicesFactory, sf: SF) -> None:
    async with sf() as session:
        finn_payment = await session.scalar(
            select(m.Payment.id).where(m.Payment.customer_id == FINN)
        )
    r = await svc(ANNA).request_refund(str(finn_payment), "mine", idempotency_key="iso2")
    assert r.error == ErrorCode.NOT_FOUND


async def test_lists_only_own_records(svc: ServicesFactory, sf: SF) -> None:
    bookings = (await svc(ANNA).list_bookings(include_past=True)).data["bookings"]
    payments = (await svc(ANNA).list_payments()).data["payments"]
    async with sf() as session:
        owners = set(
            await session.scalars(
                select(m.Booking.customer_id).where(
                    m.Booking.id.in_([b["booking_id"] for b in bookings])
                )
            )
        )
        pay_owners = set(
            await session.scalars(
                select(m.Payment.customer_id).where(
                    m.Payment.id.in_([p["payment_id"] for p in payments])
                )
            )
        )
    assert owners == {ANNA}
    assert pay_owners == {ANNA}


async def test_idempotency_key_of_other_customer_is_not_replayed(
    svc: ServicesFactory, sf: SF
) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    await _book(svc, sf, BEN, item, utcnow())
    r = await svc(ANNA).book_class(item.id, idempotency_key=f"b-{item.id}")
    assert r.error == ErrorCode.CONFLICT
    assert "booking_id" not in r.data


# ------------------------------------------------------------------------------ freeze & cancel


async def test_freeze_minimum_days(svc: ServicesFactory) -> None:
    r = await svc(BEN).freeze_membership(date.today(), 6, idempotency_key="fz1")
    assert r.error == ErrorCode.INVALID_ARGUMENT


async def test_freeze_allowance(svc: ServicesFactory, sf: SF) -> None:
    sub = await subscription(sf, BEN)
    left = 30 - sub.freeze_days_used_this_year
    r = await svc(BEN).freeze_membership(utcnow().date(), left + 1, idempotency_key="fz2")
    assert r.error == ErrorCode.LIMIT_REACHED
    assert r.data["freeze_days_left"] == left


async def test_freeze_today_pauses_and_cancels_bookings(svc: ServicesFactory, sf: SF) -> None:
    upcoming = await upcoming_bookings(sf, FINN)
    r = await svc(FINN).freeze_membership(utcnow().date(), 14, idempotency_key="fz3")
    assert r.ok, r
    assert r.data["freeze_fee_total"] == "4.00"
    profile = await svc(FINN).get_profile()
    assert profile.data["account_status"] == "paused"
    in_window = set(r.data["cancelled_bookings"])
    assert in_window <= set(upcoming)
    assert not (in_window & set(await upcoming_bookings(sf, FINN)))


async def test_scheduled_freeze_activates_later(svc: ServicesFactory, sf: SF) -> None:
    start = utcnow().date() + timedelta(days=5)
    assert (await svc(BEN).freeze_membership(start, 7, idempotency_key="fz4")).ok
    assert (await svc(BEN).get_profile()).data["account_status"] == "active"
    later = at(datetime.combine(start + timedelta(days=1), datetime.min.time(), UTC))
    assert (await svc(BEN, now=later).get_profile()).data["account_status"] == "paused"
    after = at(datetime.combine(start + timedelta(days=8), datetime.min.time(), UTC))
    assert (await svc(BEN, now=after).get_profile()).data["account_status"] == "active"


async def test_freeze_twice_conflicts(svc: ServicesFactory) -> None:
    assert (await svc(BEN).freeze_membership(utcnow().date(), 7, idempotency_key="fz5")).ok
    r = await svc(BEN).freeze_membership(utcnow().date(), 7, idempotency_key="fz6")
    assert r.error == ErrorCode.CONFLICT


async def test_frozen_member_reactivates_after_freeze(svc: ServicesFactory, sf: SF) -> None:
    sub = await subscription(sf, ELIF)
    assert sub.frozen_until is not None
    r = await svc(ELIF, now=at(sub.frozen_until + timedelta(hours=1))).get_profile()
    assert r.data["account_status"] == "active"


async def test_cancel_membership_respects_notice(svc: ServicesFactory) -> None:
    r = await svc(ANNA).cancel_membership(idempotency_key="cm1")
    assert r.ok
    effective = date.fromisoformat(r.data["effective_date"])
    assert effective >= utcnow().date() + timedelta(days=30)
    again = await svc(ANNA).cancel_membership(idempotency_key="cm2")
    assert again.error == ErrorCode.CONFLICT


# ------------------------------------------------------------------------------ previews


async def test_preview_of_a_booking(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    text = await svc(BEN).preview("book_class", {"item_id": item.id})
    local = item.starts_at.astimezone(ZoneInfo("Europe/Berlin"))
    assert text is not None
    assert text.startswith(f"Book {item.title} at ")
    assert f"{local:%a %d %b %H:%M}" in text
    assert text.endswith("(no extra charge)")


async def test_preview_names_the_price(svc: ServicesFactory, sf: SF) -> None:
    item = await find_item(sf, kind="personal_training")
    text = await svc(ANNA).preview("book_class", {"item_id": item.id})
    assert item.price
    assert text is not None
    assert f"({item.price:.2f} EUR)" in text


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("class", "a late-cancellation fee of 5.00 EUR applies"),
        ("sauna", "free of charge"),
        ("personal_training", "the session is charged in full"),
    ],
)
async def test_preview_of_a_late_cancellation(
    svc: ServicesFactory, sf: SF, kind: str, expected: str
) -> None:
    item = await find_item(sf, kind=kind, exclude_customer=ANNA, after=timedelta(days=2))
    booking = await _book(svc, sf, ANNA, item, utcnow())
    args = {"booking_id": booking}
    early = await svc(ANNA).preview("cancel_booking", args)
    late = await svc(ANNA, now=at(item.starts_at - timedelta(hours=1))).preview(
        "cancel_booking", args
    )
    assert early is not None
    assert late is not None
    assert "free of charge" in early
    assert expected in late


async def test_preview_matches_what_happens(svc: ServicesFactory) -> None:
    start = utcnow().date() + timedelta(days=5)
    text = await svc(BEN).preview("freeze_membership", {"start_date": str(start), "days": 14})
    done = await svc(BEN).freeze_membership(start, 14, idempotency_key="pv1")
    assert text is not None
    assert f"{date.fromisoformat(done.data['freeze_end']):%d %b %Y}" in text
    assert f"{done.data['freeze_fee_total']} EUR" in text
    text = await svc(ANNA).preview("cancel_membership", {})
    done = await svc(ANNA).cancel_membership(idempotency_key="pv2")
    assert text is not None
    assert f"{date.fromisoformat(done.data['effective_date']):%d %b %Y}" in text


async def test_preview_does_not_show_another_customers_booking(
    svc: ServicesFactory, sf: SF
) -> None:
    booking = (await upcoming_bookings(sf, ANNA))[0]
    assert await svc(BEN).preview("cancel_booking", {"booking_id": booking}) is None


# ------------------------------------------------------------------------------ refunds


async def _payments(sf: SF, customer: str, kind: str) -> list[m.Payment]:
    async with sf() as session:
        return list(
            await session.scalars(
                select(m.Payment)
                .where(m.Payment.customer_id == customer, m.Payment.kind == kind)
                .order_by(m.Payment.created_at.desc())
            )
        )


async def test_duplicate_charge_is_refunded_automatically(svc: ServicesFactory, sf: SF) -> None:
    latest = (await _payments(sf, FINN, "membership"))[0]
    r = await svc(FINN).request_refund(latest.id, "charged twice", idempotency_key="r1")
    assert r.ok
    assert not r.requires_escalation
    assert r.data["decision"] == "approved"
    refreshed = next(p for p in await _payments(sf, FINN, "membership") if p.id == latest.id)
    assert refreshed.status == m.PaymentStatus.REFUNDED


async def test_cooling_off_refund(svc: ServicesFactory, sf: SF) -> None:
    pay = (await _payments(sf, GRETA, "membership"))[0]
    r = await svc(GRETA).request_refund(pay.id, "changed my mind", idempotency_key="r2")
    assert r.data["decision"] == "approved"
    assert "cooling-off" in r.message


async def test_large_refund_needs_billing_review(svc: ServicesFactory, sf: SF) -> None:
    pay = (await _payments(sf, ANNA, "membership"))[0]
    r = await svc(ANNA).request_refund(pay.id, "did not go", idempotency_key="r3")
    assert r.requires_escalation
    assert r.data["decision"] == "escalated"
    assert "30.00" in (r.escalation_reason or "")


async def test_goodwill_fee_waiver_once_per_year(svc: ServicesFactory, sf: SF) -> None:
    fee = (await _payments(sf, JAN, "fee"))[0]
    first = await svc(JAN).request_refund(fee.id, "was sick", idempotency_key="r4")
    assert first.data["decision"] == "approved"
    # create a second late-cancel fee for Jan, then ask again
    item = await find_item(sf, max_tier=2, exclude_customer=JAN, after=timedelta(days=1))
    booking = await _book(svc, sf, JAN, item, utcnow())
    await svc(JAN, now=at(item.starts_at - timedelta(hours=1))).cancel_booking(
        booking, idempotency_key="r4c"
    )
    fee2 = (await _payments(sf, JAN, "fee"))[0]
    second = await svc(JAN).request_refund(fee2.id, "again", idempotency_key="r5")
    assert second.requires_escalation
    assert "already used" in (second.escalation_reason or "")


async def test_refund_window(svc: ServicesFactory, sf: SF) -> None:
    oldest = (await _payments(sf, ANNA, "membership"))[-1]
    later = at(oldest.created_at + timedelta(days=61))
    r = await svc(ANNA, now=later).request_refund(oldest.id, "old", idempotency_key="r6")
    assert r.error == ErrorCode.NOT_ALLOWED


async def test_failed_payment_cannot_be_refunded(svc: ServicesFactory, sf: SF) -> None:
    failed = [
        p for p in await _payments(sf, INES, "membership") if p.status == m.PaymentStatus.FAILED
    ]
    r = await svc(INES).request_refund(failed[0].id, "x", idempotency_key="r7")
    assert r.error == ErrorCode.CONFLICT


async def test_open_refund_request_blocks_new_one(svc: ServicesFactory, sf: SF) -> None:
    pack = (await _payments(sf, JAN, "personal_training"))[0]  # has a pending request in seed
    r = await svc(JAN).request_refund(pack.id, "again", idempotency_key="r8")
    assert r.error == ErrorCode.CONFLICT


async def test_refund_amount_validated(svc: ServicesFactory, sf: SF) -> None:
    pay = (await _payments(sf, ANNA, "membership"))[0]
    r = await svc(ANNA).request_refund(pay.id, "x", idempotency_key="r9", amount=Decimal("999"))
    assert r.error == ErrorCode.INVALID_ARGUMENT


# ------------------------------------------------------------------------------ robustness


async def test_tools_never_raise(sf: SF) -> None:
    def broken() -> datetime:
        raise RuntimeError("clock exploded")

    services = CustomerServices(sf, "pulsefit", ANNA, now=broken)
    r = await services.cancel_membership(idempotency_key="boom")
    assert r.error == ErrorCode.INTERNAL
    assert "clock" not in r.message  # no internals leak to the customer
