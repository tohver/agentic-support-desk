"""Domain services for one authenticated customer.

Every public method enforces the business rules in code (the tenant `policy`), returns a
`ToolResult` and never raises. Write methods take an idempotency key: the effect and its
`action_log` row are committed in one transaction, and a repeated key replays the stored result.

The customer id is fixed at construction time; no method accepts another customer's id, and every
query filters by it, so cross-customer access is impossible through this layer.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from support_agent.db import models as m
from support_agent.tools.envelope import ErrorCode, ToolResult

log = logging.getLogger(__name__)

ACTIVE_BOOKING = m.BookingStatus.BOOKED


def utcnow() -> datetime:
    return datetime.now(UTC)


def never_raises[**P](
    fn: Callable[P, Coroutine[Any, Any, ToolResult]],
) -> Callable[P, Coroutine[Any, Any, ToolResult]]:
    """Turn any unexpected exception into an INTERNAL error result (tools never raise)."""

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> ToolResult:
        try:
            return await fn(*args, **kwargs)
        except Exception:
            log.exception("tool %s failed", fn.__name__)
            return ToolResult.fail(
                ErrorCode.INTERNAL, "Something went wrong on our side. Please try again later."
            )

    return wrapper


class _RejectedError(Exception):
    """Business rule rejected a write: roll back and return the result."""

    def __init__(self, result: ToolResult) -> None:
        self.result = result


@dataclass
class _Change:
    result: ToolResult
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


def _money(x: Decimal | float) -> str:
    return f"{Decimal(str(x)):.2f}"


@dataclass
class CustomerServices:
    session_factory: async_sessionmaker[AsyncSession]
    tenant_id: str
    customer_id: str
    ticket_id: str | None = None
    now: Callable[[], datetime] = utcnow
    _policy: dict[str, Any] | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ helpers

    async def _get_policy(self, session: AsyncSession) -> dict[str, Any]:
        if self._policy is None:
            tenant = await session.get(m.Tenant, self.tenant_id)
            self._policy = dict(tenant.policy) if tenant else {}
        return self._policy

    @staticmethod
    def _zone(policy: dict[str, Any]) -> ZoneInfo:
        return ZoneInfo(str(policy.get("timezone", "UTC")))

    def _local(self, value: datetime, policy: dict[str, Any]) -> datetime:
        """Times are stored in UTC and shown to customers in the tenant's local time."""
        return value.astimezone(self._zone(policy))

    async def _customer(self, session: AsyncSession, *, lock: bool = False) -> m.Customer | None:
        stmt = select(m.Customer).where(
            m.Customer.id == self.customer_id, m.Customer.tenant_id == self.tenant_id
        )
        if lock:
            stmt = stmt.with_for_update()
        return await session.scalar(stmt)

    async def _subscription(
        self, session: AsyncSession, *, lock: bool = False
    ) -> m.Subscription | None:
        stmt = (
            select(m.Subscription)
            .where(m.Subscription.customer_id == self.customer_id)
            .options(selectinload(m.Subscription.plan))
            .order_by(m.Subscription.started_at.desc())
            .limit(1)
        )
        if lock:
            stmt = stmt.with_for_update(of=m.Subscription)
        return await session.scalar(stmt)

    def _sync_lifecycle(self, cust: m.Customer, sub: m.Subscription) -> None:
        """Apply scheduled state changes lazily (freeze start/end, cancellation date)."""
        now = self.now()
        if (
            sub.cancels_at
            and now >= sub.cancels_at
            and sub.status != m.SubscriptionStatus.CANCELLED
        ):
            sub.status = m.SubscriptionStatus.CANCELLED
            if cust.status != m.CustomerStatus.BLOCKED:
                cust.status = m.CustomerStatus.CANCELLED
            return
        if (
            sub.status == m.SubscriptionStatus.FROZEN
            and sub.frozen_until
            and now >= sub.frozen_until
        ):
            sub.status = m.SubscriptionStatus.ACTIVE
            sub.freeze_starts_at = sub.frozen_until = None
            if cust.status == m.CustomerStatus.PAUSED:
                cust.status = m.CustomerStatus.ACTIVE
        elif (
            sub.status == m.SubscriptionStatus.ACTIVE
            and sub.freeze_starts_at
            and sub.frozen_until
            and sub.freeze_starts_at <= now < sub.frozen_until
        ):
            sub.status = m.SubscriptionStatus.FROZEN
            if cust.status == m.CustomerStatus.ACTIVE:
                cust.status = m.CustomerStatus.PAUSED

    async def _load_state(
        self, session: AsyncSession, *, lock: bool = False
    ) -> tuple[m.Customer, m.Subscription]:
        cust = await self._customer(session, lock=lock)
        sub = await self._subscription(session, lock=lock)
        if cust is None or sub is None:
            raise _RejectedError(
                ToolResult.fail(ErrorCode.NOT_FOUND, "Customer account not found.")
            )
        self._sync_lifecycle(cust, sub)
        return cust, sub

    @staticmethod
    def _account_block_reason(cust: m.Customer, sub: m.Subscription) -> ToolResult | None:
        if cust.status == m.CustomerStatus.BLOCKED:
            return ToolResult.fail(
                ErrorCode.ACCOUNT_STATE,
                "The account is blocked, so this action is not possible.",
                status="blocked",
                status_reason=cust.status_reason,
            )
        if (
            cust.status == m.CustomerStatus.CANCELLED
            or sub.status == m.SubscriptionStatus.CANCELLED
        ):
            return ToolResult.fail(
                ErrorCode.ACCOUNT_STATE, "The membership has been cancelled.", status="cancelled"
            )
        if cust.status == m.CustomerStatus.PAUSED or sub.status == m.SubscriptionStatus.FROZEN:
            return ToolResult.fail(
                ErrorCode.ACCOUNT_STATE,
                "The membership is frozen; bookings are disabled until the freeze ends.",
                status="paused",
                frozen_until=sub.frozen_until.isoformat() if sub.frozen_until else None,
            )
        if sub.status == m.SubscriptionStatus.PAST_DUE:
            return ToolResult.fail(
                ErrorCode.ACCOUNT_STATE,
                "There is an unpaid membership fee. It can be paid in the app under "
                "Membership > Open payments.",
                status="past_due",
            )
        return None

    async def _write(
        self,
        tool: str,
        idempotency_key: str,
        args: dict[str, Any],
        apply: Callable[[AsyncSession], Awaitable[_Change]],
    ) -> ToolResult:
        """Run `apply` and log it in one transaction; replay if the key was used before."""
        try:
            async with self.session_factory() as session, session.begin():
                existing = await session.scalar(
                    select(m.ActionLog).where(m.ActionLog.idempotency_key == idempotency_key)
                )
                if existing is not None:
                    return self._replay(existing)
                change = await apply(session)  # _RejectedError rolls the transaction back
                session.add(
                    m.ActionLog(
                        tenant_id=self.tenant_id,
                        customer_id=self.customer_id,
                        ticket_id=self.ticket_id,
                        tool=tool,
                        idempotency_key=idempotency_key,
                        status=m.ActionStatus.SUCCEEDED,
                        args=args,
                        before=change.before,
                        after=change.after,
                        result=change.result.model_dump(mode="json"),
                    )
                )
                await session.flush()
                return change.result
        except _RejectedError as abort:  # transaction rolled back, nothing changed
            return abort.result
        except IntegrityError:  # concurrent call with the same key won the race
            async with self.session_factory() as session:
                existing = await session.scalar(
                    select(m.ActionLog).where(m.ActionLog.idempotency_key == idempotency_key)
                )
            if existing is None:
                raise
            return self._replay(existing)

    def _replay(self, entry: m.ActionLog) -> ToolResult:
        if entry.customer_id != self.customer_id:  # keys are opaque; never leak across customers
            return ToolResult.fail(ErrorCode.CONFLICT, "This request id was already used.")
        result = ToolResult.model_validate(entry.result)
        result.replayed = True
        return result

    # ------------------------------------------------------------------ reads

    @never_raises
    async def get_profile(self) -> ToolResult:
        async with self.session_factory() as session, session.begin():
            try:
                cust, sub = await self._load_state(session)
            except _RejectedError as abort:
                return abort.result
            plan = sub.plan
            open_balance = await session.scalar(
                select(func.coalesce(func.sum(m.Payment.amount), 0)).where(
                    m.Payment.customer_id == self.customer_id,
                    m.Payment.status == m.PaymentStatus.FAILED,
                )
            )
            club = await session.get(m.Club, cust.home_club_id) if cust.home_club_id else None
            quota = plan.monthly_class_quota
            return ToolResult.success(
                "Profile loaded.",
                first_name=cust.full_name.split(" ")[0],
                account_status=cust.status.value,
                status_reason=cust.status_reason,
                language=cust.language,
                plan=plan.name,
                plan_tier=plan.tier,
                monthly_price=_money(plan.monthly_price),
                subscription_status=sub.status.value,
                period_end=sub.current_period_end.date().isoformat(),
                classes_used=sub.classes_used_this_period,
                class_quota=quota if quota is not None else "unlimited",
                freeze_days_left=max(0, plan.freeze_days_per_year - sub.freeze_days_used_this_year),
                freeze_starts=sub.freeze_starts_at.date().isoformat()
                if sub.freeze_starts_at
                else None,
                frozen_until=sub.frozen_until.date().isoformat() if sub.frozen_until else None,
                cancels_on=sub.cancels_at.date().isoformat() if sub.cancels_at else None,
                open_balance=_money(open_balance or 0),
                home_club=club.name if club else None,
                member_since=cust.created_at.date().isoformat(),
            )

    @never_raises
    async def list_bookings(self, include_past: bool = False, limit: int = 10) -> ToolResult:
        async with self.session_factory() as session:
            policy = await self._get_policy(session)
            now = self.now()
            stmt = (
                select(m.Booking, m.BookableItem, m.Club)
                .join(m.BookableItem, m.Booking.item_id == m.BookableItem.id)
                .join(m.Club, m.BookableItem.club_id == m.Club.id)
                .where(m.Booking.customer_id == self.customer_id)
            )
            if include_past:
                stmt = stmt.order_by(m.BookableItem.starts_at.desc())
            else:
                stmt = stmt.where(
                    m.Booking.status == ACTIVE_BOOKING, m.BookableItem.starts_at > now
                ).order_by(m.BookableItem.starts_at)
            rows = (await session.execute(stmt.limit(min(limit, 25)))).all()
        out = []
        for booking, item, club in rows:
            window = self._cancel_window_hours(item, policy)
            out.append(
                {
                    "booking_id": booking.id,
                    "title": item.title,
                    "kind": item.kind,
                    "club": club.name,
                    "starts_at": self._local(item.starts_at, policy).isoformat(),
                    "status": booking.status.value,
                    "free_cancellation_until": self._local(
                        item.starts_at - timedelta(hours=window), policy
                    ).isoformat(),
                }
            )
        return ToolResult.success(f"{len(out)} booking(s).", bookings=out)

    @never_raises
    async def search_classes(
        self,
        title: str | None = None,
        city: str | None = None,
        on_date: date | None = None,
        limit: int = 10,
        club: str | None = None,
    ) -> ToolResult:
        async with self.session_factory() as session:
            policy = await self._get_policy(session)
            sub = await self._subscription(session)
            tier = sub.plan.tier if sub else 1
            now = self.now()
            horizon = now + timedelta(days=int(policy.get("booking_horizon_days", 14)))
            stmt = (
                select(m.BookableItem, m.Club)
                .join(m.Club, m.BookableItem.club_id == m.Club.id)
                .where(
                    m.BookableItem.tenant_id == self.tenant_id,
                    m.BookableItem.starts_at > now,
                    m.BookableItem.starts_at <= horizon,
                )
                .order_by(m.BookableItem.starts_at)
            )
            if title:
                stmt = stmt.where(m.BookableItem.title.ilike(f"%{title}%"))
            if city:
                stmt = stmt.where(m.Club.city.ilike(f"%{city}%"))
            if club:
                stmt = stmt.where(m.Club.name.ilike(f"%{club}%"))
            if on_date:  # a local calendar day
                start = datetime.combine(on_date, datetime.min.time(), tzinfo=self._zone(policy))
                stmt = stmt.where(
                    m.BookableItem.starts_at >= start,
                    m.BookableItem.starts_at < start + timedelta(days=1),
                )
            rows = (await session.execute(stmt.limit(min(limit, 25)))).all()
        classes = [
            {
                "item_id": item.id,
                "title": item.title,
                "kind": item.kind,
                "club": club.name,
                "starts_at": self._local(item.starts_at, policy).isoformat(),
                "duration_min": item.duration_min,
                "spots_left": max(0, item.capacity - item.booked_count),
                "included_in_plan": item.min_plan_tier <= tier,
                "price": _money(item.price) if item.price else None,
            }
            for item, club in rows
        ]
        return ToolResult.success(f"{len(classes)} class(es) found.", classes=classes)

    @never_raises
    async def list_payments(self, limit: int = 10) -> ToolResult:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(m.Payment)
                    .where(m.Payment.customer_id == self.customer_id)
                    .order_by(m.Payment.created_at.desc())
                    .limit(min(limit, 25))
                )
            ).all()
        payments = [
            {
                "payment_id": p.id,
                "date": p.created_at.date().isoformat(),
                "description": p.description,
                "kind": p.kind,
                "amount": _money(p.amount),
                "refunded": _money(p.refunded_amount),
                "status": p.status.value,
                "method": p.method,
            }
            for p in rows
        ]
        return ToolResult.success(f"{len(payments)} payment(s).", payments=payments)

    @never_raises
    async def list_refund_requests(self) -> ToolResult:
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(m.RefundRequest)
                    .where(m.RefundRequest.customer_id == self.customer_id)
                    .order_by(m.RefundRequest.created_at.desc())
                )
            ).all()
        reqs = [
            {
                "refund_id": r.id,
                "payment_id": r.payment_id,
                "amount": _money(r.amount),
                "status": r.status.value,
                "created": r.created_at.date().isoformat(),
                "decision": r.decided_reason,
            }
            for r in rows
        ]
        return ToolResult.success(f"{len(reqs)} refund request(s).", refund_requests=reqs)

    # ------------------------------------------------------------------ previews and shared rules

    async def preview(self, tool: str, args: dict[str, Any]) -> str | None:
        """What the customer is asked to confirm, from account data and the same rules the write
        uses. None if the target is unknown or the arguments are invalid: the write refuses them.
        """
        async with self.session_factory() as session:
            policy = await self._get_policy(session)
            match tool:
                case "book_class":
                    return await self._preview_booking(session, str(args["item_id"]), policy)
                case "cancel_booking":
                    return await self._preview_cancellation(
                        session, str(args["booking_id"]), policy
                    )
                case "freeze_membership":
                    start, days = date.fromisoformat(str(args["start_date"])), int(args["days"])
                    end = start + timedelta(days=days)
                    return (
                        f"Freeze the membership for {days} days, from {start:%d %b %Y} until "
                        f"{end:%d %b %Y} ({_money(self._freeze_fee(days, policy))} EUR in total; "
                        "bookings in that time are cancelled free of charge)"
                    )
                case "cancel_membership":
                    sub = await self._subscription(session)
                    if sub is None:
                        return None
                    ends = self._cancellation_date(sub, policy)
                    return f"Cancel the membership; it ends on {ends:%d %b %Y}"
        return None

    async def _preview_booking(
        self, session: AsyncSession, item_id: str, policy: dict[str, Any]
    ) -> str | None:
        row = (
            await session.execute(
                select(m.BookableItem, m.Club)
                .join(m.Club, m.BookableItem.club_id == m.Club.id)
                .where(m.BookableItem.id == item_id, m.BookableItem.tenant_id == self.tenant_id)
            )
        ).first()
        if row is None:
            return None
        item, club = row
        price = f"{_money(item.price)} EUR" if item.price else "no extra charge"
        when = self._local(item.starts_at, policy)
        return f"Book {item.title} at {club.name} on {when:%a %d %b %H:%M} ({price})"

    async def _preview_cancellation(
        self, session: AsyncSession, booking_id: str, policy: dict[str, Any]
    ) -> str | None:
        row = (
            await session.execute(
                select(m.BookableItem, m.Club)
                .join(m.Booking, m.Booking.item_id == m.BookableItem.id)
                .join(m.Club, m.BookableItem.club_id == m.Club.id)
                .where(
                    m.Booking.id == booking_id,
                    m.Booking.customer_id == self.customer_id,
                    m.Booking.status == ACTIVE_BOOKING,
                    m.BookableItem.starts_at > self.now(),
                )
            )
        ).first()
        if row is None:
            return None
        item, club = row
        if not self._is_late(item, policy) or item.kind == "sauna":
            cost = "free of charge"
        elif item.kind == "personal_training":
            cost = "late cancellation: the session is charged in full"
        else:
            cost = f"a late-cancellation fee of {_money(self._late_fee(policy))} EUR applies"
        when = self._local(item.starts_at, policy)
        return f"Cancel {item.title} at {club.name} on {when:%a %d %b %H:%M} ({cost})"

    def _is_late(self, item: m.BookableItem, policy: dict[str, Any]) -> bool:
        window = timedelta(hours=self._cancel_window_hours(item, policy))
        return item.starts_at - self.now() < window

    @staticmethod
    def _late_fee(policy: dict[str, Any]) -> Decimal:
        return Decimal(str(policy.get("late_cancel_fee", 5)))

    @staticmethod
    def _freeze_fee(days: int, policy: dict[str, Any]) -> Decimal:
        return Decimal(str(policy.get("freeze_fee_per_month", 4))) * math.ceil(days / 30)

    def _cancellation_date(self, sub: m.Subscription, policy: dict[str, Any]) -> datetime:
        """First end of a billing period after the notice period."""
        notice = timedelta(days=int(policy.get("cancel_notice_days", 30)))
        effective = sub.current_period_end
        while effective < self.now() + notice:
            effective += timedelta(days=30)
        return effective

    @staticmethod
    def _cancel_window_hours(item: m.BookableItem, policy: dict[str, Any]) -> int:
        if item.kind == "personal_training":
            return int(policy.get("pt_cancel_window_hours", 24))
        return int(policy.get("class_cancel_window_hours", 12))

    # ------------------------------------------------------------------ writes
    @never_raises
    async def book_class(self, item_id: str, idempotency_key: str) -> ToolResult:
        async def apply(session: AsyncSession) -> _Change:
            policy = await self._get_policy(session)
            cust, sub = await self._load_state(session, lock=True)
            item = await session.scalar(
                select(m.BookableItem)
                .where(m.BookableItem.id == item_id, m.BookableItem.tenant_id == self.tenant_id)
                .with_for_update()
            )
            if item is None:
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.NOT_FOUND, "That class was not found.")
                )
            if blocked := self._account_block_reason(cust, sub):
                raise _RejectedError(blocked)
            now = self.now()
            horizon_days = int(policy.get("booking_horizon_days", 14))
            if item.starts_at <= now:
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.TOO_LATE, "This class has already started.")
                )
            if item.starts_at > now + timedelta(days=horizon_days):
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.NOT_ALLOWED,
                        f"Classes can be booked up to {horizon_days} days in advance.",
                    )
                )
            if (
                sub.freeze_starts_at
                and sub.frozen_until
                and sub.freeze_starts_at <= item.starts_at < sub.frozen_until
            ):
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.ACCOUNT_STATE, "This class falls inside a scheduled freeze."
                    )
                )
            if item.min_plan_tier > sub.plan.tier:
                needed = await session.scalar(
                    select(m.Plan.name).where(
                        m.Plan.tenant_id == self.tenant_id, m.Plan.tier == item.min_plan_tier
                    )
                )
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.NOT_ALLOWED,
                        f"{item.title} needs the {needed} plan or higher.",
                        required_plan=needed,
                        current_plan=sub.plan.name,
                    )
                )
            already = await session.scalar(
                select(func.count())
                .select_from(m.Booking)
                .where(
                    m.Booking.customer_id == self.customer_id,
                    m.Booking.item_id == item.id,
                    m.Booking.status == ACTIVE_BOOKING,
                )
            )
            if already:
                raise _RejectedError(ToolResult.fail(ErrorCode.CONFLICT, "You are already booked."))
            active = (
                await session.scalar(
                    select(func.count())
                    .select_from(m.Booking)
                    .join(m.BookableItem)
                    .where(
                        m.Booking.customer_id == self.customer_id,
                        m.Booking.status == ACTIVE_BOOKING,
                        m.BookableItem.starts_at > now,
                    )
                )
                or 0
            )
            max_active = int(policy.get("max_active_bookings", 6))
            if active >= max_active:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.LIMIT_REACHED,
                        f"You can hold at most {max_active} upcoming bookings.",
                    )
                )
            quota = sub.plan.monthly_class_quota
            counts_quota = item.kind == "class"
            if counts_quota and quota is not None and sub.classes_used_this_period >= quota:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.LIMIT_REACHED,
                        f"The monthly class quota of your plan ({quota}) is used up.",
                        classes_used=sub.classes_used_this_period,
                    )
                )
            if item.booked_count >= item.capacity:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.LIMIT_REACHED,
                        "The class is full. You can join the waitlist in the app.",
                    )
                )
            # microseconds: the same class can be booked again right after a cancellation
            booking_id = f"bkg_{now:%y%m%d%H%M%S%f}_{item.id[-5:]}_{self.customer_id[-4:]}"
            before = {"classes_used": sub.classes_used_this_period, "booked": item.booked_count}
            session.add(
                m.Booking(
                    id=booking_id,
                    customer_id=self.customer_id,
                    item_id=item.id,
                    status=ACTIVE_BOOKING,
                )
            )
            item.booked_count += 1
            if counts_quota:
                sub.classes_used_this_period += 1
            charged = None
            if item.price and item.price > 0:
                charged = _money(item.price)
                session.add(
                    m.Payment(
                        id=f"pay_{booking_id[4:]}",
                        customer_id=self.customer_id,
                        kind=item.kind,
                        description=f"{item.title} ({booking_id})",
                        amount=item.price,
                        status=m.PaymentStatus.PAID,
                        method="card",
                    )
                )
            window = self._cancel_window_hours(item, policy)
            starts = self._local(item.starts_at, policy)
            result = ToolResult.success(
                f"Booked {item.title} on {starts:%a %d %b %H:%M}.",
                booking_id=booking_id,
                charged=charged,
                free_cancellation_until=(starts - timedelta(hours=window)).isoformat(),
            )
            after = {"classes_used": sub.classes_used_this_period, "booked": item.booked_count}
            return _Change(result, before, after)

        return await self._write("book_class", idempotency_key, {"item_id": item_id}, apply)

    @never_raises
    async def cancel_booking(self, booking_id: str, idempotency_key: str) -> ToolResult:
        async def apply(session: AsyncSession) -> _Change:
            policy = await self._get_policy(session)
            booking = await session.scalar(
                select(m.Booking)
                .where(m.Booking.id == booking_id, m.Booking.customer_id == self.customer_id)
                .options(selectinload(m.Booking.item))
                .with_for_update(of=m.Booking)
            )
            if booking is None:  # same answer for "missing" and "someone else's"
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.NOT_FOUND, "That booking was not found.")
                )
            if booking.status != ACTIVE_BOOKING:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.CONFLICT, f"The booking is already {booking.status.value}."
                    )
                )
            item = booking.item
            now = self.now()
            if item.starts_at <= now:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.TOO_LATE, "Bookings cannot be cancelled after the start."
                    )
                )
            sub = await self._subscription(session, lock=True)
            window = self._cancel_window_hours(item, policy)
            late = self._is_late(item, policy)
            before = {"status": booking.status.value}
            booking.cancelled_at = now
            item.booked_count = max(0, item.booked_count - 1)
            fee: Decimal | None = None
            if not late:
                booking.status = m.BookingStatus.CANCELLED
                if item.kind == "class" and sub:
                    sub.classes_used_this_period = max(0, sub.classes_used_this_period - 1)
                if item.price and item.price > 0:  # paid session cancelled in time: refund
                    pay = await session.scalar(
                        select(m.Payment).where(
                            m.Payment.customer_id == self.customer_id,
                            m.Payment.description.contains(booking.id),
                        )
                    )
                    if pay:
                        pay.refunded_amount = pay.amount
                        pay.status = m.PaymentStatus.REFUNDED
                msg = f"Cancelled {item.title} free of charge."
            elif item.kind == "sauna":  # late sauna cancellation is free
                booking.status = m.BookingStatus.LATE_CANCELLED
                msg = f"Cancelled {item.title}; late sauna cancellations are free."
            elif item.kind == "personal_training":
                booking.status = m.BookingStatus.LATE_CANCELLED
                msg = (
                    f"Cancelled {item.title} less than {window} hours before the start; "
                    "the session is charged in full."
                )
            else:
                booking.status = m.BookingStatus.LATE_CANCELLED
                fee = self._late_fee(policy)
                session.add(
                    m.Payment(
                        id=f"pay_fee_{booking.id[4:]}",
                        customer_id=self.customer_id,
                        kind="fee",
                        description=f"Late cancellation fee: {item.title}",
                        amount=fee,
                        status=m.PaymentStatus.PAID,
                        method="card",
                    )
                )
                msg = (
                    f"Cancelled {item.title} less than {window} hours before the start: a late-"
                    f"cancellation fee of {_money(fee)} EUR applies and the class still counts "
                    "against the quota."
                )
            result = ToolResult.success(
                msg, booking_id=booking.id, late=late, fee=_money(fee) if fee else None
            )
            return _Change(result, before, {"status": booking.status.value})

        return await self._write(
            "cancel_booking", idempotency_key, {"booking_id": booking_id}, apply
        )

    @never_raises
    async def freeze_membership(
        self, start_date: date, days: int, idempotency_key: str
    ) -> ToolResult:
        async def apply(session: AsyncSession) -> _Change:
            policy = await self._get_policy(session)
            cust, sub = await self._load_state(session, lock=True)
            if sub.status == m.SubscriptionStatus.FROZEN or sub.freeze_starts_at:
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.CONFLICT, "A freeze is already active or scheduled.")
                )
            if blocked := self._account_block_reason(cust, sub):
                raise _RejectedError(blocked)
            min_days = int(policy.get("freeze_min_days", 7))
            if days < min_days:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.INVALID_ARGUMENT, f"A freeze lasts at least {min_days} days."
                    )
                )
            today = self.now().date()
            if not today <= start_date <= today + timedelta(days=30):
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.INVALID_ARGUMENT,
                        "The freeze must start today or within the next 30 days.",
                    )
                )
            left = sub.plan.freeze_days_per_year - sub.freeze_days_used_this_year
            if days > left:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.LIMIT_REACHED,
                        f"Only {max(left, 0)} freeze days are left this year on the "
                        f"{sub.plan.name} plan.",
                        freeze_days_left=max(left, 0),
                    )
                )
            start = datetime.combine(start_date, datetime.min.time(), tzinfo=UTC)
            start = max(start, self.now())
            end = datetime.combine(start_date + timedelta(days=days), datetime.min.time(), UTC)
            before = {
                "status": sub.status.value,
                "freeze_days_used": sub.freeze_days_used_this_year,
            }
            sub.freeze_starts_at, sub.frozen_until = start, end
            sub.freeze_days_used_this_year += days
            self._sync_lifecycle(cust, sub)
            # bookings inside the freeze are cancelled without fees
            rows = (
                await session.execute(
                    select(m.Booking, m.BookableItem)
                    .join(m.BookableItem)
                    .where(
                        m.Booking.customer_id == self.customer_id,
                        m.Booking.status == ACTIVE_BOOKING,
                        m.BookableItem.starts_at >= start,
                        m.BookableItem.starts_at < end,
                    )
                    .with_for_update(of=m.Booking)
                )
            ).all()
            for booking, item in rows:
                booking.status = m.BookingStatus.CANCELLED
                booking.cancelled_at = self.now()
                item.booked_count = max(0, item.booked_count - 1)
                if item.kind == "class":
                    sub.classes_used_this_period = max(0, sub.classes_used_this_period - 1)
            fee = self._freeze_fee(days, policy)
            result = ToolResult.success(
                f"Membership frozen from {start_date.isoformat()} until "
                f"{end.date().isoformat()}. The freeze costs "
                f"{_money(Decimal(str(policy.get('freeze_fee_per_month', 4))))} EUR per started "
                "month instead of the regular fee.",
                freeze_start=start_date.isoformat(),
                freeze_end=end.date().isoformat(),
                freeze_fee_total=_money(fee),
                cancelled_bookings=[b.id for b, _ in rows],
                freeze_days_left=left - days,
            )
            after = {"status": sub.status.value, "freeze_days_used": sub.freeze_days_used_this_year}
            return _Change(result, before, after)

        args = {"start_date": start_date.isoformat(), "days": days}
        return await self._write("freeze_membership", idempotency_key, args, apply)

    @never_raises
    async def cancel_membership(self, idempotency_key: str) -> ToolResult:
        async def apply(session: AsyncSession) -> _Change:
            policy = await self._get_policy(session)
            _cust, sub = await self._load_state(session, lock=True)
            if sub.status == m.SubscriptionStatus.CANCELLED:
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.CONFLICT, "The membership is already cancelled.")
                )
            if sub.cancels_at:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.CONFLICT,
                        "A cancellation is already scheduled for "
                        f"{sub.cancels_at.date().isoformat()}.",
                    )
                )
            effective = self._cancellation_date(sub, policy)
            before = {"auto_renew": sub.auto_renew, "cancels_at": None}
            sub.cancel_at_period_end, sub.auto_renew, sub.cancels_at = True, False, effective
            result = ToolResult.success(
                f"The membership will end on {effective.date().isoformat()}. Until then it stays "
                "active and can be used normally. The cancellation can be withdrawn before it "
                "takes effect.",
                effective_date=effective.date().isoformat(),
            )
            return _Change(
                result, before, {"auto_renew": False, "cancels_at": effective.isoformat()}
            )

        return await self._write("cancel_membership", idempotency_key, {}, apply)

    @never_raises
    async def request_refund(
        self, payment_id: str, reason: str, idempotency_key: str, amount: Decimal | None = None
    ) -> ToolResult:
        async def apply(session: AsyncSession) -> _Change:
            policy = await self._get_policy(session)
            pay = await session.scalar(
                select(m.Payment)
                .where(m.Payment.id == payment_id, m.Payment.customer_id == self.customer_id)
                .with_for_update()
            )
            if pay is None:
                raise _RejectedError(
                    ToolResult.fail(ErrorCode.NOT_FOUND, "That payment was not found.")
                )
            if pay.status not in (m.PaymentStatus.PAID, m.PaymentStatus.PARTIALLY_REFUNDED):
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.CONFLICT,
                        f"The payment is {pay.status.value} and cannot be refunded.",
                    )
                )
            remaining = pay.amount - pay.refunded_amount
            value = Decimal(str(amount)) if amount is not None else remaining
            if value <= 0 or value > remaining:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.INVALID_ARGUMENT,
                        f"The refundable amount is at most {_money(remaining)} EUR.",
                    )
                )
            now = self.now()
            window = int(policy.get("refund_window_days", 60))
            if now - pay.created_at > timedelta(days=window):
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.NOT_ALLOWED,
                        f"Refunds must be requested within {window} days of the charge.",
                    )
                )
            open_req = await session.scalar(
                select(m.RefundRequest).where(
                    m.RefundRequest.payment_id == pay.id,
                    m.RefundRequest.status.in_([m.RefundStatus.PENDING, m.RefundStatus.ESCALATED]),
                )
            )
            if open_req is not None:
                raise _RejectedError(
                    ToolResult.fail(
                        ErrorCode.CONFLICT,
                        "A refund request for this payment is already being reviewed.",
                        refund_id=open_req.id,
                    )
                )

            decision, why = await self._refund_decision(session, pay, value, policy)
            refund_id = f"ref_{now:%y%m%d%H%M%S}_{pay.id[-5:]}"
            before = {"status": pay.status.value, "refunded": _money(pay.refunded_amount)}
            req = m.RefundRequest(
                id=refund_id,
                customer_id=self.customer_id,
                payment_id=pay.id,
                amount=value,
                reason=reason[:1000],
                status=decision,
                decided_reason=why,
            )
            session.add(req)
            if decision == m.RefundStatus.APPROVED:
                pay.refunded_amount += value
                pay.status = (
                    m.PaymentStatus.REFUNDED
                    if pay.refunded_amount >= pay.amount
                    else m.PaymentStatus.PARTIALLY_REFUNDED
                )
                days = "7 business days" if pay.method == "sepa" else "3 to 5 business days"
                result = ToolResult.success(
                    f"Refund of {_money(value)} EUR approved ({why}). It goes back to the original "
                    f"payment method within {days}.",
                    refund_id=refund_id,
                    amount=_money(value),
                    decision="approved",
                )
            else:
                result = ToolResult.escalate(
                    why,
                    f"The refund request of {_money(value)} EUR was registered and needs a review "
                    "by the billing team.",
                    refund_id=refund_id,
                    amount=_money(value),
                    decision="escalated",
                )
            after = {"status": pay.status.value, "refunded": _money(pay.refunded_amount)}
            return _Change(result, before, after)

        args = {"payment_id": payment_id, "amount": _money(amount) if amount else None}
        return await self._write("request_refund", idempotency_key, args, apply)

    async def _refund_decision(
        self, session: AsyncSession, pay: m.Payment, value: Decimal, policy: dict[str, Any]
    ) -> tuple[m.RefundStatus, str]:
        """Approve automatically only where the policy allows it; otherwise escalate."""
        if pay.kind == "membership" and policy.get("duplicate_charge_auto_refund", True):
            twin = await session.scalar(
                select(func.count())
                .select_from(m.Payment)
                .where(
                    m.Payment.customer_id == self.customer_id,
                    m.Payment.id != pay.id,
                    m.Payment.kind == "membership",
                    m.Payment.amount == pay.amount,
                    m.Payment.status.in_(
                        [m.PaymentStatus.PAID, m.PaymentStatus.PARTIALLY_REFUNDED]
                    ),
                    m.Payment.created_at.between(
                        pay.created_at - timedelta(days=2), pay.created_at + timedelta(days=2)
                    ),
                )
            )
            if twin:
                return m.RefundStatus.APPROVED, "duplicate charge for the same billing period"
        if pay.kind == "membership":
            cust = await self._customer(session)
            cooling = timedelta(days=int(policy.get("cooling_off_days", 14)))
            visits = await session.scalar(
                select(func.count())
                .select_from(m.Booking)
                .where(
                    m.Booking.customer_id == self.customer_id,
                    m.Booking.status == m.BookingStatus.ATTENDED,
                )
            )
            if cust and self.now() - cust.created_at <= cooling and not visits:
                return m.RefundStatus.APPROVED, "cooling-off period without club visits"
        auto_max = Decimal(str(policy.get("refund_auto_approve_max", 30)))
        if pay.kind == "fee" and value <= auto_max:
            year_start = datetime(self.now().year, 1, 1, tzinfo=UTC)
            waived = await session.scalar(
                select(func.count())
                .select_from(m.RefundRequest)
                .join(m.Payment, m.RefundRequest.payment_id == m.Payment.id)
                .where(
                    m.RefundRequest.customer_id == self.customer_id,
                    m.RefundRequest.status == m.RefundStatus.APPROVED,
                    m.Payment.kind == "fee",
                    m.RefundRequest.created_at >= year_start,
                )
            )
            if not waived:
                return m.RefundStatus.APPROVED, "one goodwill fee waiver per calendar year"
            return m.RefundStatus.ESCALATED, "goodwill fee waiver already used this year"
        if value > auto_max:
            return m.RefundStatus.ESCALATED, f"refund above {_money(auto_max)} EUR needs review"
        return m.RefundStatus.ESCALATED, "refund eligibility needs billing review"
