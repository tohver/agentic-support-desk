"""Per-request LangChain tools bound to the authenticated customer.

The LLM never sees or supplies a customer id: tools are closures over `CustomerServices`, which is
constructed with the id from the verified identity. Each tool carries metadata:

* `writes`: changes state (gets an idempotency key = ticket + message + tool + normalised args),
* `destructive`: needs explicit customer confirmation through `interrupt()` before it runs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from support_agent.tools.envelope import ToolResult
from support_agent.tools.services import CustomerServices


@dataclass(frozen=True)
class ToolSpec:
    name: str
    writes: bool
    destructive: bool


SPECS: dict[str, ToolSpec] = {
    s.name: s
    for s in [
        ToolSpec("get_profile", writes=False, destructive=False),
        ToolSpec("list_bookings", writes=False, destructive=False),
        ToolSpec("search_classes", writes=False, destructive=False),
        ToolSpec("list_payments", writes=False, destructive=False),
        ToolSpec("list_refund_requests", writes=False, destructive=False),
        ToolSpec("book_class", writes=True, destructive=True),
        ToolSpec("cancel_booking", writes=True, destructive=True),
        ToolSpec("freeze_membership", writes=True, destructive=True),
        ToolSpec("cancel_membership", writes=True, destructive=True),
        ToolSpec("request_refund", writes=True, destructive=False),
    ]
}


def idempotency_key(ticket_id: str, message_id: str, tool: str, args: dict[str, Any]) -> str:
    """One effect per customer message: a retried or resumed step replays the stored result.

    A later message is a new request (book, cancel, book the same class again); the business
    rules refuse it if it would do something twice.
    """
    normalised = json.dumps(
        {k: str(v).strip().lower() for k, v in sorted(args.items()) if v is not None},
        sort_keys=True,
    )
    digest = hashlib.sha256(f"{message_id}\n{normalised}".encode()).hexdigest()[:20]
    return f"{ticket_id}:{tool}:{digest}"


# --- argument schemas (what the LLM fills in; never a customer id) ---------------------------


class NoArgs(BaseModel):
    pass


class ListBookingsArgs(BaseModel):
    include_past: bool = Field(False, description="include past and cancelled bookings")


class SearchClassesArgs(BaseModel):
    title: str | None = Field(None, description="part of the class name, e.g. 'yoga'")
    city: str | None = Field(None, description="club city, e.g. 'Berlin'")
    club: str | None = Field(None, description="part of the club name, e.g. 'Kreuzberg'")
    on_date: date | None = Field(None, description="ISO date to search on")


class BookClassArgs(BaseModel):
    item_id: str = Field(description="item_id from search_classes, e.g. 'itm_00123'")


class CancelBookingArgs(BaseModel):
    booking_id: str = Field(description="booking_id from list_bookings, e.g. 'bkg_00042'")


class FreezeArgs(BaseModel):
    start_date: date = Field(description="first day of the freeze (ISO date)")
    days: int = Field(description="length of the freeze in days")


class RefundArgs(BaseModel):
    payment_id: str = Field(description="payment_id from list_payments")
    reason: str = Field(description="the customer's reason, in their words")
    amount: Decimal | None = Field(None, description="partial amount; omit for the full amount")


def _dump(result: ToolResult) -> str:
    return json.dumps(result.compact(), ensure_ascii=False)


def build_customer_tools(
    services: CustomerServices, ticket_id: str, message_id: str
) -> list[BaseTool]:
    """Tools for one customer message. Results are compact JSON strings."""

    def key(tool: str, **args: Any) -> str:
        return idempotency_key(ticket_id, message_id, tool, args)

    async def get_profile() -> str:
        return _dump(await services.get_profile())

    async def list_bookings(include_past: bool = False) -> str:
        return _dump(await services.list_bookings(include_past=include_past))

    async def search_classes(
        title: str | None = None,
        city: str | None = None,
        on_date: date | None = None,
        club: str | None = None,
    ) -> str:
        return _dump(
            await services.search_classes(title=title, city=city, on_date=on_date, club=club)
        )

    async def list_payments() -> str:
        return _dump(await services.list_payments())

    async def list_refund_requests() -> str:
        return _dump(await services.list_refund_requests())

    async def book_class(item_id: str) -> str:
        k = key("book_class", item_id=item_id)
        return _dump(await services.book_class(item_id, idempotency_key=k))

    async def cancel_booking(booking_id: str) -> str:
        k = key("cancel_booking", booking_id=booking_id)
        return _dump(await services.cancel_booking(booking_id, idempotency_key=k))

    async def freeze_membership(start_date: date, days: int) -> str:
        k = key("freeze_membership", start_date=start_date, days=days)
        return _dump(await services.freeze_membership(start_date, days, idempotency_key=k))

    async def cancel_membership() -> str:
        return _dump(await services.cancel_membership(idempotency_key=key("cancel_membership")))

    async def request_refund(payment_id: str, reason: str, amount: Decimal | None = None) -> str:
        k = key("request_refund", payment_id=payment_id, amount=amount)
        return _dump(
            await services.request_refund(payment_id, reason, idempotency_key=k, amount=amount)
        )

    table: list[tuple[Any, type[BaseModel], str]] = [
        (get_profile, NoArgs, "Read the customer's plan, status, quota, freeze days and balance."),
        (list_bookings, ListBookingsArgs, "List the customer's bookings (upcoming by default)."),
        (search_classes, SearchClassesArgs, "Find bookable classes in the next 14 days."),
        (list_payments, NoArgs, "List the customer's recent payments."),
        (list_refund_requests, NoArgs, "List the customer's refund requests and their status."),
        (book_class, BookClassArgs, "Book a class by item_id. Needs customer confirmation."),
        (
            cancel_booking,
            CancelBookingArgs,
            "Cancel a booking by booking_id (fees apply inside the cancellation window). "
            "Needs customer confirmation.",
        ),
        (freeze_membership, FreezeArgs, "Freeze the membership. Needs customer confirmation."),
        (
            cancel_membership,
            NoArgs,
            "Cancel the membership at the end of the notice period. Needs customer confirmation.",
        ),
        (
            request_refund,
            RefundArgs,
            "Request a refund for a payment; the policy decides approval or review.",
        ),
    ]
    tools: list[BaseTool] = []
    for fn, schema, description in table:
        spec = SPECS[fn.__name__]
        tools.append(
            StructuredTool.from_function(
                coroutine=fn,
                name=spec.name,
                description=description,
                args_schema=schema,
                metadata={"writes": spec.writes, "destructive": spec.destructive},
            )
        )
    return tools
