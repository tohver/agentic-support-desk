"""FastMCP server exposing the same customer services to external MCP clients.

Identity comes only from the verified bearer token (claims `sub` and `tenant`); no tool accepts a
customer id. Write tools take an optional `request_id` used for idempotency.

Run:  uv run python -m support_agent.tools.mcp_server   (Streamable HTTP on :8765/mcp)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth.providers.jwt import JWTVerifier
from fastmcp.server.dependencies import get_access_token
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.auth import AUDIENCE, ISSUER, require_private_jwt_secret
from support_agent.config import Settings, get_settings
from support_agent.tools.registry import SPECS
from support_agent.tools.services import CustomerServices, utcnow

READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True}


def _write_hints(name: str) -> dict[str, bool]:
    return {
        "readOnlyHint": False,
        "destructiveHint": SPECS[name].destructive,
        "idempotentHint": True,  # with the same request_id
    }


def build_mcp_server(
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    settings: Settings | None = None,
    now: Callable[[], datetime] = utcnow,
) -> FastMCP:
    settings = settings or get_settings()
    if session_factory is None:
        from support_agent.db.session import get_sessionmaker

        session_factory = get_sessionmaker()
    sf = session_factory
    auth = JWTVerifier(
        public_key=settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
        issuer=ISSUER,
        audience=AUDIENCE,
    )
    mcp = FastMCP(
        "Customer support tools",
        instructions="Account tools for the authenticated member.",
        auth=auth,
    )

    def services() -> CustomerServices:
        token = get_access_token()
        if token is None or "sub" not in token.claims or "tenant" not in token.claims:
            raise ToolError("authentication required")
        return CustomerServices(
            sf, tenant_id=str(token.claims["tenant"]), customer_id=str(token.claims["sub"]), now=now
        )

    def key(svc: CustomerServices, tool: str, request_id: str | None, **args: Any) -> str:
        if request_id:
            return f"mcp:{svc.customer_id}:{tool}:{request_id}"
        digest = hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()
        return f"mcp:{svc.customer_id}:{tool}:{digest[:20]}"

    @mcp.tool(annotations=READ_ONLY)
    async def get_profile() -> dict[str, Any]:
        """Plan, account status, class quota, freeze days and open balance."""
        return (await services().get_profile()).compact()

    @mcp.tool(annotations=READ_ONLY)
    async def list_bookings(include_past: bool = False) -> dict[str, Any]:
        """The member's bookings (upcoming by default)."""
        return (await services().list_bookings(include_past=include_past)).compact()

    @mcp.tool(annotations=READ_ONLY)
    async def search_classes(
        title: str | None = None,
        city: str | None = None,
        on_date: date | None = None,
        club: str | None = None,
    ) -> dict[str, Any]:
        """Bookable classes in the next 14 days (club: part of the club name)."""
        svc = services()
        result = await svc.search_classes(title=title, city=city, on_date=on_date, club=club)
        return result.compact()

    @mcp.tool(annotations=READ_ONLY)
    async def list_payments() -> dict[str, Any]:
        """Recent payments."""
        return (await services().list_payments()).compact()

    @mcp.tool(annotations=_write_hints("book_class"))
    async def book_class(item_id: str, request_id: str | None = None) -> dict[str, Any]:
        """Book a class by item_id."""
        svc = services()
        k = key(svc, "book_class", request_id, item_id=item_id)
        return (await svc.book_class(item_id, idempotency_key=k)).compact()

    @mcp.tool(annotations=_write_hints("cancel_booking"))
    async def cancel_booking(booking_id: str, request_id: str | None = None) -> dict[str, Any]:
        """Cancel a booking; late cancellations may cost a fee."""
        svc = services()
        k = key(svc, "cancel_booking", request_id, booking_id=booking_id)
        return (await svc.cancel_booking(booking_id, idempotency_key=k)).compact()

    @mcp.tool(annotations=_write_hints("freeze_membership"))
    async def freeze_membership(
        start_date: date, days: int, request_id: str | None = None
    ) -> dict[str, Any]:
        """Freeze the membership from start_date for a number of days."""
        svc = services()
        k = key(svc, "freeze_membership", request_id, start_date=start_date, days=days)
        return (await svc.freeze_membership(start_date, days, idempotency_key=k)).compact()

    @mcp.tool(annotations=_write_hints("cancel_membership"))
    async def cancel_membership(request_id: str | None = None) -> dict[str, Any]:
        """Cancel the membership at the end of the notice period."""
        svc = services()
        return (
            await svc.cancel_membership(idempotency_key=key(svc, "cancel", request_id))
        ).compact()

    @mcp.tool(annotations=_write_hints("request_refund"))
    async def request_refund(
        payment_id: str, reason: str, amount: Decimal | None = None, request_id: str | None = None
    ) -> dict[str, Any]:
        """Request a refund; the refund policy decides approval or billing review."""
        svc = services()
        k = key(svc, "request_refund", request_id, payment_id=payment_id, amount=amount)
        return (
            await svc.request_refund(payment_id, reason, idempotency_key=k, amount=amount)
        ).compact()

    return mcp


def main() -> None:  # pragma: no cover - manual entry point
    require_private_jwt_secret()
    build_mcp_server().run(transport="http", host="127.0.0.1", port=8765)


if __name__ == "__main__":  # pragma: no cover
    main()
