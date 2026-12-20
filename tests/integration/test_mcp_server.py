"""MCP client against the FastMCP server over Streamable HTTP (in-process ASGI), with JWT auth."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

import httpx2
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.auth import issue_token
from support_agent.tools.mcp_server import build_mcp_server
from tests.integration.conftest import ANNA, BEN, TENANT, find_item, upcoming_bookings


@asynccontextmanager
async def mcp_client(
    sf: async_sessionmaker[AsyncSession], token: str | None
) -> AsyncIterator[Client[Any]]:
    app = build_mcp_server(sf).http_app(path="/mcp", json_response=True, stateless_http=True)

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **kwargs: Any,
    ) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://mcp.test",
            headers=headers,
            timeout=timeout,
            auth=auth,
            **kwargs,
        )

    transport = StreamableHttpTransport(
        "http://mcp.test/mcp", auth=token, httpx_client_factory=factory
    )
    async with app.router.lifespan_context(app), Client(transport) as client:
        yield client


async def assert_unauthorized(sf: async_sessionmaker[AsyncSession], token: str | None) -> None:
    """The HTTP boundary itself must refuse the request (the MCP client hides the status)."""
    app = build_mcp_server(sf).http_app(path="/mcp", json_response=True, stateless_http=True)
    headers = {"Accept": "application/json, text/event-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://t") as http,
    ):
        response = await http.post("/mcp", json=body, headers=headers)
    assert response.status_code == 401
    assert "Bearer" in response.headers.get("www-authenticate", "")


async def test_lists_tools_without_customer_arguments(sf: async_sessionmaker[AsyncSession]) -> None:
    async with mcp_client(sf, issue_token(ANNA, TENANT)) as client:
        tools = await client.list_tools()
    names = {t.name for t in tools}
    assert {"get_profile", "book_class", "cancel_booking", "request_refund"} <= names
    for tool in tools:
        props = set(tool.input_schema.get("properties", {}))
        assert not any("customer" in p for p in props), tool.name
    destructive = {t.name for t in tools if t.annotations and t.annotations.destructive_hint}
    assert {"cancel_booking", "cancel_membership", "freeze_membership"} <= destructive


async def test_identity_comes_from_token(sf: async_sessionmaker[AsyncSession]) -> None:
    async with mcp_client(sf, issue_token(ANNA, TENANT)) as client:
        anna = await client.call_tool("get_profile", {})
    async with mcp_client(sf, issue_token(BEN, TENANT)) as client:
        ben = await client.call_tool("get_profile", {})
    assert anna.structured_content is not None
    assert ben.structured_content is not None
    assert anna.structured_content["data"]["plan"] == "Premium"
    assert ben.structured_content["data"]["plan"] == "Basic"


async def test_write_tool_is_idempotent_with_request_id(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    async with mcp_client(sf, issue_token(BEN, TENANT)) as client:
        found = await client.call_tool("search_classes", {"title": "Yoga"})
        assert found.structured_content is not None
        item = next(c for c in found.structured_content["data"]["classes"] if c["spots_left"])
        args = {"item_id": item["item_id"], "request_id": "req-1"}
        first = await client.call_tool("book_class", args)
        second = await client.call_tool("book_class", args)
    assert first.structured_content is not None
    assert second.structured_content is not None
    assert first.structured_content["ok"] is True
    assert second.structured_content.get("replayed") is True


async def test_class_can_be_booked_again_without_request_id(
    sf: async_sessionmaker[AsyncSession],
) -> None:
    item = await find_item(sf, max_tier=1, exclude_customer=BEN, after=timedelta(days=1))
    async with mcp_client(sf, issue_token(BEN, TENANT)) as client:
        first = await client.call_tool("book_class", {"item_id": item.id})
        assert first.structured_content is not None
        booking = first.structured_content["data"]["booking_id"]
        await client.call_tool("cancel_booking", {"booking_id": booking})
        assert booking not in await upcoming_bookings(sf, BEN)
        again = await client.call_tool("book_class", {"item_id": item.id})
        twice = await client.call_tool("book_class", {"item_id": item.id})
    assert again.structured_content is not None
    assert again.structured_content["ok"] is True
    assert "replayed" not in again.structured_content
    assert twice.structured_content is not None
    assert twice.structured_content["error"] == "conflict"  # the business rule, not the key


async def test_rejects_missing_token(sf: async_sessionmaker[AsyncSession]) -> None:
    await assert_unauthorized(sf, None)


async def test_rejects_forged_token(sf: async_sessionmaker[AsyncSession]) -> None:
    import jwt

    forged = jwt.encode(
        {"sub": ANNA, "tenant": TENANT}, "a-wrong-secret-that-is-long-enough-123", "HS256"
    )
    await assert_unauthorized(sf, forged)
