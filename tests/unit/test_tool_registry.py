"""Tool registry: no customer id exposed to the LLM, flags, idempotency keys, envelope."""

from __future__ import annotations

from typing import Any, cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent.tools.envelope import ErrorCode, ToolResult
from support_agent.tools.registry import SPECS, build_customer_tools, idempotency_key
from support_agent.tools.services import CustomerServices


def services() -> CustomerServices:
    return CustomerServices(
        cast(async_sessionmaker[AsyncSession], None), "pulsefit", "cus_0001", ticket_id="t1"
    )


def test_llm_never_sees_a_customer_argument() -> None:
    for tool in build_customer_tools(services(), "t1", "m1"):
        schema: dict[str, Any] = tool.args_schema.model_json_schema()  # type: ignore[union-attr]
        assert not any("customer" in p for p in schema.get("properties", {})), tool.name


def test_destructive_flags() -> None:
    tools = {t.name: t for t in build_customer_tools(services(), "t1", "m1")}
    assert set(tools) == set(SPECS)
    destructive = {n for n, t in tools.items() if (t.metadata or {}).get("destructive")}
    assert destructive == {"book_class", "cancel_booking", "freeze_membership", "cancel_membership"}
    reads = {n for n, t in tools.items() if not (t.metadata or {}).get("writes")}
    assert "get_profile" in reads
    assert "request_refund" not in reads


def test_idempotency_key_is_normalised_and_scoped() -> None:
    a = idempotency_key("t1", "m1", "cancel_booking", {"booking_id": " BKG_1 "})
    b = idempotency_key("t1", "m1", "cancel_booking", {"booking_id": "bkg_1"})
    c = idempotency_key("t2", "m1", "cancel_booking", {"booking_id": "bkg_1"})
    d = idempotency_key("t1", "m1", "book_class", {"booking_id": "bkg_1"})
    e = idempotency_key("t1", "m2", "cancel_booking", {"booking_id": "bkg_1"})
    assert a == b
    assert len({a, c, d, e}) == 4


def test_envelope_compact_projection() -> None:
    ok = ToolResult.success("done", booking_id="b1")
    assert ok.compact() == {"ok": True, "message": "done", "data": {"booking_id": "b1"}}
    fail = ToolResult.fail(ErrorCode.TOO_LATE, "late")
    assert fail.compact()["error"] == "too_late"
    esc = ToolResult.escalate("needs review", "registered")
    assert esc.compact()["requires_escalation"] is True
