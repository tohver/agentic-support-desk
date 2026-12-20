"""API tests: authentication, customer isolation, streaming format, confirmation, limits."""

from __future__ import annotations

import json
import logging
from datetime import timedelta

import httpx
import jwt
import pytest

from support_agent.api.service import AppServices
from support_agent.config import Settings
from support_agent.graph.deps import utcnow
from support_agent.graph.runner import thread_config
from support_agent.observability.logging import RedactingFilter
from tests.api.conftest import ANNA, BEN, Auth
from tests.graph.fakes import Brain, call, classification, reply
from tests.integration.conftest import upcoming_bookings

ACCOUNT_ACTION = {"issue_type": "bookings", "requires_account_action": True}


async def new_ticket(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    r = await client.post("/tickets", json={}, headers=headers)
    assert r.status_code == 201, r.text
    return str(r.json()["ticket_id"])


def sse_events(body: str) -> list[tuple[str, dict[str, object]]]:
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name = data = None
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = line.split(":", 1)[1].strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


# ------------------------------------------------------------------------------ authentication


async def test_health_and_metrics_need_no_token(client: httpx.AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["database"] == "ok"
    m = await client.get("/metrics")
    assert m.status_code == 200
    assert "support_messages_total" in m.text


@pytest.mark.parametrize("case", ["missing", "garbage", "wrong_secret", "expired", "audience"])
async def test_requests_without_a_valid_token_are_rejected(
    client: httpx.AsyncClient, settings: Settings, auth: Auth, case: str
) -> None:
    now = utcnow()
    claims = {
        "sub": ANNA,
        "tenant": "pulsefit",
        "iss": "pulsefit-channel-adapter",
        "aud": "support-agent",
        "iat": now,
        "exp": now + timedelta(minutes=5),
    }
    secret = settings.jwt_secret.get_secret_value()
    headers: dict[str, str] = {}
    if case == "garbage":
        headers = {"Authorization": "Bearer not-a-jwt"}
    elif case == "wrong_secret":
        token = jwt.encode(claims, "x" * 40, algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
    elif case == "expired":
        headers = auth(ttl=timedelta(seconds=-10))
    elif case == "audience":
        token = jwt.encode(claims | {"aud": "someone-else"}, secret, algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
    r = await client.post("/tickets", json={}, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer")


async def test_the_body_cannot_choose_the_customer(client: httpx.AsyncClient, auth: Auth) -> None:
    r = await client.post("/tickets", json={"customer_id": BEN}, headers=auth(ANNA))
    assert r.status_code == 422  # unknown fields are refused, the identity is the token's


# ------------------------------------------------------------------------------ tickets


async def test_message_answered_and_ticket_readable_by_its_owner(
    client: httpx.AsyncClient, auth: Auth
) -> None:
    ticket = await new_ticket(client, auth())
    r = await client.post(
        f"/tickets/{ticket}/messages",
        json={"text": "How do I freeze my membership?"},
        headers=auth(),
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["outcome"] == "resolved"
    assert body["handled_by"] == "knowledge"
    assert body["citations"]

    t = await client.get(f"/tickets/{ticket}", headers=auth())
    assert t.status_code == 200
    detail = t.json()
    assert detail["status"] == "resolved"
    assert [msg["role"] for msg in detail["messages"]] == ["customer", "agent"]
    assert detail["subject"]
    assert detail["tags"]["handled_by"] == "knowledge"
    listed = await client.get("/tickets", headers=auth())
    assert ticket in {x["ticket_id"] for x in listed.json()}


async def test_sse_stream_sends_progress_then_the_result(
    client: httpx.AsyncClient, auth: Auth
) -> None:
    ticket = await new_ticket(client, auth())
    r = await client.post(
        f"/tickets/{ticket}/messages",
        json={"text": "How do I freeze my membership?"},
        headers=auth() | {"Accept": "text/event-stream"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    names = [n for n, _ in events]
    assert names[-1] == "result"
    assert names.count("result") == 1
    assert {"classifier", "knowledge"} <= {d["node"] for n, d in events if n == "progress"}
    assert events[-1][1]["outcome"] == "resolved"


async def test_another_customer_cannot_see_or_use_a_ticket(
    client: httpx.AsyncClient, auth: Auth
) -> None:
    ticket = await new_ticket(client, auth(ANNA))
    other = auth(BEN)
    assert (await client.get(f"/tickets/{ticket}", headers=other)).status_code == 404
    send = await client.post(f"/tickets/{ticket}/messages", json={"text": "hi"}, headers=other)
    assert send.status_code == 404
    conf = await client.post(f"/tickets/{ticket}/confirm", json={"approved": True}, headers=other)
    assert conf.status_code == 404
    assert ticket not in {
        x["ticket_id"] for x in (await client.get("/tickets", headers=other)).json()
    }
    # an unknown id looks exactly the same
    assert (await client.get("/tickets/tkt_does_not_exist", headers=other)).status_code == 404


# ------------------------------------------------------------------------------ confirmation


async def _pending_cancel(
    client: httpx.AsyncClient, auth: Auth, brain: Brain, sf: object
) -> tuple[str, str, str]:
    booking = (await upcoming_bookings(sf, ANNA))[0]  # type: ignore[arg-type]
    brain.classification = classification(**ACCOUNT_ACTION)
    brain.agent_steps.extend(
        [[call("cancel_booking", booking_id=booking)], [reply("Your class is cancelled.")]]
    )
    ticket = await new_ticket(client, auth())
    r = await client.post(
        f"/tickets/{ticket}/messages", json={"text": "Cancel my next class"}, headers=auth()
    )
    body = r.json()
    assert body["outcome"] == "awaiting_confirmation"
    assert body["confirmation"]["tool"] == "cancel_booking"
    return ticket, booking, str(body["confirmation"]["tool_call_id"])


async def test_confirmation_flow(
    client: httpx.AsyncClient, auth: Auth, brain: Brain, sf: object
) -> None:
    ticket, booking, call_id = await _pending_cancel(client, auth, brain, sf)
    busy = await client.post(f"/tickets/{ticket}/messages", json={"text": "?"}, headers=auth())
    assert busy.status_code == 409  # answer the pending confirmation first
    wrong = await client.post(
        f"/tickets/{ticket}/confirm",
        json={"approved": True, "tool_call_id": "other"},
        headers=auth(),
    )
    assert wrong.status_code == 409
    ok = await client.post(
        f"/tickets/{ticket}/confirm",
        json={"approved": True, "tool_call_id": call_id},
        headers=auth(),
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["outcome"] == "resolved"
    assert booking not in await upcoming_bookings(sf, ANNA)  # type: ignore[arg-type]
    again = await client.post(f"/tickets/{ticket}/confirm", json={"approved": True}, headers=auth())
    assert again.status_code == 409


async def test_expired_confirmation_is_declined(
    client: httpx.AsyncClient, auth: Auth, brain: Brain, sf: object, services: AppServices
) -> None:
    ticket, booking, _ = await _pending_cancel(client, auth, brain, sf)
    brain.agent_steps.append([reply("Okay, I kept your booking.", outcome="needs_info")])
    services.now = lambda: utcnow() + timedelta(hours=1)  # the customer answers too late
    r = await client.post(f"/tickets/{ticket}/confirm", json={"approved": True}, headers=auth())
    assert r.status_code == 410
    assert "expired" in r.json()["detail"]
    assert booking in await upcoming_bookings(sf, ANNA)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ limits


async def test_rate_limit_per_customer(
    client: httpx.AsyncClient, auth: Auth, services: AppServices
) -> None:
    services.limiter.per_minute = 2
    assert (await client.post("/tickets", json={}, headers=auth(ANNA))).status_code == 201
    assert (await client.post("/tickets", json={}, headers=auth(ANNA))).status_code == 201
    third = await client.post("/tickets", json={}, headers=auth(ANNA))
    assert third.status_code == 429
    assert int(third.headers["retry-after"]) >= 1
    # another customer has their own budget
    assert (await client.post("/tickets", json={}, headers=auth(BEN))).status_code == 201


async def test_message_size_is_limited(
    client: httpx.AsyncClient, auth: Auth, services: AppServices
) -> None:
    ticket = await new_ticket(client, auth())
    empty = await client.post(f"/tickets/{ticket}/messages", json={"text": ""}, headers=auth())
    assert empty.status_code == 422
    too_long = "x" * (services.settings.max_message_chars + 1)
    r = await client.post(f"/tickets/{ticket}/messages", json={"text": too_long}, headers=auth())
    assert r.status_code == 422


async def test_retried_message_is_not_processed_twice(
    client: httpx.AsyncClient, auth: Auth, brain: Brain
) -> None:
    ticket = await new_ticket(client, auth())
    body = {"text": "How do I freeze my membership?", "message_id": "client-msg-1"}
    first = await client.post(f"/tickets/{ticket}/messages", json=body, headers=auth())
    second = await client.post(f"/tickets/{ticket}/messages", json=body, headers=auth())
    replay = second.json()
    assert first.json() | {"trace_id": None} == replay  # same result, no new run (no new trace)
    assert brain.called("TicketClassification") == 1


async def test_busy_ticket_rejects_a_second_message(
    client: httpx.AsyncClient, auth: Auth, services: AppServices
) -> None:
    ticket = await new_ticket(client, auth())
    lock = services._locks.setdefault(ticket, __import__("asyncio").Lock())
    async with lock:
        r = await client.post(f"/tickets/{ticket}/messages", json={"text": "hi?"}, headers=auth())
    assert r.status_code == 409


async def test_logs_do_not_contain_personal_data(
    client: httpx.AsyncClient, auth: Auth, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.handler.addFilter(RedactingFilter())
    caplog.set_level(logging.INFO)
    ticket = await new_ticket(client, auth())
    text = "My e-mail is anna.k@example.com and my phone +49 170 1234567, how do I freeze?"
    r = await client.post(f"/tickets/{ticket}/messages", json={"text": text}, headers=auth())
    assert r.status_code == 200
    assert caplog.text  # the graph logged its decisions
    assert "anna.k@example.com" not in caplog.text
    assert "1234567" not in caplog.text


async def test_stored_data_does_not_contain_personal_data(
    client: httpx.AsyncClient, auth: Auth, services: AppServices
) -> None:
    body = {"subject": "Write to anna.k@example.com"}
    ticket = (await client.post("/tickets", json=body, headers=auth())).json()["ticket_id"]
    text = "My e-mail is anna.k@example.com, how do I freeze?"
    await client.post(f"/tickets/{ticket}/messages", json={"text": text}, headers=auth())
    stored = (await client.get(f"/tickets/{ticket}", headers=auth())).json()
    assert stored["subject"] == "Write to [EMAIL]"
    history = [s async for s in services.graph.aget_state_history(thread_config(ticket))]
    assert history
    assert "anna.k@example.com" not in repr(history) + repr(stored)


def test_redacting_filter_masks_arguments_and_exceptions() -> None:
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "mail %s", ("a@b.de",), None)
    try:
        raise ValueError("card 4111 1111 1111 1111")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    RedactingFilter().filter(record)
    assert record.getMessage() == "mail [EMAIL]"
    assert record.exc_text is not None
    assert "4111" not in record.exc_text


async def test_turn_metrics_and_trace_id(client: httpx.AsyncClient, auth: Auth) -> None:
    ticket = await new_ticket(client, auth())
    r = await client.post(
        f"/tickets/{ticket}/messages", json={"text": "How do I freeze?"}, headers=auth()
    )
    trace_id = r.json()["trace_id"]
    assert len(trace_id) == 32  # W3C / Langfuse format; also in every log line of the turn
    text = (await client.get("/metrics")).text
    assert 'support_node_seconds_count{node="knowledge"} 1.0' in text
    assert "support_first_event_seconds_count 1.0" in text
    assert 'support_turn_seconds_count{handled_by="knowledge"} 1.0' in text
