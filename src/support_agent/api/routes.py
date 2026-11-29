"""HTTP endpoints. Message and confirmation return JSON, or Server-Sent Events when the client
sends `Accept: text/event-stream` (events: `progress`, then `result`; `expired` or `error`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from sse_starlette import EventSourceResponse

from support_agent.api.schemas import (
    Confirm,
    CreateTicket,
    ExpiredConfirmation,
    MessageOut,
    SendMessage,
    TicketCreated,
    TicketOut,
    TicketSummary,
)
from support_agent.api.security import Customer, LimitedCustomer
from support_agent.api.service import (
    AppServices,
    ConfirmationExpiredError,
    Event,
    InvalidRequestError,
    TicketConflictError,
    TicketNotFoundError,
)
from support_agent.graph.runner import TurnResult

router = APIRouter()

NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"description": "No such ticket for this customer"}
}


def services(request: Request) -> AppServices:
    svc: AppServices = request.app.state.services
    return svc


def http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, TicketNotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, "ticket not found")
    if isinstance(exc, InvalidRequestError):
        return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))
    return HTTPException(status.HTTP_409_CONFLICT, str(exc))


async def respond(request: Request, events: AsyncIterator[Event]) -> Response:
    """JSON (the final result) or SSE. Checks that fail before the first event are HTTP errors."""
    try:
        first = await anext(events)
    except (TicketNotFoundError, InvalidRequestError, TicketConflictError) as exc:
        raise http_error(exc) from exc
    except ConfirmationExpiredError as exc:
        return expired_response(exc)

    if "text/event-stream" not in request.headers.get("accept", ""):
        last = first
        try:
            async for event in events:
                last = event
        except ConfirmationExpiredError as exc:
            return expired_response(exc)
        return JSONResponse(last[1])

    async def stream() -> AsyncIterator[dict[str, Any]]:
        yield {"event": first[0], "data": json.dumps(first[1])}
        try:
            async for name, data in events:
                yield {"event": name, "data": json.dumps(data)}
        except ConfirmationExpiredError as exc:
            body = ExpiredConfirmation(detail=str(exc), result=exc.result)
            yield {"event": "expired", "data": body.model_dump_json()}
        except Exception:  # the graph handles model errors; this is the last resort
            yield {"event": "error", "data": json.dumps({"detail": "internal error"})}
            raise

    return EventSourceResponse(stream(), ping=15)


def expired_response(exc: ConfirmationExpiredError) -> JSONResponse:
    body = ExpiredConfirmation(detail=str(exc), result=exc.result)
    return JSONResponse(body.model_dump(mode="json"), status_code=status.HTTP_410_GONE)


# ---------------------------------------------------------------------- tickets


@router.post("/tickets", status_code=status.HTTP_201_CREATED, response_model=TicketCreated)
async def create_ticket(
    request: Request, body: CreateTicket, who: LimitedCustomer
) -> TicketCreated:
    ticket_id = await services(request).create_ticket(who, body.channel, body.subject)
    return TicketCreated(ticket_id=ticket_id, status="open")


@router.get("/tickets", response_model=list[TicketSummary])
async def list_tickets(request: Request, who: Customer) -> list[TicketSummary]:
    rows = await services(request).list_tickets(who)
    return [
        TicketSummary(
            ticket_id=r.id, status=r.status.value, subject=r.subject, updated_at=r.updated_at
        )
        for r in rows
    ]


@router.get("/tickets/{ticket_id}", response_model=TicketOut, responses=NOT_FOUND)
async def get_ticket(request: Request, ticket_id: str, who: Customer) -> TicketOut:
    try:
        row, messages, tags, pending = await services(request).ticket_details(who, ticket_id)
    except TicketNotFoundError as exc:
        raise http_error(exc) from exc
    return TicketOut(
        ticket_id=row.id,
        status=row.status.value,
        subject=row.subject,
        channel=row.channel,
        created_at=row.created_at,
        updated_at=row.updated_at,
        messages=[
            MessageOut(role=msg.role.value, content=msg.content, created_at=msg.created_at)
            for msg in messages
        ],
        tags=tags,
        pending_confirmation=pending,
    )


@router.post(
    "/tickets/{ticket_id}/messages",
    response_model=TurnResult,
    responses={**NOT_FOUND, 409: {"description": "Busy, or a confirmation is pending"}},
)
async def send_message(
    request: Request, ticket_id: str, body: SendMessage, who: LimitedCustomer
) -> Response:
    events = services(request).message_events(who, ticket_id, body.text, body.message_id)
    return await respond(request, events)


@router.post(
    "/tickets/{ticket_id}/confirm",
    response_model=TurnResult,
    responses={
        **NOT_FOUND,
        409: {"description": "No confirmation pending, or another action is pending"},
        410: {"model": ExpiredConfirmation, "description": "Too late: the action was declined"},
    },
)
async def confirm_action(
    request: Request, ticket_id: str, body: Confirm, who: LimitedCustomer
) -> Response:
    events = services(request).confirm_events(who, ticket_id, body.approved, body.tool_call_id)
    return await respond(request, events)


# ---------------------------------------------------------------------- operations


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    svc = services(request)
    try:
        async with svc.session_factory() as session:
            await session.execute(text("select 1"))
        database = "ok"
    except Exception:
        database = "unavailable"
    body = {
        "status": "ok" if database == "ok" else "degraded",
        "database": database,
        "model_profile": svc.settings.model_profile.value,
        "memory": svc.settings.memory_enabled,
    }
    return JSONResponse(body, status_code=200 if database == "ok" else 503)


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    return Response(
        generate_latest(services(request).metrics.registry), media_type=CONTENT_TYPE_LATEST
    )
