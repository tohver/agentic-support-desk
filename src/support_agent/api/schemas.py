"""Request and response bodies of the API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from support_agent.graph.nodes.account import ConfirmationRequest
from support_agent.graph.runner import TurnResult


class CreateTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: Literal["chat", "app", "email"] = "chat"
    subject: str | None = Field(None, max_length=200)


class TicketCreated(BaseModel):
    ticket_id: str
    status: str


class SendMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    message_id: str | None = Field(
        None,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.:-]+$",
        description="client id of the message; a retry with the same id is not processed twice",
    )


class Confirm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    tool_call_id: str | None = Field(
        None, description="the action being answered; rejected if another one is pending"
    )


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: datetime


class TicketOut(BaseModel):
    ticket_id: str
    status: str
    subject: str | None
    channel: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]
    tags: dict[str, str]
    pending_confirmation: ConfirmationRequest | None


class TicketSummary(BaseModel):
    ticket_id: str
    status: str
    subject: str | None
    updated_at: datetime


class ExpiredConfirmation(BaseModel):
    detail: str
    result: TurnResult
