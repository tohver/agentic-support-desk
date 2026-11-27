"""Structured tool result: tools never raise, they return this envelope."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ErrorCode(StrEnum):
    NOT_FOUND = "not_found"
    NOT_ALLOWED = "not_allowed"  # business rule forbids it
    INVALID_ARGUMENT = "invalid_argument"
    LIMIT_REACHED = "limit_reached"
    TOO_LATE = "too_late"
    ACCOUNT_STATE = "account_state"  # paused / blocked / cancelled / past due
    CONFLICT = "conflict"  # already done / duplicate
    INTERNAL = "internal_error"


class ToolResult(BaseModel):
    ok: bool
    message: str = Field(description="customer-safe explanation of what happened")
    error: ErrorCode | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    requires_escalation: bool = False
    escalation_reason: str | None = None
    replayed: bool = Field(default=False, description="idempotent replay of an earlier call")

    @classmethod
    def success(cls, message: str, **data: Any) -> ToolResult:
        return cls(ok=True, message=message, data=data)

    @classmethod
    def fail(cls, error: ErrorCode, message: str, **data: Any) -> ToolResult:
        return cls(ok=False, error=error, message=message, data=data)

    @classmethod
    def escalate(cls, reason: str, message: str, **data: Any) -> ToolResult:
        return cls(
            ok=True, message=message, data=data, requires_escalation=True, escalation_reason=reason
        )

    def compact(self) -> dict[str, Any]:
        """Projection sent to the LLM: drops empty fields."""
        return self.model_dump(mode="json", exclude_defaults=True, exclude={"replayed"}) | (
            {"replayed": True} if self.replayed else {}
        )
