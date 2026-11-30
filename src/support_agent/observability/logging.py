"""Application logging: PII masking on every record (N8) and JSON lines with trace ids.

Inputs are already masked by `preprocess`; the filter is the safety net for everything else
(library messages, exception texts, request data): e-mail addresses, phone numbers, IBANs and card
numbers are masked in the final message before any handler writes it.

JSON lines carry `trace_id` and `ticket_id`. Inside a graph run they come from the run's
metadata (set by the API per turn), so every node and library log line of the turn is linked to
its trace; outside a run (API layer) from `log_context`.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from support_agent.observability.redaction import redact

_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)
_ticket_id: ContextVar[str | None] = ContextVar("ticket_id", default=None)


def log_context(*, trace_id: str | None, ticket_id: str | None) -> None:
    """Bind ids to the current task's context (each API request runs in its own task)."""
    _trace_id.set(trace_id)
    _ticket_id.set(ticket_id)


def current_ids() -> tuple[str | None, str | None]:
    """(trace_id, ticket_id) of the running graph turn, else of the request context."""
    try:
        from langchain_core.runnables.config import var_child_runnable_config

        config = var_child_runnable_config.get() or {}
    except ImportError:  # pragma: no cover - langchain is a hard dependency
        config = {}
    metadata: dict[str, Any] = dict(config.get("metadata") or {})
    trace = metadata.get("trace_id") or _trace_id.get()
    ticket = metadata.get("ticket_id") or _ticket_id.get()
    return trace, ticket


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        masked = redact(message)
        if masked != message or record.args:
            record.msg, record.args = masked, None
        if record.exc_info and record.exc_info[1] is not None and not record.exc_text:
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Structured fields (`extra={"fields": {...}}`) become keys."""

    def format(self, record: logging.LogRecord) -> str:
        trace_id, ticket_id = current_ids()
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": trace_id,
            "ticket_id": ticket_id,
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            out |= {k: v for k, v in fields.items() if v is not None or k not in out}
        else:
            out["message"] = record.getMessage()
        if record.exc_text:
            out["exception"] = record.exc_text
        # the whole line is masked once more: structured fields bypass the message filter
        return redact(json.dumps(out, default=str, ensure_ascii=False))


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Root handler with the redacting filter (idempotent). `fmt`: "json" or "text"."""
    root = logging.getLogger()
    root.setLevel(level)
    if not any(isinstance(f, RedactingFilter) for h in root.handlers for f in h.filters):
        handler = logging.StreamHandler()
        if fmt == "json":
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
            )
        handler.addFilter(RedactingFilter())
        root.addHandler(handler)
