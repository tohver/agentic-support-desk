"""Idempotent loader for data/seed/*.jsonl.

Timestamps in the seed files are relative to the anchor in `_meta.json`. They are moved by whole
days so that the anchor falls on the load date, and their clock time is read as local time of the
tenant's zone (`policy.timezone`): a class at 07:00 in the files starts at 07:00 local time,
whenever the data is loaded and whatever the daylight-saving offset. Rows are upserted by primary
key (messages by `(ticket_id, channel_message_id)`, documents by `(tenant_id, slug)`), so loading
twice never duplicates anything.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

from sqlalchemy import Integer, Table, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from support_agent.config import PROJECT_ROOT
from support_agent.db import models as m

SEED_DIR = PROJECT_ROOT / "data" / "seed"
DATE_FIELDS = {
    "created_at",
    "started_at",
    "current_period_start",
    "current_period_end",
    "frozen_until",
    "freeze_starts_at",
    "cancels_at",
    "starts_at",
    "cancelled_at",
    "closed_at",
}
DECIMAL_FIELDS = {"monthly_price", "price", "amount", "refunded_amount"}

# (seed file, model) in foreign-key order
TABLES: list[tuple[str, type[m.Base]]] = [
    ("tenants", m.Tenant),
    ("plans", m.Plan),
    ("clubs", m.Club),
    ("customers", m.Customer),
    ("subscriptions", m.Subscription),
    ("bookable_items", m.BookableItem),
    ("bookings", m.Booking),
    ("payments", m.Payment),
    ("refund_requests", m.RefundRequest),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass(frozen=True)
class TimeShift:
    """Whole days to add, and the zone whose local clock the seed times are written in."""

    days: int
    zone: ZoneInfo

    def apply(self, value: datetime) -> datetime:
        wall = (value + timedelta(days=self.days)).replace(tzinfo=None)
        return wall.replace(tzinfo=self.zone).astimezone(UTC)


def seed_zone(seed_dir: Path) -> ZoneInfo:
    tenants = read_jsonl(seed_dir / "tenants.jsonl")
    name = (tenants[0].get("policy") or {}).get("timezone", "UTC") if tenants else "UTC"
    return ZoneInfo(str(name))


def time_shift(seed_dir: Path, now: datetime | None = None) -> TimeShift:
    meta = json.loads((seed_dir / "_meta.json").read_text(encoding="utf-8"))
    anchor = datetime.fromisoformat(meta["anchor"])
    zone = seed_zone(seed_dir)
    today = (now or datetime.now(UTC)).astimezone(zone).date()
    return TimeShift((today - anchor.date()).days, zone)


def _convert(row: dict[str, Any], shift: TimeShift, columns: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key not in columns:
            continue
        if key in DATE_FIELDS and isinstance(value, str):
            value = shift.apply(datetime.fromisoformat(value))
        elif key in DECIMAL_FIELDS and value is not None:
            value = Decimal(str(value))
        out[key] = value
    return out


async def _upsert(
    conn: AsyncConnection, model: type[m.Base], rows: list[dict[str, Any]], conflict: list[str]
) -> None:
    if not rows:
        return
    table = cast("Table", model.__table__)
    for start in range(0, len(rows), 500):
        batch = rows[start : start + 500]
        stmt = insert(table).values(batch)
        update_cols = {c: stmt.excluded[c] for c in batch[0] if c not in conflict}
        stmt = (
            stmt.on_conflict_do_update(index_elements=conflict, set_=update_cols)
            if update_cols
            else stmt.on_conflict_do_nothing(index_elements=conflict)
        )
        await conn.execute(stmt)


async def reset(conn: AsyncConnection) -> None:
    await conn.execute(
        text(
            "TRUNCATE app.tenants, app.clubs, app.plans, app.customers, app.subscriptions, "
            "app.bookable_items, app.bookings, app.payments, app.refund_requests, app.tickets, "
            "app.ticket_messages, app.ticket_metadata, app.action_log, kb.documents, kb.chunks, "
            "kb.index_meta CASCADE"
        )
    )


async def load_seed(
    engine: AsyncEngine,
    seed_dir: Path = SEED_DIR,
    *,
    reset_first: bool = False,
    now: datetime | None = None,
) -> dict[str, int]:
    shift = time_shift(seed_dir, now)
    counts: dict[str, int] = {}
    async with engine.begin() as conn:
        if reset_first:
            await reset(conn)
        for name, model in TABLES:
            columns = {c.name for c in model.__table__.columns}
            rows = [_convert(r, shift, columns) for r in read_jsonl(seed_dir / f"{name}.jsonl")]
            await _upsert(conn, model, rows, ["id"])
            counts[name] = len(rows)

        # tickets + messages + metadata
        tickets = read_jsonl(seed_dir / "tickets.jsonl")
        t_cols = {c.name for c in m.Ticket.__table__.columns}
        await _upsert(conn, m.Ticket, [_convert(t, shift, t_cols) for t in tickets], ["id"])
        msgs = [
            {
                **_convert(msg, shift, {"role", "content", "channel_message_id", "created_at"}),
                "ticket_id": t["id"],
            }
            for t in tickets
            for msg in t.get("messages", [])
        ]
        await _upsert(conn, m.TicketMessage, msgs, ["ticket_id", "channel_message_id"])
        meta = [
            {"ticket_id": t["id"], "key": k, "value": str(v)}
            for t in tickets
            for k, v in t.get("metadata", {}).items()
        ]
        await _upsert(conn, m.TicketMetadata, meta, ["ticket_id", "key"])
        counts["tickets"] = len(tickets)
        counts["ticket_messages"] = len(msgs)

        # knowledge-base documents: bump version when the content changes
        docs = read_jsonl(seed_dir / "kb_articles.jsonl")
        for d in docs:
            content_hash = hashlib.sha256(d["content"].encode()).hexdigest()
            stmt = insert(m.Document).values(
                tenant_id=d["tenant_id"],
                slug=d["slug"],
                title=d["title"],
                category=d["category"],
                tags=d["tags"],
                language=d["language"],
                audience=d["audience"],
                content=d["content"],
                content_hash=content_hash,
            )
            changed = m.Document.content_hash != stmt.excluded.content_hash
            stmt = stmt.on_conflict_do_update(
                index_elements=["tenant_id", "slug"],
                set_={
                    "title": stmt.excluded.title,
                    "category": stmt.excluded.category,
                    "tags": stmt.excluded.tags,
                    "content": stmt.excluded.content,
                    "content_hash": stmt.excluded.content_hash,
                    "deleted_at": None,
                    "version": m.Document.version + changed.cast(Integer),
                    "updated_at": func.now(),
                },
            )
            await conn.execute(stmt)
        counts["kb_documents"] = len(docs)
        # documents removed from the seed are soft-deleted
        slugs = [d["slug"] for d in docs]
        if slugs:
            await conn.execute(
                update(m.Document)
                .where(m.Document.slug.not_in(slugs), m.Document.deleted_at.is_(None))
                .values(deleted_at=func.now())
            )
    return counts


async def table_counts(engine: AsyncEngine) -> dict[str, int]:
    out: dict[str, int] = {}
    models: list[type[m.Base]] = [mdl for _, mdl in TABLES]
    models += [m.Ticket, m.TicketMessage, m.TicketMetadata, m.Document]
    async with engine.connect() as conn:
        for model in models:
            table = cast("Table", model.__table__)
            n = await conn.scalar(select(func.count()).select_from(table))
            out[table.name] = int(n or 0)
    return out
