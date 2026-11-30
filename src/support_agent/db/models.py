"""SQLAlchemy models: schema `app` (business data, tickets, action log) and `kb` (knowledge)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    Boolean,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from support_agent.config import get_settings

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

EMBEDDING_DIMENSIONS = get_settings().embedding_dimensions


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)
    type_annotation_map = {dict[str, Any]: JSONB}


def _enum(cls: type[StrEnum], name: str) -> Enum:
    return Enum(cls, name=name, schema="app", values_callable=lambda e: [m.value for m in e])


# --- enums ---------------------------------------------------------------------------------


class CustomerStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"  # membership frozen
    BLOCKED = "blocked"  # e.g. payment fraud, conduct
    CANCELLED = "cancelled"


class SubscriptionStatus(StrEnum):
    ACTIVE = "active"
    FROZEN = "frozen"
    PAST_DUE = "past_due"
    CANCELLED = "cancelled"


class BookingStatus(StrEnum):
    BOOKED = "booked"
    CANCELLED = "cancelled"
    LATE_CANCELLED = "late_cancelled"
    ATTENDED = "attended"
    NO_SHOW = "no_show"


class PaymentStatus(StrEnum):
    PAID = "paid"
    FAILED = "failed"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"


class RefundStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"


class TicketStatus(StrEnum):
    OPEN = "open"
    AWAITING_CUSTOMER = "awaiting_customer"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class MessageRole(StrEnum):
    CUSTOMER = "customer"
    AGENT = "agent"
    HUMAN = "human"
    SYSTEM = "system"


class ActionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    REJECTED = "rejected"  # business rule said no
    FAILED = "failed"


# --- schema app ----------------------------------------------------------------------------


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Tenant(TimestampMixin, Base):
    __tablename__ = "tenants"
    __table_args__ = {"schema": "app"}

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    # Business rules as data (cancellation windows, fees, limits) so nothing is hard-coded.
    policy: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Customer-facing response time frames per priority, used by escalation templates.
    escalation_sla: Mapped[dict[str, Any]] = mapped_column(default=dict)


class Club(Base):
    __tablename__ = "clubs"
    __table_args__ = {"schema": "app"}

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    city: Mapped[str] = mapped_column(String(80))
    is_partner: Mapped[bool] = mapped_column(Boolean, default=False)
    opening_hours: Mapped[str] = mapped_column(String(120))


class Plan(Base):
    __tablename__ = "plans"
    __table_args__ = (UniqueConstraint("tenant_id", "code"), {"schema": "app"})

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"))
    code: Mapped[str] = mapped_column(String(30))
    name: Mapped[str] = mapped_column(String(80))
    tier: Mapped[int] = mapped_column(Integer)  # 1 = lowest
    monthly_price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    currency: Mapped[str] = mapped_column(String(3), default="EUR")
    monthly_class_quota: Mapped[int | None] = mapped_column(Integer)  # None = unlimited
    guest_passes_per_month: Mapped[int] = mapped_column(Integer, default=0)
    freeze_days_per_year: Mapped[int] = mapped_column(Integer, default=0)
    partner_club_access: Mapped[bool] = mapped_column(Boolean, default=False)


class Customer(TimestampMixin, Base):
    __tablename__ = "customers"
    __table_args__ = (UniqueConstraint("tenant_id", "email"), {"schema": "app"})

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"), index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(200))
    phone: Mapped[str | None] = mapped_column(String(40))
    home_club_id: Mapped[str | None] = mapped_column(ForeignKey("app.clubs.id"))
    status: Mapped[CustomerStatus] = mapped_column(_enum(CustomerStatus, "customer_status"))
    status_reason: Mapped[str | None] = mapped_column(String(200))
    language: Mapped[str] = mapped_column(String(5), default="en")
    marketing_opt_in: Mapped[bool] = mapped_column(Boolean, default=False)

    subscriptions: Mapped[list[Subscription]] = relationship(back_populates="customer")


class Subscription(TimestampMixin, Base):
    __tablename__ = "subscriptions"
    __table_args__ = {"schema": "app"}

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("app.customers.id"), index=True)
    plan_id: Mapped[str] = mapped_column(ForeignKey("app.plans.id"))
    status: Mapped[SubscriptionStatus] = mapped_column(
        _enum(SubscriptionStatus, "subscription_status")
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    current_period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    current_period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    classes_used_this_period: Mapped[int] = mapped_column(Integer, default=0)
    freeze_days_used_this_year: Mapped[int] = mapped_column(Integer, default=0)
    freeze_starts_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    frozen_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    auto_renew: Mapped[bool] = mapped_column(Boolean, default=True)
    cancel_at_period_end: Mapped[bool] = mapped_column(Boolean, default=False)
    cancels_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    customer: Mapped[Customer] = relationship(back_populates="subscriptions")
    plan: Mapped[Plan] = relationship()


class BookableItem(Base):
    """A scheduled class session (or other bookable slot) at a club."""

    __tablename__ = "bookable_items"
    __table_args__ = (Index(None, "tenant_id", "starts_at"), {"schema": "app"})

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"))
    club_id: Mapped[str] = mapped_column(ForeignKey("app.clubs.id"))
    kind: Mapped[str] = mapped_column(String(30))  # class | personal_training | sauna
    title: Mapped[str] = mapped_column(String(120))
    instructor: Mapped[str | None] = mapped_column(String(80))
    starts_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_min: Mapped[int] = mapped_column(Integer)
    capacity: Mapped[int] = mapped_column(Integer)
    booked_count: Mapped[int] = mapped_column(Integer, default=0)
    min_plan_tier: Mapped[int] = mapped_column(Integer, default=1)
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("0"))

    club: Mapped[Club] = relationship()


class Booking(TimestampMixin, Base):
    __tablename__ = "bookings"
    __table_args__ = (Index(None, "customer_id", "status"), {"schema": "app"})

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("app.customers.id"))
    item_id: Mapped[str] = mapped_column(ForeignKey("app.bookable_items.id"))
    status: Mapped[BookingStatus] = mapped_column(_enum(BookingStatus, "booking_status"))
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    item: Mapped[BookableItem] = relationship()


class Payment(TimestampMixin, Base):
    __tablename__ = "payments"
    __table_args__ = {"schema": "app"}

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("app.customers.id"), index=True)
    kind: Mapped[str] = mapped_column(String(30))  # membership | personal_training | fee | shop
    description: Mapped[str] = mapped_column(String(200))
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    refunded_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("0"))
    currency: Mapped[str] = mapped_column(String(3), default="EUR")
    status: Mapped[PaymentStatus] = mapped_column(_enum(PaymentStatus, "payment_status"))
    method: Mapped[str] = mapped_column(String(20))  # card | sepa | paypal


class RefundRequest(TimestampMixin, Base):
    __tablename__ = "refund_requests"
    __table_args__ = {"schema": "app"}

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    customer_id: Mapped[str] = mapped_column(ForeignKey("app.customers.id"), index=True)
    payment_id: Mapped[str] = mapped_column(ForeignKey("app.payments.id"))
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[RefundStatus] = mapped_column(_enum(RefundStatus, "refund_status"))
    decided_reason: Mapped[str | None] = mapped_column(String(200))


class Ticket(TimestampMixin, Base):
    __tablename__ = "tickets"
    __table_args__ = (Index(None, "tenant_id", "customer_id", "created_at"), {"schema": "app"})

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"))
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("app.customers.id"))
    channel: Mapped[str] = mapped_column(String(20))  # chat | email | app
    subject: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[TicketStatus] = mapped_column(_enum(TicketStatus, "ticket_status"))
    platform_urgency: Mapped[str] = mapped_column(String(10), default="normal")
    language: Mapped[str] = mapped_column(String(5), default="en")
    summary: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    messages: Mapped[list[TicketMessage]] = relationship(
        back_populates="ticket", order_by="TicketMessage.created_at"
    )
    meta: Mapped[list[TicketMetadata]] = relationship()


class TicketMessage(TimestampMixin, Base):
    __tablename__ = "ticket_messages"
    __table_args__ = (UniqueConstraint("ticket_id", "channel_message_id"), {"schema": "app"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("app.tickets.id", ondelete="CASCADE"))
    role: Mapped[MessageRole] = mapped_column(_enum(MessageRole, "message_role"))
    content: Mapped[str] = mapped_column(Text)
    channel_message_id: Mapped[str] = mapped_column(String(80))

    ticket: Mapped[Ticket] = relationship(back_populates="messages")


class TicketMetadata(Base):
    """Key/value tags with replace semantics (one value per key)."""

    __tablename__ = "ticket_metadata"
    __table_args__ = {"schema": "app"}

    ticket_id: Mapped[str] = mapped_column(
        ForeignKey("app.tickets.id", ondelete="CASCADE"), primary_key=True
    )
    key: Mapped[str] = mapped_column(String(60), primary_key=True)
    value: Mapped[str] = mapped_column(Text)


class ActionLog(TimestampMixin, Base):
    """Every tool write, idempotent by key, with before/after values."""

    __tablename__ = "action_log"
    __table_args__ = (Index(None, "customer_id", "created_at"), {"schema": "app"})

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"))
    customer_id: Mapped[str] = mapped_column(ForeignKey("app.customers.id"))
    ticket_id: Mapped[str | None] = mapped_column(String(40))
    tool: Mapped[str] = mapped_column(String(60))
    idempotency_key: Mapped[str] = mapped_column(String(200), unique=True)
    status: Mapped[ActionStatus] = mapped_column(_enum(ActionStatus, "action_status"))
    args: Mapped[dict[str, Any]] = mapped_column(default=dict)
    before: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    after: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    result: Mapped[dict[str, Any]] = mapped_column(default=dict)


# --- schema kb -----------------------------------------------------------------------------


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("tenant_id", "slug"),
        Index(None, "tenant_id", "category"),
        {"schema": "kb"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("app.tenants.id"))
    slug: Mapped[str] = mapped_column(String(120))
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(40))
    tags: Mapped[list[str]] = mapped_column(ARRAY(String(40)), default=list)
    language: Mapped[str] = mapped_column(String(5), default="en")
    audience: Mapped[str] = mapped_column(String(20), default="customer")
    version: Mapped[int] = mapped_column(Integer, default=1)
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "ordinal"),
        Index(None, "tenant_id", "category"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        {"schema": "kb"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("kb.documents.id", ondelete="CASCADE"))
    tenant_id: Mapped[str] = mapped_column(String(40))
    category: Mapped[str] = mapped_column(String(40))
    ordinal: Mapped[int] = mapped_column(Integer)
    section_path: Mapped[str] = mapped_column(String(300))
    parent_section: Mapped[str] = mapped_column(Text)  # full section text for parent expansion
    text: Mapped[str] = mapped_column(Text)
    contextual_header: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[Any] = mapped_column(HALFVEC(EMBEDDING_DIMENSIONS), nullable=True)
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', coalesce(contextual_header, '')), 'A') || "
            "setweight(to_tsvector('english', text), 'B')",
            persisted=True,
        ),
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexMeta(Base):
    """Identity of the embedding model the vectors were built with (refuse mismatched queries)."""

    __tablename__ = "index_meta"
    __table_args__ = {"schema": "kb"}

    tenant_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    embedding_identity: Mapped[str] = mapped_column(String(200))
    kb_version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")


class LexemeStat(Base):
    """Document frequency of each full-text lexeme (`ts_stat`), refreshed by ingestion.

    The sparse search keeps only the rarest query lexemes (the IDF idea of BM25); frequent ones
    match most chunks and dominate the cost of the OR query at scale (ADR-003, I-5).
    """

    __tablename__ = "lexeme_stats"
    __table_args__ = {"schema": "kb"}

    tenant_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    word: Mapped[str] = mapped_column(Text, primary_key=True)
    ndoc: Mapped[int] = mapped_column(Integer)
