"""initial schema

Revision ID: 8f25843fa53e
Revises:
Create Date: 2026-11-27 16:03:32.770056
"""

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "8f25843fa53e"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


ENUMS = (
    "customer_status",
    "subscription_status",
    "booking_status",
    "payment_status",
    "refund_status",
    "ticket_status",
    "message_role",
    "action_status",
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE SCHEMA IF NOT EXISTS app")
    op.execute("CREATE SCHEMA IF NOT EXISTS kb")
    op.create_table(
        "tenants",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("policy", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("escalation_sla", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tenants")),
        schema="app",
    )
    op.create_table(
        "index_meta",
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("embedding_identity", sa.String(length=200), nullable=False),
        sa.Column("kb_version", sa.Integer(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("tenant_id", name=op.f("pk_index_meta")),
        schema="kb",
    )
    op.create_table(
        "clubs",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("city", sa.String(length=80), nullable=False),
        sa.Column("is_partner", sa.Boolean(), nullable=False),
        sa.Column("opening_hours", sa.String(length=120), nullable=False),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_clubs_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_clubs")),
        schema="app",
    )
    op.create_index(op.f("ix_clubs_tenant_id"), "clubs", ["tenant_id"], unique=False, schema="app")
    op.create_table(
        "plans",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("code", sa.String(length=30), nullable=False),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("tier", sa.Integer(), nullable=False),
        sa.Column("monthly_price", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("monthly_class_quota", sa.Integer(), nullable=True),
        sa.Column("guest_passes_per_month", sa.Integer(), nullable=False),
        sa.Column("freeze_days_per_year", sa.Integer(), nullable=False),
        sa.Column("partner_club_access", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_plans_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_plans")),
        sa.UniqueConstraint("tenant_id", "code", name=op.f("uq_plans_tenant_id_code")),
        schema="app",
    )
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("slug", sa.String(length=120), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("category", sa.String(length=40), nullable=False),
        sa.Column("tags", postgresql.ARRAY(sa.String(length=40)), nullable=False),
        sa.Column("language", sa.String(length=5), nullable=False),
        sa.Column("audience", sa.String(length=20), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_documents_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("tenant_id", "slug", name=op.f("uq_documents_tenant_id_slug")),
        schema="kb",
    )
    op.create_index(
        op.f("ix_documents_tenant_id_category"),
        "documents",
        ["tenant_id", "category"],
        unique=False,
        schema="kb",
    )
    op.create_table(
        "bookable_items",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("club_id", sa.String(length=40), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("title", sa.String(length=120), nullable=False),
        sa.Column("instructor", sa.String(length=80), nullable=True),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_min", sa.Integer(), nullable=False),
        sa.Column("capacity", sa.Integer(), nullable=False),
        sa.Column("booked_count", sa.Integer(), nullable=False),
        sa.Column("min_plan_tier", sa.Integer(), nullable=False),
        sa.Column("price", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.ForeignKeyConstraint(
            ["club_id"], ["app.clubs.id"], name=op.f("fk_bookable_items_club_id_clubs")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_bookable_items_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_bookable_items")),
        schema="app",
    )
    op.create_index(
        op.f("ix_bookable_items_tenant_id_starts_at"),
        "bookable_items",
        ["tenant_id", "starts_at"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "customers",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=200), nullable=False),
        sa.Column("phone", sa.String(length=40), nullable=True),
        sa.Column("home_club_id", sa.String(length=40), nullable=True),
        sa.Column(
            "status",
            sa.Enum(
                "active", "paused", "blocked", "cancelled", name="customer_status", schema="app"
            ),
            nullable=False,
        ),
        sa.Column("status_reason", sa.String(length=200), nullable=True),
        sa.Column("language", sa.String(length=5), nullable=False),
        sa.Column("marketing_opt_in", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["home_club_id"], ["app.clubs.id"], name=op.f("fk_customers_home_club_id_clubs")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_customers_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_customers")),
        sa.UniqueConstraint("tenant_id", "email", name=op.f("uq_customers_tenant_id_email")),
        schema="app",
    )
    op.create_index(
        op.f("ix_customers_tenant_id"), "customers", ["tenant_id"], unique=False, schema="app"
    )
    op.create_table(
        "chunks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("category", sa.String(length=40), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section_path", sa.String(length=300), nullable=False),
        sa.Column("parent_section", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("contextual_header", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.halfvec.HALFVEC(dim=512), nullable=True),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "setweight(to_tsvector('english', coalesce(contextual_header, '')), 'A') || setweight(to_tsvector('english', text), 'B')",
                persisted=True,
            ),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["kb.documents.id"],
            name=op.f("fk_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunks")),
        sa.UniqueConstraint("document_id", "ordinal", name=op.f("uq_chunks_document_id_ordinal")),
        schema="kb",
    )
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        unique=False,
        schema="kb",
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "halfvec_cosine_ops"},
    )
    op.create_index(
        op.f("ix_chunks_tenant_id_category"),
        "chunks",
        ["tenant_id", "category"],
        unique=False,
        schema="kb",
    )
    op.create_index(
        "ix_chunks_tsv", "chunks", ["tsv"], unique=False, schema="kb", postgresql_using="gin"
    )
    op.create_table(
        "action_log",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=False),
        sa.Column("ticket_id", sa.String(length=40), nullable=True),
        sa.Column("tool", sa.String(length=60), nullable=False),
        sa.Column("idempotency_key", sa.String(length=200), nullable=False),
        sa.Column(
            "status",
            sa.Enum("succeeded", "rejected", "failed", name="action_status", schema="app"),
            nullable=False,
        ),
        sa.Column("args", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("before", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("after", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["app.customers.id"], name=op.f("fk_action_log_customer_id_customers")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_action_log_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_action_log")),
        sa.UniqueConstraint("idempotency_key", name=op.f("uq_action_log_idempotency_key")),
        schema="app",
    )
    op.create_index(
        op.f("ix_action_log_customer_id_created_at"),
        "action_log",
        ["customer_id", "created_at"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "bookings",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=False),
        sa.Column("item_id", sa.String(length=40), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "booked",
                "cancelled",
                "late_cancelled",
                "attended",
                "no_show",
                name="booking_status",
                schema="app",
            ),
            nullable=False,
        ),
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["app.customers.id"], name=op.f("fk_bookings_customer_id_customers")
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], ["app.bookable_items.id"], name=op.f("fk_bookings_item_id_bookable_items")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_bookings")),
        schema="app",
    )
    op.create_index(
        op.f("ix_bookings_customer_id_status"),
        "bookings",
        ["customer_id", "status"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "payments",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("description", sa.String(length=200), nullable=False),
        sa.Column("amount", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("refunded_amount", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "paid",
                "failed",
                "refunded",
                "partially_refunded",
                name="payment_status",
                schema="app",
            ),
            nullable=False,
        ),
        sa.Column("method", sa.String(length=20), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["app.customers.id"], name=op.f("fk_payments_customer_id_customers")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_payments")),
        schema="app",
    )
    op.create_index(
        op.f("ix_payments_customer_id"), "payments", ["customer_id"], unique=False, schema="app"
    )
    op.create_table(
        "subscriptions",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=False),
        sa.Column("plan_id", sa.String(length=40), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "active",
                "frozen",
                "past_due",
                "cancelled",
                name="subscription_status",
                schema="app",
            ),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("current_period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("current_period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("classes_used_this_period", sa.Integer(), nullable=False),
        sa.Column("freeze_days_used_this_year", sa.Integer(), nullable=False),
        sa.Column("frozen_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("auto_renew", sa.Boolean(), nullable=False),
        sa.Column("cancel_at_period_end", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["app.customers.id"],
            name=op.f("fk_subscriptions_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["plan_id"], ["app.plans.id"], name=op.f("fk_subscriptions_plan_id_plans")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_subscriptions")),
        schema="app",
    )
    op.create_index(
        op.f("ix_subscriptions_customer_id"),
        "subscriptions",
        ["customer_id"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "tickets",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=True),
        sa.Column("channel", sa.String(length=20), nullable=False),
        sa.Column("subject", sa.String(length=200), nullable=True),
        sa.Column(
            "status",
            sa.Enum(
                "open",
                "awaiting_customer",
                "resolved",
                "escalated",
                name="ticket_status",
                schema="app",
            ),
            nullable=False,
        ),
        sa.Column("platform_urgency", sa.String(length=10), nullable=False),
        sa.Column("language", sa.String(length=5), nullable=False),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["app.customers.id"], name=op.f("fk_tickets_customer_id_customers")
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["app.tenants.id"], name=op.f("fk_tickets_tenant_id_tenants")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tickets")),
        schema="app",
    )
    op.create_index(
        op.f("ix_tickets_tenant_id_customer_id_created_at"),
        "tickets",
        ["tenant_id", "customer_id", "created_at"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "refund_requests",
        sa.Column("id", sa.String(length=40), nullable=False),
        sa.Column("customer_id", sa.String(length=40), nullable=False),
        sa.Column("payment_id", sa.String(length=40), nullable=False),
        sa.Column("amount", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "pending", "approved", "rejected", "escalated", name="refund_status", schema="app"
            ),
            nullable=False,
        ),
        sa.Column("decided_reason", sa.String(length=200), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["app.customers.id"],
            name=op.f("fk_refund_requests_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["payment_id"], ["app.payments.id"], name=op.f("fk_refund_requests_payment_id_payments")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_refund_requests")),
        schema="app",
    )
    op.create_index(
        op.f("ix_refund_requests_customer_id"),
        "refund_requests",
        ["customer_id"],
        unique=False,
        schema="app",
    )
    op.create_table(
        "ticket_messages",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("ticket_id", sa.String(length=40), nullable=False),
        sa.Column(
            "role",
            sa.Enum("customer", "agent", "human", "system", name="message_role", schema="app"),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("channel_message_id", sa.String(length=80), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["ticket_id"],
            ["app.tickets.id"],
            name=op.f("fk_ticket_messages_ticket_id_tickets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ticket_messages")),
        sa.UniqueConstraint(
            "ticket_id",
            "channel_message_id",
            name=op.f("uq_ticket_messages_ticket_id_channel_message_id"),
        ),
        schema="app",
    )
    op.create_table(
        "ticket_metadata",
        sa.Column("ticket_id", sa.String(length=40), nullable=False),
        sa.Column("key", sa.String(length=60), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["ticket_id"],
            ["app.tickets.id"],
            name=op.f("fk_ticket_metadata_ticket_id_tickets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("ticket_id", "key", name=op.f("pk_ticket_metadata")),
        schema="app",
    )


def downgrade() -> None:
    op.drop_table("ticket_metadata", schema="app")
    op.drop_table("ticket_messages", schema="app")
    op.drop_index(
        op.f("ix_refund_requests_customer_id"), table_name="refund_requests", schema="app"
    )
    op.drop_table("refund_requests", schema="app")
    op.drop_index(
        op.f("ix_tickets_tenant_id_customer_id_created_at"), table_name="tickets", schema="app"
    )
    op.drop_table("tickets", schema="app")
    op.drop_index(op.f("ix_subscriptions_customer_id"), table_name="subscriptions", schema="app")
    op.drop_table("subscriptions", schema="app")
    op.drop_index(op.f("ix_payments_customer_id"), table_name="payments", schema="app")
    op.drop_table("payments", schema="app")
    op.drop_index(op.f("ix_bookings_customer_id_status"), table_name="bookings", schema="app")
    op.drop_table("bookings", schema="app")
    op.drop_index(
        op.f("ix_action_log_customer_id_created_at"), table_name="action_log", schema="app"
    )
    op.drop_table("action_log", schema="app")
    op.drop_index("ix_chunks_tsv", table_name="chunks", schema="kb", postgresql_using="gin")
    op.drop_index(op.f("ix_chunks_tenant_id_category"), table_name="chunks", schema="kb")
    op.drop_index(
        "ix_chunks_embedding_hnsw",
        table_name="chunks",
        schema="kb",
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "halfvec_cosine_ops"},
    )
    op.drop_table("chunks", schema="kb")
    op.drop_index(op.f("ix_customers_tenant_id"), table_name="customers", schema="app")
    op.drop_table("customers", schema="app")
    op.drop_index(
        op.f("ix_bookable_items_tenant_id_starts_at"), table_name="bookable_items", schema="app"
    )
    op.drop_table("bookable_items", schema="app")
    op.drop_index(op.f("ix_documents_tenant_id_category"), table_name="documents", schema="kb")
    op.drop_table("documents", schema="kb")
    op.drop_table("plans", schema="app")
    op.drop_index(op.f("ix_clubs_tenant_id"), table_name="clubs", schema="app")
    op.drop_table("clubs", schema="app")
    op.drop_table("index_meta", schema="kb")
    op.drop_table("tenants", schema="app")
    for name in ENUMS:
        op.execute(f"DROP TYPE IF EXISTS app.{name}")
    op.execute("DROP SCHEMA IF EXISTS kb")
    op.execute("DROP SCHEMA IF EXISTS app")
