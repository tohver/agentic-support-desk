"""lexeme document frequencies for the pruned full-text query

Revision ID: b3c9d2e4f501
Revises: 6e7016a110a4
Create Date: 2026-11-30 10:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b3c9d2e4f501"
down_revision: str | None = "6e7016a110a4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "index_meta",
        sa.Column("chunk_count", sa.Integer(), server_default="0", nullable=False),
        schema="kb",
    )
    op.create_table(
        "lexeme_stats",
        sa.Column("tenant_id", sa.String(length=40), nullable=False),
        sa.Column("word", sa.Text(), nullable=False),
        sa.Column("ndoc", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "word"),
        schema="kb",
    )


def downgrade() -> None:
    op.drop_table("lexeme_stats", schema="kb")
    op.drop_column("index_meta", "chunk_count", schema="kb")
