"""learning_samples for manual teaching collection

Revision ID: ecd404c6d3cb
Revises: 679614d3d839
Create Date: 2026-12-11

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "ecd404c6d3cb"
down_revision: Union[str, None] = "679614d3d839"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "learning_samples",
        sa.Column("profile_key", sa.String(length=64), nullable=False),
        sa.Column("authenticity", sa.String(length=16), nullable=False),
        sa.Column("side", sa.String(length=8), nullable=False),
        sa.Column("channel", sa.String(length=32), nullable=False),
        sa.Column("physical_note_id", sa.String(length=128), nullable=False),
        sa.Column("serial", sa.String(length=64), nullable=True),
        sa.Column("ocr_text", sa.Text(), nullable=True),
        sa.Column("ocr_engine", sa.String(length=32), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("storage_key", sa.String(length=255), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("content_type", sa.String(length=64), nullable=False),
        sa.Column("created_by", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("id", name="pk_learning_samples"),
    )
    op.create_index("ix_learning_samples_profile_key", "learning_samples", ["profile_key"])
    op.create_index("ix_learning_samples_physical_note_id", "learning_samples", ["physical_note_id"])
    op.create_index("ix_learning_samples_sha256", "learning_samples", ["sha256"])
    op.create_index("ix_learning_samples_created_by", "learning_samples", ["created_by"])
    op.create_index("ix_learning_samples_created_at", "learning_samples", ["created_at"])


def downgrade() -> None:
    op.drop_table("learning_samples")
