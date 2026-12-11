"""decision_context snapshot for exact decision replay

Revision ID: 679614d3d839
Revises: 3bb614c26951
Create Date: 2026-12-11

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "679614d3d839"
down_revision: Union[str, None] = "3bb614c26951"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Persisted non-evidence gates (device status, quality, acquisition,
    # screening authorisation) so a stored decision can be replayed exactly.
    # Rows written before this revision carry an empty object and are reported
    # as not replayable rather than reconstructed by guesswork.
    op.add_column(
        "decisions",
        sa.Column("context", sa.JSON(), server_default="{}", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("decisions", "context")
