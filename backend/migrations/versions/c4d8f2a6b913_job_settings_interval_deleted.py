"""job_settings interval + deleted tombstone for cron data manipulation

Revision ID: c4d8f2a6b913
Revises: b7c9e2f4a608
Create Date: 2026-12-12

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4d8f2a6b913"
down_revision: Union[str, None] = "b7c9e2f4a608"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("job_settings", sa.Column("interval_seconds", sa.Integer(), nullable=True))
    op.add_column(
        "job_settings",
        sa.Column("deleted", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("job_settings", "deleted")
    op.drop_column("job_settings", "interval_seconds")
