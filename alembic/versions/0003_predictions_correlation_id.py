"""Add predictions.correlation_id for request tracing.

Revision ID: 0003_pred_correlation_id
Revises: 0002_source_run_id
Create Date: 2026-12-21
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_pred_correlation_id"
down_revision: Union[str, Sequence[str], None] = "0002_source_run_id"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable indexed ``correlation_id`` on ``predictions``."""
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.add_column(
            sa.Column("correlation_id", sa.String(length=128), nullable=True)
        )
        batch_op.create_index(
            "ix_predictions_correlation_id",
            ["correlation_id"],
        )


def downgrade() -> None:
    """Drop ``correlation_id`` from ``predictions``."""
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.drop_index("ix_predictions_correlation_id")
        batch_op.drop_column("correlation_id")
