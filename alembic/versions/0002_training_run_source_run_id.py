"""Add training_runs.source_run_id for reproduce lineage.

Revision ID: 0002_source_run_id
Revises: 0001_wave1_catalog
Create Date: 2026-04-15
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_source_run_id"
down_revision: Union[str, Sequence[str], None] = "0001_wave1_catalog"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable ``source_run_id`` FK + index on ``training_runs``."""
    with op.batch_alter_table("training_runs") as batch_op:
        batch_op.add_column(sa.Column("source_run_id", sa.Uuid(), nullable=True))
        batch_op.create_foreign_key(
            "fk_training_runs_source_run_id",
            "training_runs",
            ["source_run_id"],
            ["id"],
        )
        batch_op.create_index(
            "ix_training_runs_source_run_id",
            ["source_run_id"],
        )


def downgrade() -> None:
    """Drop ``source_run_id`` from ``training_runs``."""
    with op.batch_alter_table("training_runs") as batch_op:
        batch_op.drop_index("ix_training_runs_source_run_id")
        batch_op.drop_constraint("fk_training_runs_source_run_id", type_="foreignkey")
        batch_op.drop_column("source_run_id")
