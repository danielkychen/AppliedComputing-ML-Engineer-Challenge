"""Allow ``stage = 'similarity'`` on ``job_runs`` (F5 similarity index build).

Revision ID: 0004_job_runs_similarity
Revises: 0003_pred_correlation_id
Create Date: 2026-12-22
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_job_runs_similarity"
down_revision: Union[str, Sequence[str], None] = "0003_pred_correlation_id"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_CONSTRAINT = "ck_job_runs_stage"
_STAGES_BEFORE = "'ab_test', 'drift', 'optimize', 'regression', 'validate'"
_STAGES_AFTER = "'ab_test', 'drift', 'optimize', 'regression', 'similarity', 'validate'"


def _replace_stage_check(stages: str) -> None:
    with op.batch_alter_table("job_runs") as batch_op:
        batch_op.drop_constraint(_CONSTRAINT, type_="check")
        batch_op.create_check_constraint(_CONSTRAINT, f"stage IN ({stages})")


def upgrade() -> None:
    """Add ``similarity`` to the allowed job-run stages."""
    _replace_stage_check(_STAGES_AFTER)


def downgrade() -> None:
    """Remove ``similarity`` from the allowed job-run stages."""
    op.execute("DELETE FROM job_runs WHERE stage = 'similarity'")
    _replace_stage_check(_STAGES_BEFORE)
