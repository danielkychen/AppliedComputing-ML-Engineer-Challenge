"""Baseline: wave 1 operational catalog schema.

Revision ID: 0001_wave1_catalog
Revises:
Create Date: 2026-04-15

Creates every SQLModel catalog table, then applies CHECK / index / trigger
helpers that ``create_all`` cannot express on its own. Safe to re-run against
an empty database; a second ``upgrade head`` is a no-op once stamped.
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

from models.db.base import metadata
from models.db.migrations import apply_catalog_migrations

# revision identifiers, used by Alembic.
revision: str = "0001_wave1_catalog"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the wave 1 catalog and install dialect guards."""
    # Ensure table modules are registered on metadata (env.py also imports them).
    import models.db.tables  # noqa: F401

    bind = op.get_bind()
    metadata.create_all(bind)
    apply_catalog_migrations(bind)


def downgrade() -> None:
    """Drop catalog tables (Postgres CASCADE via metadata.drop_all)."""
    import models.db.tables  # noqa: F401

    bind = op.get_bind()
    metadata.drop_all(bind)
