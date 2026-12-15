"""SQLModel metadata anchor for catalog tables.

Import table modules from ``init_db`` / Alembic ``env.py`` so every model is
registered on ``SQLModel.metadata``. Schema changes ship as Alembic revisions;
do not hand-edit production tables.
"""

from __future__ import annotations

from sqlmodel import SQLModel

# Re-export for Alembic ``target_metadata`` and tests.
metadata = SQLModel.metadata

__all__ = ["SQLModel", "metadata"]
