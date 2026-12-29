"""Deleting old predictions from a real Postgres database."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlmodel import Session, select, text

from models.db.repositories.predictions import (
    count_predictions_before,
    delete_predictions_before,
)
from models.db.session import get_session
from models.db.tables.predictions import Prediction

_CUTOFF = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def _add(session: Session, *created: datetime) -> set[uuid.UUID]:
    """Insert one prediction per timestamp and return their ids."""
    rows = [Prediction(created_at=moment) for moment in created]
    session.add_all(rows)
    session.commit()
    return {row.id for row in rows}


def _remaining(session: Session) -> set[uuid.UUID]:
    return set(session.exec(select(Prediction.id)))


def test_only_older_rows_go_across_batches(postgres_db: str) -> None:
    """The server's own time zone doesn't move the cutoff."""
    with get_session() as session:
        _add(session, *(_CUTOFF - timedelta(seconds=n) for n in range(1, 26)))
        kept = _add(session, _CUTOFF, _CUTOFF + timedelta(seconds=1))
        session.execute(text("SET TIME ZONE 'Pacific/Auckland'"))
        session.commit()
        assert count_predictions_before(session, _CUTOFF) == 25
        assert delete_predictions_before(session, _CUTOFF, batch_size=10) == 25
        assert _remaining(session) == kept


def test_overlapping_run_leaves_locked_rows_alone(postgres_db: str) -> None:
    """A second run neither waits for the first nor stops short of the rest."""
    with get_session() as first, get_session() as second:
        _add(first, *(_CUTOFF - timedelta(seconds=n) for n in range(1, 8)))
        locked = set(first.exec(select(Prediction.id).limit(3).with_for_update()))
        # Fail, rather than hang, if the delete waits for the locks.
        second.execute(text("SET lock_timeout = '2s'"))
        second.commit()
        assert delete_predictions_before(second, _CUTOFF, batch_size=2) == 4
        assert _remaining(second) == locked
        first.rollback()
        assert delete_predictions_before(first, _CUTOFF, batch_size=2) == 3
