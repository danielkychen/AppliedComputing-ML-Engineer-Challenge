"""Deleting old predictions: the repository functions and the CLI command."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlmodel import Session, col, select

from models.db.__main__ import main
from models.db.repositories.predictions import (
    count_predictions_before,
    delete_predictions_before,
)
from models.db.session import get_engine, get_session
from models.db.settings import ENV_DATABASE_ENABLED, ENV_DATABASE_URL
from models.db.tables.predictions import Prediction

_CUTOFF = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def _add(session: Session, *created: datetime) -> list[uuid.UUID]:
    """Insert one prediction per timestamp and return their ids."""
    rows = [Prediction(created_at=moment) for moment in created]
    session.add_all(rows)
    session.commit()
    return [row.id for row in rows]


def _remaining() -> set[uuid.UUID]:
    with get_session() as session:
        return set(session.exec(select(Prediction.id)))


@pytest.fixture
def aged(catalog_db: Path) -> dict[int, uuid.UUID]:
    """Insert predictions 1, 29, 31 and 400 days old; return their ids by age."""
    ages = (1, 29, 31, 400)
    now = datetime.now(UTC)
    with get_session() as session:
        ids = _add(session, *(now - timedelta(days=age) for age in ages))
    return dict(zip(ages, ids, strict=True))


def test_only_older_rows_go_across_batches(catalog_db: Path) -> None:
    """Seven old rows in batches of three need three commits."""
    commits = []
    with get_session() as session:
        _add(session, *(_CUTOFF - timedelta(seconds=n) for n in range(1, 8)))
        # A row made exactly at the cutoff stays.
        kept = _add(session, _CUTOFF, _CUTOFF + timedelta(seconds=1))
        event.listen(session, "after_commit", commits.append)
        assert count_predictions_before(session, _CUTOFF) == 7
        assert delete_predictions_before(session, _CUTOFF, batch_size=3) == 7
        assert count_predictions_before(session, _CUTOFF) == 0
        assert len(commits) == 3
        assert delete_predictions_before(session, _CUTOFF, batch_size=3) == 0
    assert _remaining() == set(kept)


def test_batches_before_a_failure_stay_deleted(catalog_db: Path) -> None:
    """The next run only has to delete the rest."""
    deletes = 0

    def fail_on_second_delete(_conn, _cursor, statement: str, *_args) -> None:
        nonlocal deletes
        deletes += "DELETE FROM predictions" in statement
        if deletes == 2:
            raise ConnectionError("connection lost")

    engine = get_engine()
    with get_session() as session:
        _add(session, *(_CUTOFF - timedelta(seconds=n) for n in range(1, 6)))
        event.listen(engine, "before_cursor_execute", fail_on_second_delete)
        try:
            with pytest.raises(ConnectionError):
                delete_predictions_before(session, _CUTOFF, batch_size=2)
        finally:
            event.remove(engine, "before_cursor_execute", fail_on_second_delete)
    with get_session() as session:
        assert count_predictions_before(session, _CUTOFF) == 3
        assert delete_predictions_before(session, _CUTOFF, batch_size=2) == 3


def test_cutoff_is_compared_in_utc(catalog_db: Path) -> None:
    """The same moment in another time zone deletes the same rows."""
    cutoff = _CUTOFF.astimezone(timezone(timedelta(hours=-8)))
    with get_session() as session:
        _add(session, _CUTOFF - timedelta(hours=1))
        kept = _add(session, _CUTOFF + timedelta(hours=1))
        assert count_predictions_before(session, cutoff) == 1
        assert delete_predictions_before(session, cutoff) == 1
    assert _remaining() == set(kept)


def test_unsafe_arguments_are_refused(catalog_db: Path) -> None:
    naive = _CUTOFF.replace(tzinfo=None)
    with get_session() as session:
        (row,) = _add(session, _CUTOFF - timedelta(days=1))
        with pytest.raises(ValueError, match="time zone"):
            delete_predictions_before(session, naive)
        with pytest.raises(ValueError, match="time zone"):
            count_predictions_before(session, naive)
        with pytest.raises(ValueError, match="batch_size"):
            delete_predictions_before(session, _CUTOFF, batch_size=0)
    assert _remaining() == {row}


def test_cli_prunes_and_dry_run_only_counts(
    aged: dict[int, uuid.UUID], capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["prune-predictions", "--days", "30"]
    assert main([*command, "--dry-run"]) == 0
    assert "Would delete 2 predictions" in capsys.readouterr().out
    assert _remaining() == set(aged.values())

    assert main(command) == 0
    out = capsys.readouterr().out
    assert re.search(r"^Deleted 2 predictions made before \S+\+00:00 at ", out)
    assert _remaining() == {aged[1], aged[29]}


@pytest.mark.parametrize(
    "days",
    ["", "0", "00", "-1", "+30", "030", "30.5", "3e1", "3_0", " 30", "30d", "nan"]
    + ["٣٠", "36501", "9" * 5000],
)
def test_cli_refuses_bad_days(
    aged: dict[int, uuid.UUID], days: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["prune-predictions", f"--days={days}"])
    # retention.sh relies on this code.
    assert stopped.value.code == 2
    assert "argument --days" in capsys.readouterr().err
    assert _remaining() == set(aged.values())


def test_cli_has_no_default_window(
    aged: dict[int, uuid.UUID], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["prune-predictions"])
    assert "--days" in capsys.readouterr().err
    assert _remaining() == set(aged.values())


def test_cli_skips_when_the_database_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{tmp_path / 'absent.db'}")
    assert main(["prune-predictions", "--days", "30"]) == 0
    assert "skipping prune-predictions" in capsys.readouterr().err
    assert not (tmp_path / "absent.db").exists()


def test_nothing_refers_to_predictions() -> None:
    """A foreign key to the table would block or widen the delete."""
    referencing = {
        table.name
        for table in Prediction.metadata.tables.values()
        for key in table.foreign_keys
        if key.column.table.name == "predictions"
    }
    assert referencing == set()
    assert col(Prediction.created_at).nullable is False
