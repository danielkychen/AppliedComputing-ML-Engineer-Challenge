"""Tests for evaluation rows and production_ready gating."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import DatabaseError

from models.db.catalog_models import (
    promote_production_ready,
    record_validate_evaluation,
    register_trained_model,
)
from models.db.repositories.evaluations import (
    EvaluationImmutableError,
    EvaluationRequiredError,
    create_evaluation,
    delete_evaluation,
    get_evaluation,
    get_latest_passing_evaluation,
    list_evaluations,
    update_evaluation,
)
from models.db.session import get_engine, get_session
from tests.models.conftest import record_passing_evaluation


def _ckpt(path: Path) -> Path:
    path.write_bytes(b"ckpt")
    return path


def test_init_db_creates_evaluations_table(catalog_db: Path) -> None:
    names = set(inspect(get_engine()).get_table_names())
    assert "evaluations" in names


def test_evaluation_rows_are_immutable(catalog_db: Path) -> None:
    row = register_trained_model(
        name="eval_immut",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "immut.pt")),
    )
    assert row is not None
    with get_session() as session:
        evaluation = create_evaluation(
            session,
            model_id=row.id,
            dataset_id=None,
            passed=True,
            metrics={"top1": 0.9},
        )
        evaluation.passed = False
        with pytest.raises(EvaluationImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        loaded = get_evaluation(session, evaluation.id)
        session.delete(loaded)
        with pytest.raises(EvaluationImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        assert get_evaluation(session, evaluation.id).passed is True

    with get_engine().begin() as conn:
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("UPDATE evaluations SET passed = 0"))
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("DELETE FROM evaluations"))


def test_evaluation_helpers_reject_mutation() -> None:
    with pytest.raises(EvaluationImmutableError, match="cannot be updated"):
        update_evaluation()
    with pytest.raises(EvaluationImmutableError, match="cannot be deleted"):
        delete_evaluation()


def test_promote_requires_passing_evaluation(catalog_db: Path) -> None:
    row = register_trained_model(
        name="eval_gate",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "gate.pt")),
    )
    assert row is not None
    with pytest.raises(EvaluationRequiredError, match="passing evaluation"):
        promote_production_ready(model_id=str(row.id))

    with get_session() as session:
        create_evaluation(
            session,
            model_id=row.id,
            dataset_id=None,
            passed=False,
            metrics={"validation_passed": 0},
        )
    with pytest.raises(EvaluationRequiredError, match="passing evaluation"):
        promote_production_ready(model_id=str(row.id))

    record_passing_evaluation(str(row.id))
    promoted = promote_production_ready(model_id=str(row.id))
    assert promoted is not None
    assert promoted.alias == "production_ready"
    with get_session() as session:
        latest = get_latest_passing_evaluation(session, row.id)
        assert latest is not None
        rows = list_evaluations(session, model_id=row.id, passed=True)
        assert len(rows) == 1


def test_promote_blocked_when_latest_evaluation_fails(catalog_db: Path) -> None:
    """A later failing validate must block promotion despite an older pass."""
    row = register_trained_model(
        name="eval_stale_pass",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "stale_pass.pt")),
    )
    assert row is not None
    record_passing_evaluation(str(row.id))

    with get_session() as session:
        create_evaluation(
            session,
            model_id=row.id,
            dataset_id=None,
            passed=False,
            metrics={"validation_passed": 0},
        )

    with pytest.raises(EvaluationRequiredError, match="passing evaluation"):
        promote_production_ready(model_id=str(row.id))


def test_record_validate_evaluation_stores_report_files(
    catalog_db: Path, tmp_path: Path
) -> None:
    row = register_trained_model(
        name="eval_reports",
        model_type="classification",
        artifact_uri=str(_ckpt(catalog_db / "reports.pt")),
    )
    assert row is not None
    report = tmp_path / "validation_metrics.json"
    report.write_text("{}")
    evaluation_id = record_validate_evaluation(
        model_id=str(row.id),
        dataset_id=None,
        passed=True,
        metrics={"validation_passed": 1},
        report_paths=[report],
    )
    assert evaluation_id is not None
    with get_session() as session:
        stored = get_evaluation(session, evaluation_id)
        assert stored.passed is True
        assert stored.report_file_ids
        assert stored.metrics_json == {"validation_passed": 1}
