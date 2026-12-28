"""Append-only evaluation catalog repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlmodel import Session, col, select

from models.db.repositories.files import store_file
from models.db.tables.evaluations import EVALUATION_STAGES, Evaluation

_REPORT_SUFFIXES = {".json", ".md", ".csv", ".npy", ".npz"}


class EvaluationNotFoundError(LookupError):
    """Raised when an evaluation id is missing."""


class EvaluationImmutableError(ValueError):
    """Raised when a caller tries to update or delete an evaluation row."""


class EvaluationRequiredError(ValueError):
    """Raised when ``production_ready`` is requested without a passing evaluation."""


def _forbid_evaluation_mutation(*_args: object, **_kwargs: object) -> None:
    raise EvaluationImmutableError("evaluation catalog rows are immutable")


event.listen(Evaluation, "before_update", _forbid_evaluation_mutation)
event.listen(Evaluation, "before_delete", _forbid_evaluation_mutation)


def _validate_stage(stage: str) -> str:
    value = stage.strip()
    if value not in EVALUATION_STAGES:
        raise ValueError(
            f"Unsupported evaluation stage {stage!r}. "
            f"Expected one of: {sorted(EVALUATION_STAGES)}"
        )
    return value


def _optional_uuid(value: uuid.UUID | str | None) -> uuid.UUID | None:
    if not value:
        return None
    return uuid.UUID(str(value))


def create_evaluation(
    session: Session,
    *,
    model_id: uuid.UUID | str,
    dataset_id: uuid.UUID | str | None,
    passed: bool,
    metrics: dict[str, Any] | None = None,
    report_file_ids: list[str] | None = None,
    stage: str = "validate",
    job_run_id: uuid.UUID | str | None = None,
    mlflow_run_id: str | None = None,
) -> Evaluation:
    """Insert an append-only evaluation row.

    Args:
        session: Open SQLModel session.
        model_id: Catalog model under evaluation.
        dataset_id: Catalog dataset version used for scoring.
        passed: Whether release gates passed.
        metrics: Metrics JSON stored with the row.
        report_file_ids: Catalog file ids for hashed reports.
        stage: ``validate`` or ``ab_test``.
        job_run_id: Optional later-job run that produced the evaluation.
        mlflow_run_id: Optional MLflow run id for telemetry.

    Returns:
        Persisted ``Evaluation``.
    """
    row = Evaluation(
        model_id=uuid.UUID(str(model_id)),
        dataset_id=_optional_uuid(dataset_id),
        stage=_validate_stage(stage),
        passed=bool(passed),
        metrics_json=metrics,
        report_file_ids=list(report_file_ids) if report_file_ids else None,
        job_run_id=_optional_uuid(job_run_id),
        mlflow_run_id=mlflow_run_id,
        created_at=datetime.now(UTC),
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def get_evaluation(session: Session, evaluation_id: uuid.UUID | str) -> Evaluation:
    """Return an evaluation by primary key."""
    if isinstance(evaluation_id, str):
        evaluation_id = uuid.UUID(evaluation_id)
    row = session.get(Evaluation, evaluation_id)
    if row is None:
        raise EvaluationNotFoundError(f"Evaluation not found: id={evaluation_id}")
    return row


def list_evaluations(
    session: Session,
    *,
    model_id: uuid.UUID | str | None = None,
    passed: bool | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Evaluation]:
    """List evaluations, newest first."""
    statement = select(Evaluation).order_by(col(Evaluation.created_at).desc())
    if model_id is not None:
        statement = statement.where(Evaluation.model_id == uuid.UUID(str(model_id)))
    if passed is not None:
        statement = statement.where(Evaluation.passed == bool(passed))
    statement = statement.offset(max(offset, 0)).limit(max(limit, 1))
    return list(session.exec(statement).all())


def get_latest_evaluation(
    session: Session, model_id: uuid.UUID | str, *, stage: str | None = None
) -> Evaluation | None:
    """Return the newest evaluation for ``model_id``, if any.

    Args:
        session: Open SQLModel session.
        model_id: Catalog model id.
        stage: Only consider this stage (``validate`` or ``ab_test``).

    Returns:
        The newest matching row, or ``None``.
    """
    statement = (
        select(Evaluation)
        .where(Evaluation.model_id == uuid.UUID(str(model_id)))
        .order_by(col(Evaluation.created_at).desc())
    )
    if stage is not None:
        statement = statement.where(Evaluation.stage == _validate_stage(stage))
    return session.exec(statement).first()


def get_latest_passing_evaluation(
    session: Session, model_id: uuid.UUID | str
) -> Evaluation | None:
    """Return the newest passing evaluation for ``model_id``, if any.

    Prefer ``require_passing_evaluation`` for promotion gates: a later failing
    evaluation must block ``production_ready`` even when an older pass exists.
    """
    statement = (
        select(Evaluation)
        .where(
            Evaluation.model_id == uuid.UUID(str(model_id)),
            Evaluation.passed.is_(True),
        )
        .order_by(col(Evaluation.created_at).desc())
    )
    return session.exec(statement).first()


def require_passing_evaluation(
    session: Session, model_id: uuid.UUID | str
) -> Evaluation:
    """Require the latest evaluation overall to have ``passed=True``.

    Append-only history means older passes are never cleared; promotion must
    look at the newest row, not any historical pass.
    """
    row = get_latest_evaluation(session, model_id)
    if row is None or not row.passed:
        raise EvaluationRequiredError(
            "Cannot promote to production_ready without a passing evaluation "
            f"for model_id={model_id}"
        )
    return row


def store_report_files(
    session: Session,
    paths: list[str | Path],
) -> list[str]:
    """Hash existing report files and return catalog file ids."""
    ids: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue
        if path.suffix.lower() not in _REPORT_SUFFIXES:
            continue
        stored = store_file(session, path, "report")
        ids.append(str(stored.id))
    return ids


def update_evaluation(*_args: object, **_kwargs: object) -> None:
    """Reject evaluation updates; rows are append-only."""
    raise EvaluationImmutableError("evaluation catalog rows cannot be updated")


def delete_evaluation(*_args: object, **_kwargs: object) -> None:
    """Reject evaluation deletes; rows are append-only."""
    raise EvaluationImmutableError("evaluation catalog rows cannot be deleted")
