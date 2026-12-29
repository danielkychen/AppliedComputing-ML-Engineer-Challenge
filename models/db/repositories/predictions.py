"""Prediction log repository with idempotent inserts."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import delete, func
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from models.db.repositories.datasets import get_dataset_by_id
from models.db.repositories.models import ModelNotFoundError, get_model_by_id
from models.db.tables.predictions import (
    PREDICTION_SOURCES,
    Prediction,
    PredictionCreate,
)

# Rows that one transaction of ``delete_predictions_before`` removes.
DELETE_BATCH_SIZE = 5000


class PredictionNotFoundError(LookupError):
    """Raised when a prediction id is missing."""


def _validate_source(source: str) -> str:
    value = (source or "api").strip()
    if value not in PREDICTION_SOURCES:
        raise ValueError(
            f"Unsupported prediction source {source!r}. "
            f"Expected one of: {sorted(PREDICTION_SOURCES)}"
        )
    return value


def _validate_dataset_id(session: Session, dataset_id: uuid.UUID | None) -> None:
    if dataset_id is None:
        return
    get_dataset_by_id(session, dataset_id)


def _find_idempotent(
    session: Session,
    payload: PredictionCreate,
) -> Prediction | None:
    if payload.idempotency_key:
        if payload.model_id is None:
            raise ValueError("idempotency_key requires model_id")
        row = session.exec(
            select(Prediction).where(
                Prediction.idempotency_key == payload.idempotency_key.strip(),
                Prediction.model_id == payload.model_id,
            )
        ).first()
        if row is not None:
            return row
    if payload.request_id and payload.model_id:
        row = session.exec(
            select(Prediction).where(
                Prediction.request_id == payload.request_id.strip(),
                Prediction.model_id == payload.model_id,
            )
        ).first()
        if row is not None:
            return row
    return None


def _denormalize_from_model(
    session: Session,
    payload: PredictionCreate,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(model_name, artifact_uri, model_uri)`` filling from catalog."""
    model_name = payload.model_name
    artifact_uri = payload.artifact_uri
    model_uri = payload.model_uri
    if payload.model_id is None:
        return model_name, artifact_uri, model_uri
    try:
        row = get_model_by_id(session, payload.model_id)
    except ModelNotFoundError as exc:
        raise ModelNotFoundError(str(exc)) from exc
    # Allow retired models by id (late worker writes).
    if not model_name:
        model_name = row.name
    if not artifact_uri:
        artifact_uri = row.artifact_uri
    if not model_uri:
        model_uri = row.mlflow_model_uri
    return model_name, artifact_uri, model_uri


def find_idempotent_prediction(
    session: Session,
    *,
    model_id: uuid.UUID | str,
    request_id: str | None = None,
    idempotency_key: str | None = None,
) -> Prediction | None:
    """Return an existing row for ``idempotency_key`` or ``(request_id, model_id)``.

    Returns ``None`` when neither key is set or no match exists.
    """
    if isinstance(model_id, str):
        model_id = uuid.UUID(model_id)
    key = (idempotency_key or "").strip() or None
    req = (request_id or "").strip() or None
    if not key and not req:
        return None
    return _find_idempotent(
        session,
        PredictionCreate(
            model_id=model_id,
            request_id=req,
            idempotency_key=key,
            prediction={},
        ),
    )


def insert_prediction(
    session: Session,
    payload: PredictionCreate,
    *,
    commit: bool = True,
) -> tuple[Prediction, bool]:
    """Insert a prediction or return an existing idempotent match.

    Args:
        session: Open SQLModel session.
        payload: Create payload.
        commit: When False, stage the row without committing (for batch inserts).

    Returns:
        ``(row, created)`` where ``created`` is False on idempotent replay.

    Raises:
        ModelNotFoundError: When ``model_id`` is set but missing.
        DatasetNotFoundError: When ``dataset_id`` is set but missing.
        ValueError: Invalid ``source``, or ``idempotency_key`` without ``model_id``.
    """
    existing = _find_idempotent(session, payload)
    if existing is not None:
        return existing, False

    model_name, artifact_uri, model_uri = _denormalize_from_model(session, payload)
    _validate_dataset_id(session, payload.dataset_id)
    row = Prediction(
        model_id=payload.model_id,
        model_uri=model_uri,
        model_name=model_name,
        artifact_uri=artifact_uri,
        dataset_id=payload.dataset_id,
        request_id=payload.request_id.strip() if payload.request_id else None,
        correlation_id=(
            payload.correlation_id.strip() if payload.correlation_id else None
        ),
        job_id=payload.job_id.strip() if payload.job_id else None,
        idempotency_key=(
            payload.idempotency_key.strip() if payload.idempotency_key else None
        ),
        input_uri=payload.input_uri,
        prediction=payload.prediction,
        confidence=payload.confidence,
        latency_ms=payload.latency_ms,
        source=_validate_source(payload.source),
        created_at=datetime.now(UTC),
    )
    session.add(row)
    if not commit:
        return row, True
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        # Race: another writer won the unique key — return that row.
        existing = _find_idempotent(session, payload)
        if existing is not None:
            return existing, False
        raise
    session.refresh(row)
    return row, True


def insert_predictions(
    session: Session,
    payloads: list[PredictionCreate],
) -> list[tuple[Prediction, bool]]:
    """Insert many predictions in one transaction with per-item idempotency.

    All new rows commit together. Validation or persistence errors roll the whole
    batch back so callers never see a partial write with an error response.
    """
    results: list[tuple[Prediction, bool]] = []
    try:
        for item in payloads:
            results.append(insert_prediction(session, item, commit=False))
        session.commit()
    except IntegrityError:
        session.rollback()
        # Concurrent unique-key race: recover inside one transaction.
        results = []
        try:
            for item in payloads:
                existing = _find_idempotent(session, item)
                if existing is not None:
                    results.append((existing, False))
                    continue
                results.append(insert_prediction(session, item, commit=False))
            session.commit()
        except Exception:
            session.rollback()
            raise
    except Exception:
        session.rollback()
        raise
    for row, created in results:
        if created:
            session.refresh(row)
    return results


def get_prediction_by_id(
    session: Session, prediction_id: uuid.UUID | str
) -> Prediction:
    """Return a prediction by primary key."""
    if isinstance(prediction_id, str):
        prediction_id = uuid.UUID(prediction_id)
    row = session.get(Prediction, prediction_id)
    if row is None:
        raise PredictionNotFoundError(f"Prediction not found: id={prediction_id}")
    return row


def list_predictions(
    session: Session,
    *,
    model_id: uuid.UUID | str | None = None,
    request_id: str | None = None,
    correlation_id: str | None = None,
    source: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Prediction]:
    """List predictions newest-first."""
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(Prediction)
    if model_id is not None:
        if isinstance(model_id, str):
            model_id = uuid.UUID(model_id)
        statement = statement.where(Prediction.model_id == model_id)
    if request_id:
        statement = statement.where(Prediction.request_id == request_id.strip())
    if correlation_id:
        statement = statement.where(Prediction.correlation_id == correlation_id.strip())
    if source:
        statement = statement.where(Prediction.source == _validate_source(source))
    statement = (
        statement.order_by(col(Prediction.created_at).desc())
        .offset(offset)
        .limit(limit)
    )
    return list(session.exec(statement).all())


def _utc_cutoff(cutoff: datetime) -> datetime:
    """Return ``cutoff`` in UTC; SQLite compares the stored UTC time as text."""
    if cutoff.tzinfo is None:
        raise ValueError(f"cutoff needs a time zone: {cutoff.isoformat()}")
    return cutoff.astimezone(UTC)


def count_predictions_before(session: Session, cutoff: datetime) -> int:
    """Count the predictions that ``delete_predictions_before`` would delete.

    Args:
        session: Open SQLModel session.
        cutoff: Time with a time zone.

    Returns:
        Number of predictions created before ``cutoff``.

    Raises:
        ValueError: ``cutoff`` has no time zone.
    """
    return session.exec(
        select(func.count())
        .select_from(Prediction)
        .where(col(Prediction.created_at) < _utc_cutoff(cutoff))
    ).one()


def delete_predictions_before(
    session: Session,
    cutoff: datetime,
    *,
    batch_size: int = DELETE_BATCH_SIZE,
) -> int:
    """Delete the predictions created before ``cutoff``, for good.

    Each batch commits on its own, so row locks stay short and an interrupted
    run keeps its progress; run it again to delete the rest. Rows that another
    transaction has locked are left to it, so two runs can overlap.

    Needs the database owner: the app role may not delete (``APP_ROLE_GRANTS``).

    Args:
        session: Open SQLModel session, with nothing pending.
        cutoff: Time with a time zone. A prediction made exactly then stays.
        batch_size: Most rows to delete in one transaction.

    Returns:
        Number of predictions deleted.

    Raises:
        ValueError: ``cutoff`` has no time zone, or ``batch_size`` is below 1.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, not {batch_size}")
    # A CTE, because Postgres may run a plain subquery with LIMIT repeatedly.
    batch = (
        select(Prediction.id)
        .where(col(Prediction.created_at) < _utc_cutoff(cutoff))
        .limit(batch_size)
        .with_for_update(skip_locked=True)
        .cte("batch")
    )
    # Counted from the returned ids: SQLite has no rowcount for a CTE's DELETE.
    statement = (
        delete(Prediction)
        .where(col(Prediction.id).in_(select(batch.c.id)))
        .returning(col(Prediction.id))
        .execution_options(synchronize_session=False)
    )
    total = 0
    while True:
        deleted = len(session.exec(statement).all())
        session.commit()
        total += deleted
        if deleted < batch_size:
            return total
