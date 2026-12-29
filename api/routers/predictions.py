"""Prediction log HTTP routes."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
    status,
)
from sqlmodel import Session

from api.deps import get_db_session
from api.middleware.auth import require_api_key
from api.models import examples
from api.models.schemas import PredictionBatchCreate, PredictionCreate
from api.openapi import (
    DATABASE_DISABLED,
    KEYED_ERRORS,
    VALIDATION_ERROR,
    ErrorExample,
    error_responses,
    json_example,
)
from models.db.repositories.datasets import DatasetNotFoundError
from models.db.repositories.models import ModelNotFoundError
from models.db.repositories.predictions import (
    PredictionNotFoundError,
    get_prediction_by_id,
    insert_prediction,
    insert_predictions,
    list_predictions,
)
from models.db.tables.predictions import PredictionRead

router = APIRouter(prefix="/predictions", tags=["predictions"])
DbSession = Annotated[Session, Depends(get_db_session)]

_ERRORS = (*KEYED_ERRORS, VALIDATION_ERROR, DATABASE_DISABLED)
REFERENCE_NOT_FOUND = ErrorExample.http(
    status.HTTP_404_NOT_FOUND,
    summary="model_id or dataset_id is not in the catalog",
    message=f"Model not found: id={examples.CLASSIFIER_MODEL_ID}",
)
PREDICTION_NOT_FOUND = ErrorExample.http(
    status.HTTP_404_NOT_FOUND,
    summary="No prediction with this id",
    message=f"Prediction not found: id={examples.PREDICTION_ID}",
)
_REPLAYED = "Replayed: a row with this idempotency key or request id exists"


def _read(row: Any) -> PredictionRead:
    return PredictionRead.model_validate(row)


@router.post(
    "",
    response_model=PredictionRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: {
            "model": PredictionRead,
            **json_example(examples.PREDICTION_READ, description=_REPLAYED),
        },
        status.HTTP_201_CREATED: json_example(examples.PREDICTION_READ),
        **error_responses(*_ERRORS, REFERENCE_NOT_FOUND),
    },
)
def create_prediction(
    payload: Annotated[
        PredictionCreate,
        Body(
            openapi_examples={
                "offline": {
                    "summary": "Log an offline prediction",
                    "value": examples.PREDICTION_CREATE,
                }
            }
        ),
    ],
    response: Response,
    session: DbSession,
) -> PredictionRead:
    """Log a single prediction (idempotent when key/request replayed)."""
    try:
        row, created = insert_prediction(session, payload)
    except (ModelNotFoundError, DatasetNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if not created:
        response.status_code = status.HTTP_200_OK
    return _read(row)


def _batch_status(results: list[tuple[object, bool]]) -> int:
    if results and all(not created for _row, created in results):
        return status.HTTP_200_OK
    return status.HTTP_201_CREATED


@router.post(
    "/batch",
    response_model=list[PredictionRead],
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: {
            "model": list[PredictionRead],
            **json_example(
                [examples.PREDICTION_READ],
                description="Every item replayed an existing row",
            ),
        },
        status.HTTP_201_CREATED: json_example([examples.PREDICTION_READ]),
        **error_responses(*_ERRORS, REFERENCE_NOT_FOUND),
    },
)
def create_predictions_batch(
    payload: Annotated[
        PredictionBatchCreate,
        Body(
            openapi_examples={
                "two_items": {
                    "summary": "Log two predictions in one transaction",
                    "value": examples.PREDICTION_BATCH_CREATE,
                }
            }
        ),
    ],
    response: Response,
    session: DbSession,
) -> list[PredictionRead]:
    """Log many predictions in one transaction with per-item idempotency."""
    if not payload.items:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="items must be a non-empty list",
        )
    try:
        results = insert_predictions(session, payload.items)
    except (ModelNotFoundError, DatasetNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    response.status_code = _batch_status(results)
    return [_read(row) for row, _created in results]


@router.get(
    "",
    response_model=list[PredictionRead],
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: json_example([examples.PREDICTION_READ]),
        **error_responses(*_ERRORS),
    },
)
def list_logged_predictions(
    session: DbSession,
    model_id: uuid.UUID | None = Query(default=None),
    request_id: str | None = Query(
        default=None,
        description=(
            "Stored request id. Matches rows logged through this catalog route. "
            "Classify and detect store a hash of the request_id they receive, so "
            "it does not match the value sent to them; use correlation_id for "
            "those rows"
        ),
    ),
    correlation_id: str | None = Query(
        default=None,
        description=(
            "X-Request-ID header of the classify, detect or batch request that "
            "logged the row"
        ),
    ),
    source: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[PredictionRead]:
    """List predictions newest-first. Requires ``X-API-Key``."""
    try:
        rows = list_predictions(
            session,
            model_id=model_id,
            request_id=request_id,
            correlation_id=correlation_id,
            source=source,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return [_read(r) for r in rows]


@router.get(
    "/{prediction_id}",
    response_model=PredictionRead,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: json_example(examples.PREDICTION_READ),
        **error_responses(*_ERRORS, PREDICTION_NOT_FOUND),
    },
)
def get_prediction(
    prediction_id: Annotated[uuid.UUID, Path(examples=[examples.PREDICTION_ID])],
    session: DbSession,
) -> PredictionRead:
    """Fetch one prediction by id. Requires ``X-API-Key``."""
    try:
        row = get_prediction_by_id(session, prediction_id)
    except PredictionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _read(row)
