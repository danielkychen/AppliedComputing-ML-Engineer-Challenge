"""Thin classify / detect inference routes backed by ``load_model``."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import BaseModel
from sqlmodel import Session

from api.auth import require_api_key
from api.deps import get_db_session
from api.image_upload import read_image_upload
from api.inference_service import (
    load_for_inference,
    log_inference_prediction,
    lookup_idempotent_inference,
    resolve_inference_model_id,
    run_classify,
    run_detect,
)
from models.db.repositories.models import get_model_by_id
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction
from models.loading import LoadedModel

router = APIRouter(tags=["inference"])
DbSession = Annotated[Session, Depends(get_db_session)]


class InferenceResponse(BaseModel):
    """JSON body returned by ``/classify`` and ``/detect``."""

    model_id: UUID
    model_name: str
    alias: str | None = None
    architecture: str
    variant: str
    latency_ms: float
    confidence: float | None = None
    prediction: dict[str, Any]
    prediction_id: UUID
    request_id: str | None = None


def _response_from_loaded(
    *,
    loaded: LoadedModel,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    prediction_id: UUID,
    request_id: str | None,
) -> InferenceResponse:
    return InferenceResponse(
        model_id=UUID(loaded.model_id),
        model_name=loaded.name,
        alias=loaded.alias,
        architecture=loaded.architecture,
        variant=loaded.variant,
        latency_ms=float(latency_ms),
        confidence=confidence,
        prediction=prediction,
        prediction_id=prediction_id,
        request_id=request_id,
    )


def _response_from_replay(
    *,
    row: Prediction,
    catalog: ModelRecord,
) -> InferenceResponse:
    """Build a response from a stored prediction so retries match the DB row."""
    prediction = row.prediction if isinstance(row.prediction, dict) else {}
    return InferenceResponse(
        model_id=row.model_id or catalog.id,
        model_name=row.model_name or catalog.name,
        alias=catalog.alias,
        architecture=catalog.architecture or "",
        variant=catalog.variant or "",
        latency_ms=float(row.latency_ms or 0.0),
        confidence=row.confidence,
        prediction=prediction,
        prediction_id=row.id,
        request_id=row.request_id,
    )


@router.post(
    "/classify",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def classify_image(
    session: DbSession,
    file: Annotated[UploadFile, File(description="RGB image to classify")],
    model_id: Annotated[
        str | None,
        Form(description="Optional catalog model UUID override"),
    ] = None,
    name: Annotated[
        str | None,
        Form(description="Model family name; pairs with alias"),
    ] = None,
    alias: Annotated[
        str,
        Form(description="Catalog alias when resolving by name / default"),
    ] = "production_ready",
    top_k: Annotated[int, Form(ge=1, le=100)] = 5,
    request_id: Annotated[str | None, Form()] = None,
    idempotency_key: Annotated[str | None, Form()] = None,
) -> InferenceResponse:
    """Classify an image with ``production_ready`` (or an explicit model)."""
    image, _raw, _ctype = read_image_upload(file)
    resolved_id = resolve_inference_model_id(
        session,
        model_kind="classification",
        model_id=model_id,
        name=name,
        alias=alias,
    )
    replay = lookup_idempotent_inference(
        session,
        model_id=resolved_id,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if replay is not None:
        row, catalog = replay
        return _response_from_replay(row=row, catalog=catalog)

    loaded = load_for_inference(model_id=resolved_id, expect_detector=False)
    prediction, confidence, latency_ms = run_classify(loaded, image, top_k=top_k)
    row, created = log_inference_prediction(
        session,
        loaded=loaded,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if not created:
        # Race: another writer won the unique key — surface the stored row.
        return _response_from_replay(
            row=row,
            catalog=get_model_by_id(session, resolved_id),
        )
    return _response_from_loaded(
        loaded=loaded,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id,
        request_id=row.request_id,
    )


@router.post(
    "/detect",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def detect_image(
    session: DbSession,
    file: Annotated[UploadFile, File(description="RGB image for detection")],
    model_id: Annotated[
        str | None,
        Form(description="Optional catalog model UUID override"),
    ] = None,
    name: Annotated[
        str | None,
        Form(description="Model family name; pairs with alias"),
    ] = None,
    alias: Annotated[
        str,
        Form(description="Catalog alias when resolving by name / default"),
    ] = "production_ready",
    conf: Annotated[
        float,
        Form(ge=0.0, le=1.0, description="YOLO confidence threshold"),
    ] = 0.25,
    request_id: Annotated[str | None, Form()] = None,
    idempotency_key: Annotated[str | None, Form()] = None,
) -> InferenceResponse:
    """Detect objects with ``production_ready`` YOLO (or an explicit model)."""
    image, _raw, _ctype = read_image_upload(file)
    resolved_id = resolve_inference_model_id(
        session,
        model_kind="object_detection",
        model_id=model_id,
        name=name,
        alias=alias,
    )
    replay = lookup_idempotent_inference(
        session,
        model_id=resolved_id,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if replay is not None:
        row, catalog = replay
        return _response_from_replay(row=row, catalog=catalog)

    loaded = load_for_inference(model_id=resolved_id, expect_detector=True)
    prediction, confidence, latency_ms = run_detect(loaded, image, conf=conf)
    row, created = log_inference_prediction(
        session,
        loaded=loaded,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if not created:
        return _response_from_replay(
            row=row,
            catalog=get_model_by_id(session, resolved_id),
        )
    return _response_from_loaded(
        loaded=loaded,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id,
        request_id=row.request_id,
    )
