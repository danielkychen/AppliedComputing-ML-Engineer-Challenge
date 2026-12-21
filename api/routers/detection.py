"""Detection inference route backed by ``load_model``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlmodel import Session

from api.deps import get_db_session
from api.middleware.auth import require_api_key
from api.models.responses import (
    InferenceResponse,
    response_from_loaded,
    response_from_replay,
)
from api.services.inference_service import (
    load_for_inference,
    log_inference_prediction,
    lookup_idempotent_inference,
    resolve_inference_model_id,
    run_detect,
)
from api.utils.image_processing import read_image_upload
from models.db.repositories.models import get_model_by_id

router = APIRouter(tags=["inference"])
DbSession = Annotated[Session, Depends(get_db_session)]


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
        return response_from_replay(row=row, catalog=catalog)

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
        return response_from_replay(
            row=row,
            catalog=get_model_by_id(session, resolved_id),
        )
    return response_from_loaded(
        loaded=loaded,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id,
        request_id=row.request_id,
    )
