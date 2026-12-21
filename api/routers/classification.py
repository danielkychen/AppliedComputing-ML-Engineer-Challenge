"""Classification inference route backed by ONNX serving bundles."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from sqlmodel import Session

from api.deps import get_db_session
from api.middleware.auth import require_api_key
from api.models.responses import (
    InferenceResponse,
    response_from_bundle,
    response_from_replay,
)
from api.services.inference_service import (
    log_inference_prediction,
    lookup_idempotent_inference,
    require_catalog_for_bundle,
    resolve_serving_bundle,
    run_classify,
)
from api.services.model_service import ModelService
from api.utils.image_processing import read_image_upload

router = APIRouter(tags=["inference"])
DbSession = Annotated[Session, Depends(get_db_session)]


def _model_service(request: Request) -> ModelService:
    """Return the process-wide ONNX model registry from app state."""
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        raise RuntimeError("ModelService is not loaded on app.state")
    return service


@router.post(
    "/classify",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def classify_image(
    request: Request,
    session: DbSession,
    file: Annotated[UploadFile, File(description="RGB image to classify")],
    model_id: Annotated[
        str | None,
        Form(description="Optional catalog model UUID from bundle metadata"),
    ] = None,
    name: Annotated[
        str | None,
        Form(description="Serving bundle name"),
    ] = None,
    version: Annotated[
        str | None,
        Form(description="Optional serving bundle version"),
    ] = None,
    top_k: Annotated[int, Form(ge=1, le=100)] = 5,
    request_id: Annotated[str | None, Form()] = None,
    idempotency_key: Annotated[str | None, Form()] = None,
) -> InferenceResponse:
    """Classify an image with a loaded ONNX classifier bundle."""
    image, _raw, _ctype = read_image_upload(file)
    service = _model_service(request)
    bundle = resolve_serving_bundle(
        service,
        model_kind="classification",
        model_id=model_id,
        name=name,
        version=version,
    )
    catalog = require_catalog_for_bundle(session, bundle)
    replay = None
    if (request_id or "").strip() or (idempotency_key or "").strip():
        replay = lookup_idempotent_inference(
            session,
            model_id=str(catalog.id),
            request_id=request_id,
            idempotency_key=idempotency_key,
        )
    if replay is not None:
        row, catalog = replay
        return response_from_replay(row=row, catalog=catalog)

    prediction, confidence, latency_ms = run_classify(bundle, image, top_k=top_k)
    row, created = log_inference_prediction(
        session,
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        request_id=request_id,
        idempotency_key=idempotency_key,
    )
    if not created:
        return response_from_replay(row=row, catalog=catalog)
    return response_from_bundle(
        bundle=bundle,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        prediction_id=row.id,
        request_id=row.request_id,
        alias=catalog.alias,
    )
