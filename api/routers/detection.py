"""Detection inference route backed by ONNX serving bundles."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from sqlmodel import Session

from api.deps import (
    get_db_session,
    get_model_service,
    get_result_cache,
    get_settings,
)
from api.middleware.auth import require_api_key
from api.models.responses import InferenceResponse
from api.services.cache_service import ResultCache
from api.services.inference_service import merge_model_name, run_detect, run_inference
from api.services.model_service import ModelService
from api.settings import ApiSettings
from api.utils.image_processing import read_image_upload

router = APIRouter(tags=["inference"])
DbSession = Annotated[Session, Depends(get_db_session)]
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
ResultCacheDep = Annotated[ResultCache, Depends(get_result_cache)]


@router.post(
    "/detect",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def detect_image(
    request: Request,
    session: DbSession,
    service: ServingRegistry,
    settings: ApiSettingsDep,
    cache: ResultCacheDep,
    file: Annotated[UploadFile, File(description="RGB image for detection")],
    model_id: Annotated[
        str | None,
        Form(description="Optional catalog model UUID from bundle metadata"),
    ] = None,
    model: Annotated[
        str | None,
        Form(description="Serving model name, as listed by GET /api/v1/models"),
    ] = None,
    name: Annotated[
        str | None,
        Form(description="Older alias for model"),
    ] = None,
    version: Annotated[
        str | None,
        Form(
            description=(
                "Serving model version; defaults to the pinned version, else the newest"
            )
        ),
    ] = None,
    conf: Annotated[
        float,
        Form(ge=0.0, le=1.0, description="YOLO confidence threshold"),
    ] = 0.25,
    iou: Annotated[
        float,
        Form(ge=0.0, le=1.0, description="YOLO NMS IoU threshold"),
    ] = 0.45,
    request_id: Annotated[str | None, Form()] = None,
    idempotency_key: Annotated[str | None, Form()] = None,
) -> InferenceResponse:
    """Detect objects with a loaded ONNX YOLO bundle."""
    image, raw, _ctype = read_image_upload(file, limits=settings.upload_limits)
    options = {"conf": conf, "iou": iou}
    return run_inference(
        request=request,
        session=session,
        service=service,
        image=image,
        model_kind="object_detection",
        model_id=model_id,
        name=merge_model_name(model=model, name=name),
        version=version,
        request_id=request_id,
        idempotency_key=idempotency_key,
        run=lambda bundle, rgb: run_detect(bundle, rgb, **options),
        cache=cache.for_upload(raw, options=options),
    )
