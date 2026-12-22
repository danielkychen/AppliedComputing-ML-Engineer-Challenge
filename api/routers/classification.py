"""Classification inference route backed by ONNX serving bundles."""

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
from api.services.inference_service import merge_model_name, run_classify, run_inference
from api.services.model_service import ModelService
from api.settings import ApiSettings
from api.utils.image_processing import read_image_upload

router = APIRouter(tags=["inference"])
DbSession = Annotated[Session, Depends(get_db_session)]
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
ResultCacheDep = Annotated[ResultCache, Depends(get_result_cache)]


@router.post(
    "/classify",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
)
def classify_image(
    request: Request,
    session: DbSession,
    service: ServingRegistry,
    settings: ApiSettingsDep,
    cache: ResultCacheDep,
    file: Annotated[UploadFile, File(description="RGB image to classify")],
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
    top_k: Annotated[int, Form(ge=1, le=100)] = 5,
    request_id: Annotated[str | None, Form()] = None,
    idempotency_key: Annotated[str | None, Form()] = None,
) -> InferenceResponse:
    """Classify an image with a loaded ONNX classifier bundle."""
    image, raw, _ctype = read_image_upload(file, limits=settings.upload_limits)
    options = {"top_k": top_k}
    return run_inference(
        request=request,
        session=session,
        service=service,
        image=image,
        model_kind="classification",
        model_id=model_id,
        name=merge_model_name(model=model, name=name),
        version=version,
        request_id=request_id,
        idempotency_key=idempotency_key,
        run=lambda bundle, rgb: run_classify(bundle, rgb, **options),
        cache=cache.for_upload(raw, options=options),
    )
