"""Classification inference route backed by ONNX serving bundles."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile, status
from sqlmodel import Session

from api.deps import (
    get_db_session,
    get_model_service,
    get_result_cache,
    get_settings,
)
from api.middleware.auth import ApiKeyFirstRoute, ApiKeyIdentity, require_api_key
from api.models import examples
from api.models.forms import (
    ClassifierNameField,
    IdempotencyKeyField,
    LegacyNameField,
    ModelIdField,
    RequestIdField,
    TopKField,
    VersionField,
)
from api.models.responses import InferenceResponse
from api.openapi import (
    INFERENCE_ERRORS,
    error_responses,
    json_example,
)
from api.services.cache_service import ResultCache
from api.services.inference_service import merge_model_name, run_classify, run_inference
from api.services.model_service import ModelService
from api.settings import ApiSettings
from api.utils.image_processing import read_image_upload

router = APIRouter(tags=["inference"], route_class=ApiKeyFirstRoute)
Caller = Annotated[ApiKeyIdentity, Depends(require_api_key)]
DbSession = Annotated[Session, Depends(get_db_session)]
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
ResultCacheDep = Annotated[ResultCache, Depends(get_result_cache)]


@router.post(
    "/classify",
    response_model=InferenceResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_200_OK: json_example(examples.CLASSIFY_RESPONSE),
        **error_responses(*INFERENCE_ERRORS),
    },
)
def classify_image(
    request: Request,
    caller: Caller,
    session: DbSession,
    service: ServingRegistry,
    settings: ApiSettingsDep,
    cache: ResultCacheDep,
    file: Annotated[UploadFile, File(description="RGB image to classify")],
    model_id: ModelIdField = None,
    model: ClassifierNameField = None,
    name: LegacyNameField = None,
    version: VersionField = None,
    top_k: TopKField = 5,
    request_id: RequestIdField = None,
    idempotency_key: IdempotencyKeyField = None,
) -> InferenceResponse:
    """Classify an image with a loaded ONNX classifier bundle.

    Pick the model with ``model`` (required when several are loaded) and
    optionally ``version``. The response names the version and format that
    answered; ``cached`` is true for a result-cache hit and ``degraded`` when
    a fallback format answered. A retry with the same ``idempotency_key`` or
    ``request_id`` replays the stored prediction. Both are private to the API
    key that sent them.
    """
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
        client=caller.key_hash,
        request_id=request_id,
        idempotency_key=idempotency_key,
        run=lambda bundle, rgb: run_classify(bundle, rgb, **options),
        cache=cache.for_upload(raw, options=options),
    )
