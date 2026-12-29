"""Image similarity search route backed by a similarity index bundle."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile, status

from api.deps import get_model_service, get_result_cache, get_settings
from api.middleware.auth import ApiKeyFirstRoute, require_api_key
from api.models import examples
from api.models.forms import (
    DEFAULT_SIMILAR_K,
    SimilarityNameField,
    SimilarKField,
    VersionField,
)
from api.models.responses import SimilarityResponse
from api.openapi import SIMILARITY_ERRORS, error_responses, json_example
from api.services.cache_service import ResultCache
from api.services.model_service import ModelService
from api.services.similarity_service import find_similar
from api.settings import ApiSettings
from api.utils.image_processing import read_image_upload

router = APIRouter(tags=["inference"], route_class=ApiKeyFirstRoute)
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
ResultCacheDep = Annotated[ResultCache, Depends(get_result_cache)]


@router.post(
    "/similar",
    response_model=SimilarityResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: json_example(examples.SIMILAR_RESPONSE),
        **error_responses(*SIMILARITY_ERRORS),
    },
)
def similar_images(
    request: Request,
    service: ServingRegistry,
    settings: ApiSettingsDep,
    cache: ResultCacheDep,
    file: Annotated[UploadFile, File(description="RGB query image")],
    model: SimilarityNameField = None,
    version: VersionField = None,
    k: SimilarKField = DEFAULT_SIMILAR_K,
) -> SimilarityResponse:
    """Return the ``k`` catalog images most similar to the uploaded image.

    The image is embedded with the index's embedder (the penultimate layer of
    the classifier) and compared by cosine similarity with every catalog
    image. Pick the index with ``model`` (required when several are loaded)
    and optionally ``version``. Each neighbour has its image id, score, and
    class id and name. ``cached`` is true for a result-cache hit and
    ``degraded`` when a fallback format answered.
    """
    image, raw, _ctype = read_image_upload(file, limits=settings.upload_limits)
    return find_similar(
        request=request,
        service=service,
        image=image,
        name=model,
        version=version,
        k=k,
        cache=cache.for_upload(raw, options={"k": k}),
    )
