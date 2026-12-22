"""Serving model registry route: ``GET /api/v1/models``.

Lists the ONNX serving bundles loaded at startup. It reads only the
in-memory registry and the Redis cache (G10), so it needs no API key and no
catalog database.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from api.deps import get_model_service, get_result_cache
from api.models.responses import ModelListResponse
from api.openapi import RATE_LIMITED, error_responses
from api.services.cache_service import ResultCache
from api.services.model_service import ModelService

router = APIRouter(tags=["models"])
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ResultCacheDep = Annotated[ResultCache, Depends(get_result_cache)]


@router.get(
    "/models",
    response_model=ModelListResponse,
    responses=error_responses(RATE_LIMITED),
)
async def list_serving_models(
    service: ServingRegistry, cache: ResultCacheDep
) -> ModelListResponse:
    """List loaded models with versions, formats, load state and metrics.

    ``default_version`` is the version that serves ``/classify`` and
    ``/detect`` requests without a ``version`` field: the one pinned in
    ``SERVING_VERSION_PINS``, else the newest loaded version. ``cached`` says
    whether the list came from the Redis cache.
    """
    return await cache.model_list(service)
