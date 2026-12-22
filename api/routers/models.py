"""Serving model registry route: ``GET /api/v1/models``.

Lists the ONNX serving bundles loaded at startup. It reads only the
in-memory registry, so it needs no API key and no catalog database.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from api.deps import get_model_service
from api.models.responses import ModelListResponse, model_list_response
from api.services.model_service import ModelService

router = APIRouter(tags=["models"])
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]


@router.get("/models", response_model=ModelListResponse)
def list_serving_models(service: ServingRegistry) -> ModelListResponse:
    """List loaded models with versions, formats, load state and metrics.

    ``default_version`` is the version that serves ``/classify`` and
    ``/detect`` requests without a ``version`` field: the one pinned in
    ``SERVING_VERSION_PINS``, else the newest loaded version.
    """
    return model_list_response(service.list_models())
