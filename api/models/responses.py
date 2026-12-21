"""Response models and builders for inference HTTP routes."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel

from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction
from models.loading import LoadedModel


class InferenceResponse(BaseModel):
    """JSON body returned by ``/api/v1/classify`` and ``/api/v1/detect``."""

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


def response_from_loaded(
    *,
    loaded: LoadedModel,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    prediction_id: UUID,
    request_id: str | None,
) -> InferenceResponse:
    """Build an inference response from a freshly loaded catalog model.

    Args:
        loaded: Catalog model used for the request.
        prediction: Task-specific prediction payload.
        confidence: Top confidence, if any.
        latency_ms: Inference latency in milliseconds.
        prediction_id: Persisted prediction row id.
        request_id: Optional client request id.

    Returns:
        Serialisable inference response.
    """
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


def response_from_replay(
    *,
    row: Prediction,
    catalog: ModelRecord,
) -> InferenceResponse:
    """Build a response from a stored prediction so retries match the DB row.

    Args:
        row: Existing prediction log row.
        catalog: Catalog model that produced the stored row.

    Returns:
        Serialisable inference response matching the original write.
    """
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
