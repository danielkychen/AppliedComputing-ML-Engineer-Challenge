"""Response models and builders for inference HTTP routes."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel

from api.services.model_service import LoadedBundle
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction


class InferenceResponse(BaseModel):
    """JSON body returned by ``/api/v1/classify`` and ``/api/v1/detect``."""

    model_id: UUID | None = None
    model_name: str
    alias: str | None = None
    architecture: str
    variant: str
    latency_ms: float
    confidence: float | None = None
    prediction: dict[str, Any]
    prediction_id: UUID
    request_id: str | None = None


def response_from_bundle(
    *,
    bundle: LoadedBundle,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    prediction_id: UUID,
    request_id: str | None,
    alias: str | None = None,
) -> InferenceResponse:
    """Build an inference response from an ONNX serving bundle.

    Args:
        bundle: Loaded serving bundle used for the request.
        prediction: Task-specific prediction payload.
        confidence: Top confidence, if any.
        latency_ms: Inference latency in milliseconds.
        prediction_id: Persisted prediction row id.
        request_id: Optional client request id.
        alias: Optional catalog alias when known.

    Returns:
        Serialisable inference response.
    """
    fmt = str(prediction.get("format") or bundle.default_format)
    try:
        model_id = UUID(bundle.model_id)
    except ValueError:
        model_id = None
    return InferenceResponse(
        model_id=model_id,
        model_name=bundle.name,
        alias=alias,
        architecture="onnx",
        variant=fmt,
        latency_ms=float(latency_ms),
        confidence=confidence,
        prediction=prediction,
        prediction_id=prediction_id,
        request_id=request_id,
    )


def response_from_replay(
    *,
    row: Prediction,
    catalog: ModelRecord | None = None,
) -> InferenceResponse:
    """Build a response from a stored prediction so retries match the DB row.

    Args:
        row: Existing prediction log row.
        catalog: Optional catalog model that produced the stored row.

    Returns:
        Serialisable inference response matching the original write.
    """
    prediction = row.prediction if isinstance(row.prediction, dict) else {}
    fmt = str(prediction.get("format") or "onnx")
    return InferenceResponse(
        model_id=row.model_id or (catalog.id if catalog is not None else None),
        model_name=row.model_name
        or (catalog.name if catalog is not None else "unknown"),
        alias=catalog.alias if catalog is not None else None,
        architecture="onnx",
        variant=fmt,
        latency_ms=float(row.latency_ms or 0.0),
        confidence=row.confidence,
        prediction=prediction,
        prediction_id=row.id,
        request_id=row.request_id,
    )
