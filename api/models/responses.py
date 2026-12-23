"""Response models and builders for inference HTTP routes."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from api.models import examples
from api.services.model_service import CatalogEntry, LoadedBundle, ModelSummary
from models.db.tables.models import ModelRecord
from models.db.tables.predictions import Prediction


class InferenceResponse(BaseModel):
    """JSON body returned by ``/api/v1/classify`` and ``/api/v1/detect``."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [examples.CLASSIFY_RESPONSE]}
    )

    model_id: UUID | None = None
    model_name: str
    version: str | None = Field(
        default=None,
        description="Serving bundle version that answered the request",
    )
    alias: str | None = None
    architecture: str
    variant: str = Field(description="Model format that answered: fp32 or int8")
    degraded: bool = Field(
        default=False,
        description=(
            "True when a fallback format answered because the default format "
            "failed to load, failed at run time or has an open circuit breaker"
        ),
    )
    latency_ms: float
    confidence: float | None = None
    prediction: dict[str, Any]
    prediction_id: UUID | None = Field(
        default=None,
        description=(
            "Stored prediction row id; null when the prediction log write "
            "failed (for example, the catalog database is unreachable)"
        ),
    )
    request_id: str | None = None
    cached: bool = Field(
        default=False,
        description=(
            "True when the prediction came from the result cache and no "
            "inference ran; latency_ms is then the original inference latency"
        ),
    )


def response_from_bundle(
    *,
    bundle: LoadedBundle,
    prediction: dict[str, Any],
    confidence: float | None,
    latency_ms: float,
    prediction_id: UUID | None,
    request_id: str | None,
    alias: str | None = None,
    cached: bool = False,
) -> InferenceResponse:
    """Build an inference response from an ONNX serving bundle.

    Args:
        bundle: Loaded serving bundle used for the request.
        prediction: Task-specific prediction payload.
        confidence: Top confidence, if any.
        latency_ms: Inference latency in milliseconds.
        prediction_id: Persisted prediction row id, or ``None`` when the
            best-effort log write failed.
        request_id: Optional client request id.
        alias: Optional catalog alias when known.
        cached: Whether the prediction came from the result cache.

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
        version=bundle.version,
        alias=alias,
        architecture="onnx",
        variant=fmt,
        degraded=bool(prediction.get("degraded", False)),
        latency_ms=float(latency_ms),
        confidence=confidence,
        prediction=prediction,
        prediction_id=prediction_id,
        request_id=request_id,
        cached=cached,
    )


def response_from_replay(
    *,
    row: Prediction,
    catalog: ModelRecord | CatalogEntry | None = None,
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
    stored_version = prediction.get("version")
    return InferenceResponse(
        model_id=row.model_id or (catalog.id if catalog is not None else None),
        model_name=row.model_name
        or (catalog.name if catalog is not None else "unknown"),
        version=str(stored_version) if stored_version is not None else None,
        alias=catalog.alias if catalog is not None else None,
        architecture="onnx",
        variant=fmt,
        degraded=bool(prediction.get("degraded", False)),
        latency_ms=float(row.latency_ms or 0.0),
        confidence=row.confidence,
        prediction=prediction,
        prediction_id=row.id,
        request_id=row.request_id,
    )


class SimilarNeighbor(BaseModel):
    """One catalog image returned by ``POST /api/v1/similar``."""

    rank: int = Field(ge=1, description="1 for the most similar image")
    image_id: str = Field(
        description="Image path relative to the dataset root, from image_ids.json"
    )
    score: float = Field(description="Cosine similarity to the query, at most 1")
    label: int = Field(description="Class id of the catalog image")
    label_name: str | None = Field(
        default=None,
        description="Class name from index.json class_names, if the index has them",
    )


class SimilarityResponse(BaseModel):
    """JSON body returned by ``POST /api/v1/similar`` (G14)."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [examples.SIMILAR_RESPONSE]}
    )

    model_name: str = Field(description="Serving name of the similarity index")
    version: str = Field(description="Index version that answered the request")
    variant: str = Field(description="Embedder format that answered: fp32 or int8")
    degraded: bool = Field(
        default=False,
        description=(
            "True when the FP32 embedder answered because the INT8 default "
            "failed to load, failed at run time or has an open circuit breaker"
        ),
    )
    latency_ms: float = Field(description="Embedder run time in milliseconds")
    k: int = Field(description="Number of neighbours returned")
    index_size: int = Field(description="Number of catalog images in the index")
    neighbors: list[SimilarNeighbor] = Field(description="Most similar first")
    cached: bool = Field(
        default=False,
        description=(
            "True when the result came from the result cache and no inference "
            "ran; latency_ms is then the original run time"
        ),
    )


def similarity_response(
    *,
    bundle: LoadedBundle,
    result: dict[str, Any],
    latency_ms: float,
    cached: bool = False,
) -> SimilarityResponse:
    """Build the ``POST /api/v1/similar`` body from a search result payload.

    Args:
        bundle: Similarity bundle that answered.
        result: Payload from ``run_similar`` (or the result cache).
        latency_ms: Embedder run time in milliseconds.
        cached: Whether the result came from the result cache.

    Returns:
        Serialisable similarity response.
    """
    return SimilarityResponse(
        model_name=bundle.name,
        version=bundle.version,
        variant=str(result.get("format") or bundle.default_format),
        degraded=bool(result.get("degraded", False)),
        latency_ms=float(latency_ms),
        k=len(result["neighbors"]),
        index_size=int(result["index_size"]),
        neighbors=[
            SimilarNeighbor.model_validate(item) for item in result["neighbors"]
        ],
        cached=cached,
    )


class ModelVersionInfo(BaseModel):
    """One loaded version of a serving model in ``GET /api/v1/models``."""

    version: str
    model_id: str = Field(
        description=(
            "Catalog model id from metadata.json; for a similarity index, the "
            "catalog id of the checkpoint its embedder was exported from"
        )
    )
    formats: list[str] = Field(description="Formats declared in metadata.json")
    loaded_formats: list[str] = Field(description="Formats with a loaded session")
    default_format: str
    input_size: int
    num_classes: int
    load_state: Literal["loaded", "partial"] = Field(
        description="partial when a declared format has no ONNX graph"
    )
    validate_metrics: dict[str, Any] = Field(
        description="Validate metrics copied from metadata.json"
    )
    is_default: bool = Field(
        description="Whether requests without a version use this one"
    )


class ModelInfo(BaseModel):
    """One serving model and its loaded versions."""

    name: str
    task: Literal["classification", "object_detection", "similarity"]
    default_version: str
    pinned_version: str | None = Field(
        default=None,
        description="Version pinned in SERVING_VERSION_PINS, if any",
    )
    versions: list[ModelVersionInfo]


class ModelListResponse(BaseModel):
    """JSON body returned by ``GET /api/v1/models``."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [examples.MODEL_LIST_RESPONSE]}
    )

    models: list[ModelInfo]
    cached: bool = Field(
        default=False,
        description="True when the list came from the metadata cache",
    )


def model_list_response(summaries: list[ModelSummary]) -> ModelListResponse:
    """Build the ``GET /api/v1/models`` body from registry summaries.

    Args:
        summaries: Output of ``ModelService.list_models``.

    Returns:
        Serialisable model list.
    """
    return ModelListResponse(
        models=[
            ModelInfo(
                name=summary.name,
                task=summary.task,
                default_version=summary.default_version,
                pinned_version=summary.pinned_version,
                versions=[
                    ModelVersionInfo(
                        version=item.version,
                        model_id=item.model_id,
                        formats=list(item.formats),
                        loaded_formats=list(item.loaded_formats),
                        default_format=item.default_format,
                        input_size=item.input_size,
                        num_classes=item.num_classes,
                        load_state=item.load_state,
                        validate_metrics=dict(item.validate_metrics),
                        is_default=item.is_default,
                    )
                    for item in summary.versions
                ],
            )
            for summary in summaries
        ]
    )
