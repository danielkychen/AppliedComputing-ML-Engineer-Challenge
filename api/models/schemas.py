"""Request and health schemas for the versioned HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from api.models import examples
from models.db.tables.datasets import DatasetCreate
from models.db.tables.models import ModelAliasRequest
from models.db.tables.predictions import PredictionBatchCreate, PredictionCreate

__all__ = [
    "DatasetCreate",
    "HealthResponse",
    "ModelAliasRequest",
    "ModelHealthInfo",
    "PredictionBatchCreate",
    "PredictionCreate",
]


class ModelHealthInfo(BaseModel):
    """Serving status of one model version in the health payload (G5)."""

    model: str
    version: str
    status: Literal["ok", "degraded", "unavailable"] = Field(
        description=(
            "ok: default format serves; degraded: a fallback format serves; "
            "unavailable: no format can serve"
        )
    )
    format: str | None = Field(
        default=None, description="Format the next request would use"
    )
    default_format: str
    retry_after_seconds: int | None = Field(
        default=None,
        description="Seconds until a circuit breaker allows a retry",
    )
    reasons: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health payload returned by ``/health`` and ``/api/v1/health``.

    The status code is 200 for ``ok`` and ``degraded`` and 503 for
    ``unavailable``, so a degraded instance stays in rotation.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [examples.HEALTH_OK]})

    status: Literal["ok", "degraded", "unavailable"] = Field(
        description=(
            "ok; degraded when a model, the database or Redis is impaired; "
            "unavailable when no loaded model can serve"
        )
    )
    database: Literal["ok", "disabled", "unreachable"] = Field(
        description="Catalog database status",
    )
    redis: Literal["ok", "unreachable"] = Field(description="Redis status")
    models: list[ModelHealthInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
