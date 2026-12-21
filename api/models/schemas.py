"""Request and health schemas for the versioned HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from models.db.tables.datasets import DatasetCreate
from models.db.tables.models import ModelAliasRequest
from models.db.tables.predictions import PredictionBatchCreate, PredictionCreate

__all__ = [
    "DatasetCreate",
    "HealthResponse",
    "ModelAliasRequest",
    "PredictionBatchCreate",
    "PredictionCreate",
]


class HealthResponse(BaseModel):
    """Liveness payload returned by ``/health`` and ``/api/v1/health``."""

    status: str = Field(description="``ok`` when the process can serve requests")
    database: str = Field(
        description="``ok``, ``disabled``, or ``unreachable`` catalog status",
    )
