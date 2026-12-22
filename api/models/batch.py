"""Response models for ``/api/v1/batch`` (G11)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from api.models import examples
from api.models.responses import InferenceResponse

BatchTask = Literal["classify", "detect"]
BatchJobStatus = Literal["queued", "running", "completed", "failed"]
BatchItemStatus = Literal["succeeded", "failed"]


class BatchItemError(BaseModel):
    """Why one image in a batch failed, in the canonical error code style."""

    code: str
    message: str


class BatchItemResult(BaseModel):
    """Outcome for one image in a batch, in upload order."""

    index: int = Field(description="Zero-based position of the image in the batch")
    filename: str | None = None
    status: BatchItemStatus
    result: InferenceResponse | None = None
    error: BatchItemError | None = None


class BatchJobResponse(BaseModel):
    """Status, progress and results of a batch job.

    Inline batches return this body with ``status="completed"``. Queued
    batches return it with ``status="queued"`` and no items; poll
    ``GET /api/v1/batch/{job_id}`` for progress and results.
    """

    model_config = ConfigDict(
        json_schema_extra={"examples": [examples.BATCH_INLINE_RESPONSE]}
    )

    job_id: str
    status: BatchJobStatus
    mode: Literal["inline", "queued"]
    task: BatchTask
    model_name: str
    model_version: str
    total: int
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    items: list[BatchItemResult] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime
    updated_at: datetime
