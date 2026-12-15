"""Evaluation catalog table (append-only release-gate records)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import CheckConstraint, Column, DateTime
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel

EVALUATION_STAGES = frozenset({"validate", "ab_test"})
EvaluationStage = Literal["validate", "ab_test"]
_STAGE_SQL_LIST = ", ".join(f"'{stage}'" for stage in sorted(EVALUATION_STAGES))


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Evaluation(SQLModel, table=True):
    """One recorded evaluation of a catalog model on a dataset version."""

    __tablename__ = "evaluations"
    __table_args__ = (
        CheckConstraint(
            f"stage IN ({_STAGE_SQL_LIST})",
            name="ck_evaluations_stage",
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    model_id: uuid.UUID = Field(foreign_key="model_records.id", index=True)
    dataset_id: uuid.UUID | None = Field(
        default=None, foreign_key="datasets.id", index=True
    )
    stage: str = Field(default="validate", max_length=32, index=True)
    passed: bool = Field(default=False, index=True)
    metrics_json: dict[str, Any] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    report_file_ids: list[str] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    job_run_id: uuid.UUID | None = Field(default=None, foreign_key="job_runs.id")
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class EvaluationRead(SQLModel):
    """Serialized evaluation response."""

    id: uuid.UUID
    model_id: uuid.UUID
    dataset_id: uuid.UUID | None = None
    stage: str
    passed: bool
    metrics_json: dict[str, Any] | None = None
    report_file_ids: list[str] | None = None
    job_run_id: uuid.UUID | None = None
    mlflow_run_id: str | None = None
    created_at: datetime
