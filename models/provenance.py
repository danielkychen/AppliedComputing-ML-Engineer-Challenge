"""Trace a published number to its job, model and commit.

The benchmark and Part 1 reports list an MLflow run id, catalog ``model_id``,
git commit and wall time beside their results. Postgres already records those
for every job, so this module reads them once and answers lookups by run id or
model URI.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from models.db.catalog_models import database_catalog_enabled
from models.db.repositories.job_runs import list_job_runs
from models.db.repositories.models import list_models
from models.db.repositories.training_runs import list_training_runs
from models.db.session import get_session
from models.db.tables.job_runs import JobRun
from models.db.tables.training_runs import TrainingRun
from models.mlflow_tracking.lineage import ALIAS_PRODUCTION_READY, STAGE_TRAIN

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAX_ROWS = 1000  # the repositories' own cap


@dataclass(frozen=True)
class RunOrigin:
    """How one succeeded job was run."""

    stage: str
    mlflow_run_id: str
    git_sha: str | None
    seconds: float | None
    model_id: str | None


@dataclass(frozen=True)
class ModelOrigin:
    """Catalog identity of one registered model version."""

    name: str
    model_uri: str
    model_id: str
    alias: str | None


@dataclass(frozen=True)
class Provenance:
    """Catalog lookups for report writers; empty when there is no catalog.

    ``runs`` holds the newest jobs first.
    """

    runs: Mapping[str, RunOrigin] = field(default_factory=dict)
    models: Mapping[str, ModelOrigin] = field(default_factory=dict)

    def model_id(self, model_uri: str | None) -> str | None:
        """Return the catalog id of ``model_uri``, if it has one."""
        origin = self.models.get(model_uri or "")
        return origin.model_id if origin is not None else None

    def latest_run(self, stage: str, model_uri: str | None) -> RunOrigin | None:
        """Return the newest ``stage`` job linked to ``model_uri``."""
        model_id = self.model_id(model_uri)
        if model_id is None:
            return None
        return next(
            (
                run
                for run in self.runs.values()
                if run.stage == stage and run.model_id == model_id
            ),
            None,
        )

    def is_superseded(self, model_uri: str | None) -> bool:
        """Return True when another version of the model is ``production_ready``.

        Models that are not in the catalog, or have no ``production_ready``
        version yet, are never superseded.
        """
        origin = self.models.get(model_uri or "")
        if origin is None or origin.alias == ALIAS_PRODUCTION_READY:
            return False
        return any(
            other.name == origin.name and other.alias == ALIAS_PRODUCTION_READY
            for other in self.models.values()
        )


def _run_origin(row: JobRun | TrainingRun, *, stage: str) -> RunOrigin:
    seconds = None
    if row.finished_at is not None:
        seconds = (row.finished_at - row.created_at).total_seconds()
    return RunOrigin(
        stage=stage,
        mlflow_run_id=str(row.mlflow_run_id),
        git_sha=row.git_sha,
        seconds=seconds,
        model_id=str(row.model_id) if row.model_id is not None else None,
    )


def load_provenance() -> Provenance:
    """Read succeeded jobs and registered models from the catalog.

    Returns:
        The lookups, or empty ones (with a warning) when the catalog is
        disabled or unreachable, so reports can still be written without it.
    """
    if not database_catalog_enabled():
        logger.warning("Catalog disabled: reports will lack model ids and wall times")
        return Provenance()
    try:
        with get_session() as session:
            jobs = list_job_runs(session, status="succeeded", limit=_MAX_ROWS)
            trainings = list_training_runs(session, status="succeeded", limit=_MAX_ROWS)
            models = list_models(session, status=None, limit=_MAX_ROWS)
            origins = [_run_origin(row, stage=row.stage) for row in jobs]
            origins += [_run_origin(row, stage=STAGE_TRAIN) for row in trainings]
            return Provenance(
                runs={run.mlflow_run_id: run for run in origins},
                models={
                    row.mlflow_model_uri: ModelOrigin(
                        name=row.name,
                        model_uri=row.mlflow_model_uri,
                        model_id=str(row.id),
                        alias=row.alias,
                    )
                    for row in models
                    if row.mlflow_model_uri
                },
            )
    except SQLAlchemyError as exc:
        logger.warning(
            "Catalog unavailable (%s): reports will lack model ids and wall times",
            type(exc).__name__,
        )
        return Provenance()


def repo_relative(path: Path | str) -> str:
    """Return ``path`` relative to the repo root, or unchanged if outside it.

    Args:
        path: Path to show in a report or model card.

    Returns:
        A POSIX path that doesn't reveal where the repo is checked out.
    """
    resolved = Path(path).resolve()
    if resolved.is_relative_to(_REPO_ROOT):
        return resolved.relative_to(_REPO_ROOT).as_posix()
    return str(path)


def short_sha(git_sha: str | None) -> str:
    """Abbreviate a commit for a table cell (``n/a`` when unknown)."""
    return git_sha[:7] if git_sha else "n/a"


def format_duration(seconds: float | None) -> str:
    """Render a wall time such as ``45 s``, ``12 min 18 s`` or ``3 h 5 min``."""
    if seconds is None:
        return "n/a"
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"
