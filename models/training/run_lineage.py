"""Start, succeed, and fail Postgres training-run records."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

import yaml

from models.db.catalog_models import database_catalog_enabled
from models.db.hashing import hash_local_file
from models.db.repositories.files import (
    CatalogFileNotFoundError,
    get_file_by_kind_sha256,
    store_file,
)
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_failed,
    mark_training_run_succeeded,
)
from models.db.session import get_session
from models.db.tables.training_runs import TrainingRun
from models.training.config import ClassifyTrainConfig, DetectTrainConfig, TrainConfig
from models.training.git_state import GitState
from models.training.resolved_config import dump_resolved_train_config
from models.training.tracking import _final_classify_metrics

SUBMITTED_CONFIG_NAME = "submitted_config.yml"
RESOLVED_CONFIG_NAME = "resolved_config.yml"


def _dataset_ids(config: TrainConfig) -> tuple[str | None, str | None]:
    if isinstance(config, DetectTrainConfig):
        return config.data.dataset_id or None, None
    assert isinstance(config, ClassifyTrainConfig)
    train = config.data.train_dataset
    val = config.data.val_dataset
    return (
        train.dataset_id if train else None,
        val.dataset_id if val else None,
    )


def start_training_run(
    config: TrainConfig,
    *,
    git: GitState,
    reproducible: bool,
) -> TrainingRun | None:
    """Snapshot configs, catalog them, and insert a ``running`` run.

    Args:
        config: Loaded train config.
        git: Git SHA / dirty state for this invocation.
        reproducible: Whether the run is considered reproducible.

    Returns:
        Created ``TrainingRun``, or ``None`` when the catalog is disabled.
    """
    if not database_catalog_enabled():
        return None
    if config.source_path is None:
        raise ValueError("Train config is missing source_path")

    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    submitted = output_dir / SUBMITTED_CONFIG_NAME
    shutil.copy2(config.source_path, submitted)

    resolved = dump_resolved_train_config(config)
    resolved_path = output_dir / RESOLVED_CONFIG_NAME
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False))

    digest = hash_local_file(submitted)
    train_id, val_id = _dataset_ids(config)
    with get_session() as session:
        config_file = store_file(session, submitted, "training_config")
        resolved_file = store_file(session, resolved_path, "resolved_config")
        return create_training_run(
            session,
            config_file_id=config_file.id,
            resolved_config_file_id=resolved_file.id,
            resolved_config=resolved,
            config_hash=digest.sha256,
            train_dataset_id=train_id,
            val_dataset_id=val_id,
            git_sha=git.sha,
            git_dirty=git.dirty,
            reproducible=reproducible,
        )


def _artifact_file_id(checkpoint: str | Path | None) -> uuid.UUID | None:
    if not checkpoint:
        return None
    path = Path(str(checkpoint))
    if not path.is_file():
        return None
    digest = hash_local_file(path)
    with get_session() as session:
        try:
            return get_file_by_kind_sha256(
                session, kind="weights", sha256=digest.sha256
            ).id
        except CatalogFileNotFoundError:
            stored = store_file(session, path, "weights")
            return stored.id


def succeed_training_run(
    run: TrainingRun | None,
    config: TrainConfig,
    summary: dict[str, Any],
) -> TrainingRun | None:
    """Mark a run ``succeeded`` after train / catalog / MLflow complete."""
    if run is None:
        return None
    metrics: dict[str, Any] | None
    if isinstance(config, DetectTrainConfig):
        metrics = None
    else:
        metrics = _final_classify_metrics(summary) or None
    with get_session() as session:
        return mark_training_run_succeeded(
            session,
            run.id,
            metrics=metrics,
            mlflow_run_id=summary.get("mlflow_run_id"),
            model_id=summary.get("model_id"),
            artifact_file_id=_artifact_file_id(summary.get("best_checkpoint")),
        )


def fail_training_run(run: TrainingRun | None, error: BaseException | str) -> None:
    """Mark a run ``failed`` with error text. No-op when ``run`` is missing."""
    if run is None:
        return
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    with get_session() as session:
        mark_training_run_failed(session, run.id, text)
