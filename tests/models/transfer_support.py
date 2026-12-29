"""A catalog model with full lineage, for the transfer tests.

The SQLite tests (``tests/models/test_transfer.py``) and the Postgres test
(``tests/integration/test_transfer_postgres.py``) both transfer this model.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlmodel import Session

from models.db.repositories.datasets import create_dataset
from models.db.repositories.evaluations import create_evaluation
from models.db.repositories.files import store_file
from models.db.repositories.job_runs import create_job_run, mark_job_run_succeeded
from models.db.repositories.models import create_model_record, set_alias
from models.db.repositories.predictions import insert_prediction
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import create_db_engine, init_db
from models.db.settings import DatabaseSettings
from models.db.tables import (
    CatalogFile,
    DatasetCreate,
    ModelRecordCreate,
    PredictionCreate,
)

MODEL_NAME = "tiny_net"


@dataclass(frozen=True)
class Lineage:
    """Ids of the rows ``add_model`` created."""

    model_id: uuid.UUID
    dataset_id: uuid.UUID
    run_id: uuid.UUID
    optimize_id: uuid.UUID
    validate_id: uuid.UUID
    evaluation_id: uuid.UUID


def sqlite_catalog(path: Path) -> Engine:
    """Return a migrated SQLite catalog that enforces foreign keys."""
    settings = DatabaseSettings(enabled=True, url=f"sqlite:///{path}")
    engine = create_db_engine(settings)
    init_db(settings, engine=engine)

    # After the migrations, which rebuild some tables.
    @event.listens_for(engine, "connect")
    def _enforce_foreign_keys(connection, _record) -> None:
        connection.execute("PRAGMA foreign_keys=ON")

    return engine


def add_file(session: Session, path: Path, kind: str, content: str) -> CatalogFile:
    """Write ``content`` to ``path`` and catalog it as ``kind``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return store_file(session, path, kind)


def add_dataset(session: Session, root: Path, *, content: str = "image") -> uuid.UUID:
    """Register ``toys@1``, whose content hash depends on ``content``."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.txt").write_text(content)
    return create_dataset(
        session,
        DatasetCreate(
            slug="toys", display_name="Toys", format="image_folder", root_uri=str(root)
        ),
    ).id


def add_model(
    session: Session,
    root: Path,
    *,
    version: str = "1",
    alias: str | None = "production_ready",
    passed: bool = True,
    source_run_id: uuid.UUID | None = None,
) -> Lineage:
    """Add one trained, optimized and validated model version.

    The validate job is linked to the model by ``model_id``; the optimize job
    only by its resolved weights, as real optimize jobs are.

    Args:
        session: Open session on the catalog to fill.
        root: Directory for the dataset and the cataloged files.
        version: Registry version.
        alias: Alias to set, if any.
        passed: Outcome of the evaluation.
        source_run_id: Training run that this version reproduces.

    Returns:
        Ids of the rows created.
    """
    files = root / f"v{version}"
    dataset_id = add_dataset(session, root / "toys")
    config = add_file(session, files / "train.yml", "training_config", f"v: {version}")
    recipe = add_file(session, root / "recipe.yml", "recipe", "shared recipe")
    weights = add_file(session, files / "best.pt", "weights", f"weights {version}")
    run = create_training_run(
        session,
        config_file_id=config.id,
        config_hash=config.sha256,
        resolved_config={"model": {"architecture": "tiny"}, "lr": 0.1},
        train_dataset_id=dataset_id,
        val_dataset_id=dataset_id,
        recipe_file_id=recipe.id,
        recipe_hash=recipe.sha256,
        source_run_id=source_run_id,
    )
    model = create_model_record(
        session,
        ModelRecordCreate(
            name=MODEL_NAME,
            model_type="classification",
            artifact_uri=weights.uri,
            dataset_id=dataset_id,
            artifact_file_id=weights.id,
            metrics_json={"top1": 0.75},
            mlflow_model_uri=f"models:/{MODEL_NAME}/{version}",
            registry_version=version,
        ),
    )
    mark_training_run_succeeded(
        session, run.id, model_id=model.id, artifact_file_id=weights.id
    )

    export = add_file(session, files / "model.onnx", "export", f"graph {version}")
    job_config = add_file(session, files / "job.yml", "job_config", f"job: {version}")
    optimize = create_job_run(
        session,
        stage="optimize",
        config_file_id=job_config.id,
        config_hash=job_config.sha256,
        resolved_config={"weights_resolution": {"model_id": str(model.id)}},
        dataset_id=dataset_id,
    )
    mark_job_run_succeeded(
        session,
        optimize.id,
        artifact_hashes=[
            {
                "kind": "export",
                "sha256": export.sha256,
                "uri": export.uri,
                "file_id": str(export.id),
            }
        ],
    )
    validate = create_job_run(
        session,
        stage="validate",
        config_file_id=job_config.id,
        config_hash=job_config.sha256,
        dataset_id=dataset_id,
    )
    report = add_file(session, files / "report.json", "report", f'{{"v": {version}}}')
    evaluation = create_evaluation(
        session,
        model_id=model.id,
        dataset_id=dataset_id,
        passed=passed,
        metrics={"top1": 0.75},
        report_file_ids=[str(report.id)],
        job_run_id=validate.id,
    )
    mark_job_run_succeeded(session, validate.id, model_id=model.id)
    if alias:
        set_alias(session, model.id, alias)
    return Lineage(
        model_id=model.id,
        dataset_id=dataset_id,
        run_id=run.id,
        optimize_id=optimize.id,
        validate_id=validate.id,
        evaluation_id=evaluation.id,
    )


def add_prediction(session: Session, model_id: uuid.UUID) -> uuid.UUID:
    """Log one prediction for ``model_id`` and return its id."""
    payload = PredictionCreate(model_id=model_id, prediction={"label": 1})
    row, _ = insert_prediction(session, payload)
    return row.id
