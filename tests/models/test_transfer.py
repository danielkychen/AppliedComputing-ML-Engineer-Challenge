"""Transfer one model between two SQLite catalogs with foreign keys enforced."""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, select

from models.db import transfer as transfer_module
from models.db.repositories.evaluations import (
    EvaluationRequiredError,
    create_evaluation,
)
from models.db.repositories.job_runs import create_job_run, job_matches_model
from models.db.repositories.models import (
    ModelAliasError,
    get_model_by_id,
    get_model_by_name_alias,
    retire_model,
    set_alias,
)
from models.db.repositories.training_runs import get_training_run
from models.db.session import reset_engine
from models.db.settings import ENV_DATABASE_ENABLED, ENV_DATABASE_URL
from models.db.tables import (
    CatalogFile,
    Dataset,
    Evaluation,
    JobRun,
    ModelRecord,
    Prediction,
    TrainingRun,
)
from models.db.transfer import (
    DatasetRow,
    EvaluationRow,
    FileRow,
    JobRunRow,
    ModelRow,
    ModelTransfer,
    TrainingRunRow,
    TransferConflictError,
    TransferError,
    export_model,
    import_model,
    main,
    read_bundle_model,
)
from models.serving_metadata import METADATA_NAME
from models.similarity.index import INDEX_MANIFEST_NAME
from tests.models.transfer_support import (
    MODEL_NAME,
    add_dataset,
    add_file,
    add_model,
    add_prediction,
    sqlite_catalog,
)

_TABLES = (
    Dataset,
    CatalogFile,
    ModelRecord,
    TrainingRun,
    JobRun,
    Evaluation,
    Prediction,
)
_ROW_TYPES = (
    DatasetRow,
    FileRow,
    ModelRow,
    TrainingRunRow,
    JobRunRow,
    EvaluationRow,
)


@pytest.fixture
def source(tmp_path: Path) -> Iterator[Session]:
    """Yield a session on the catalog that models are exported from."""
    with Session(sqlite_catalog(tmp_path / "source.db")) as session:
        yield session


@pytest.fixture
def target(tmp_path: Path) -> Iterator[Session]:
    """Yield a session on the catalog that models are imported into."""
    with Session(sqlite_catalog(tmp_path / "target.db")) as session:
        yield session


def _snapshot(session: Session) -> dict[str, dict[uuid.UUID, dict[str, Any]]]:
    """Return every row of every catalog table, by table and id."""
    session.rollback()  # Drop cached state, so this reads what is committed.
    return {
        table.__tablename__: {
            row.id: {column.name: getattr(row, column.name) for column in columns}
            for row in session.exec(select(table))
        }
        for table in _TABLES
        for columns in [table.__table__.columns]
    }


def _edited(transfer: ModelTransfer, edit: Callable[[dict[str, Any]], None]) -> str:
    """Return the document as JSON after ``edit`` changed its payload."""
    payload = transfer.model_dump(mode="json")
    edit(payload)
    return json.dumps(payload)


@pytest.mark.parametrize("row_type", _ROW_TYPES)
def test_every_column_is_transferred(row_type: type) -> None:
    """A new column on a table or read schema can't be dropped silently."""
    columns = {column.name for column in row_type.table.__table__.columns}
    assert set(row_type.model_fields) == columns


def test_model_arrives_with_its_lineage(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    add_prediction(source, lineage.model_id)
    other = add_model(source, tmp_path / "src", version="2", alias=None)

    document = export_model(source, lineage.model_id).model_dump_json()
    result = import_model(target, ModelTransfer.model_validate_json(document))

    before, after = _snapshot(source), _snapshot(target)
    assert after["predictions"] == {}
    assert set(after["model_records"]) == {lineage.model_id}
    assert set(after["training_runs"]) == {lineage.run_id}
    assert set(after["job_runs"]) == {lineage.optimize_id, lineage.validate_id}
    assert set(after["evaluations"]) == {lineage.evaluation_id}
    assert str(other.model_id) not in document
    for table, rows in after.items():
        for row_id, row in rows.items():
            expected = dict(before[table][row_id])
            if table == "model_records":  # set_alias stamps the row.
                expected["updated_at"] = row["updated_at"]
            assert row == expected
    assert result.alias == "production_ready"
    assert not result.reused
    assert target.connection().exec_driver_sql("PRAGMA foreign_key_check").all() == []


def test_import_can_run_again(source: Session, target: Session, tmp_path: Path) -> None:
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)
    import_model(target, transfer)
    first = _snapshot(target)

    result = import_model(target, transfer)

    second = _snapshot(target)
    for state in (first, second):
        state["model_records"][lineage.model_id].pop("updated_at")
    assert second == first
    assert not result.inserted
    assert result.reused["files"] == len(first["files"])


def test_files_and_datasets_are_matched_by_content(
    source: Session, target: Session, tmp_path: Path
) -> None:
    """Rows the target holds under other ids are reused, and references follow."""
    lineage = add_model(source, tmp_path / "src")
    dataset_id = add_dataset(target, tmp_path / "dst" / "toys")
    recipe = add_file(target, tmp_path / "dst" / "r.yml", "recipe", "shared recipe")
    report = add_file(target, tmp_path / "dst" / "r.json", "report", '{"v": 1}')
    export = add_file(target, tmp_path / "dst" / "m.onnx", "export", "graph 1")
    kept = {row.id: row.uri for row in (recipe, report, export)}
    assert dataset_id != lineage.dataset_id
    transfer = export_model(source, lineage.model_id)

    result = import_model(target, transfer)

    assert result.reused == {"datasets": 1, "files": 3}
    run = get_training_run(target, lineage.run_id)
    assert run.recipe_file_id == recipe.id
    assert {run.train_dataset_id, run.val_dataset_id} == {dataset_id}
    assert get_model_by_id(target, lineage.model_id).dataset_id == dataset_id
    evaluation = target.get(Evaluation, lineage.evaluation_id)
    assert evaluation.dataset_id == dataset_id
    assert evaluation.report_file_ids == [str(report.id)]
    optimize = target.get(JobRun, lineage.optimize_id)
    assert [r["file_id"] for r in optimize.artifact_hashes] == [str(export.id)]
    files = _snapshot(target)["files"]
    assert {file_id: files[file_id]["uri"] for file_id in kept} == kept

    # The remapped rows also match on a second run.
    assert not import_model(target, transfer).inserted


def test_new_version_takes_the_alias_and_keeps_predictions(
    source: Session, target: Session, tmp_path: Path
) -> None:
    old = add_model(source, tmp_path / "src")
    import_model(target, export_model(source, old.model_id))
    prediction_id = add_prediction(target, old.model_id)
    before = _snapshot(target)
    new = add_model(source, tmp_path / "src", version="2")

    import_model(target, export_model(source, new.model_id))

    after = _snapshot(target)
    assert after["predictions"] == before["predictions"]
    assert after["predictions"][prediction_id]["model_id"] == old.model_id
    winner = get_model_by_name_alias(target, MODEL_NAME, "production_ready")
    assert winner.id == new.model_id
    old_row = after["model_records"][old.model_id]
    assert (old_row["alias"], old_row["status"]) == (None, "active")


def test_alias_is_left_alone_when_the_model_has_none(
    source: Session, target: Session, tmp_path: Path
) -> None:
    old = add_model(source, tmp_path / "src")
    import_model(target, export_model(source, old.model_id))
    new = add_model(source, tmp_path / "src", version="2", alias=None, passed=False)

    result = import_model(target, export_model(source, new.model_id))

    assert result.alias is None
    winner = get_model_by_name_alias(target, MODEL_NAME, "production_ready")
    assert winner.id == old.model_id
    # The same holds when the transferred model already has an alias here.
    import_model(target, export_model(source, old.model_id, with_alias=False))
    assert get_model_by_id(target, old.model_id).alias == "production_ready"


def test_failing_evaluation_blocks_the_alias_and_every_row(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src", passed=False)
    transfer = export_model(source, lineage.model_id)
    empty = _snapshot(target)
    for dry_run in (True, False):
        with pytest.raises(EvaluationRequiredError):
            import_model(target, transfer, dry_run=dry_run)
        assert _snapshot(target) == empty

    # ``challenger`` needs no passing evaluation, as in ``model_cli promote``.
    set_alias(source, lineage.model_id, "challenger")
    import_model(target, export_model(source, lineage.model_id))
    assert get_model_by_id(target, lineage.model_id).alias == "challenger"


def test_target_evaluation_can_block_the_alias(
    source: Session, target: Session, tmp_path: Path
) -> None:
    """The newest evaluation wins, also when only the target has it."""
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)
    import_model(target, transfer)
    create_evaluation(target, model_id=lineage.model_id, dataset_id=None, passed=False)
    with pytest.raises(EvaluationRequiredError):
        import_model(target, transfer)


@pytest.mark.parametrize("failing", ["set_alias", "evaluations", "commit"])
def test_failure_leaves_the_old_state(
    failing: str,
    source: Session,
    target: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = add_model(source, tmp_path / "src")
    import_model(target, export_model(source, old.model_id))
    before = _snapshot(target)
    new = add_model(source, tmp_path / "src", version="2")
    transfer = export_model(source, new.model_id)

    if failing == "set_alias":

        def _concurrent_promote(*_args: object) -> None:
            raise ModelAliasError("concurrent promote; retry")

        monkeypatch.setattr(transfer_module, "set_alias", _concurrent_promote)
        error: type[Exception] = ModelAliasError
    elif failing == "evaluations":
        target.connection().exec_driver_sql(
            "CREATE TRIGGER fail BEFORE INSERT ON evaluations "
            "BEGIN SELECT RAISE(ABORT, 'boom'); END"
        )
        target.commit()
        error = IntegrityError
    else:

        def _lost_connection() -> None:
            raise ConnectionError("lost")

        monkeypatch.setattr(target, "commit", _lost_connection)
        error = ConnectionError
    with pytest.raises(error):
        import_model(target, transfer)

    assert _snapshot(target) == before


def test_dry_run_changes_nothing(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    empty = _snapshot(target)
    result = import_model(target, export_model(source, lineage.model_id), dry_run=True)
    assert result.inserted["model_records"] == 1
    assert _snapshot(target) == empty


def test_changed_dataset_is_a_conflict(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    add_dataset(target, tmp_path / "dst" / "toys", content="other image")
    before = _snapshot(target)
    with pytest.raises(TransferConflictError, match="datasets .* content_hash is"):
        import_model(target, export_model(source, lineage.model_id))
    assert _snapshot(target) == before


def _set_model(**values: Any) -> Callable[[dict[str, Any]], None]:
    return lambda payload: payload["model"].update(values)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set_model(artifact_uri="/other.pt"), "artifact_uri is .*, not '/other.pt'"),
        (_set_model(variant="b1"), "variant is None, not 'b1'"),
        (_set_model(metrics_json={"top1": 0.9}), "metrics_json is"),
        (
            lambda payload: payload["evaluations"][0].update(passed=False),
            "evaluations .* passed is True, not False",
        ),
        (
            lambda payload: payload["training_runs"][0].update(git_sha="abc"),
            "training_runs .* git_sha is None, not 'abc'",
        ),
    ],
)
def test_changed_row_with_a_known_id_is_a_conflict(
    edit: Callable[[dict[str, Any]], None],
    message: str,
    source: Session,
    target: Session,
    tmp_path: Path,
) -> None:
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)
    import_model(target, transfer)
    before = _snapshot(target)
    with pytest.raises(TransferConflictError, match=message):
        import_model(target, ModelTransfer.model_validate_json(_edited(transfer, edit)))
    assert _snapshot(target) == before


def test_same_version_under_another_id_is_a_conflict(
    source: Session, target: Session, tmp_path: Path
) -> None:
    ours = add_model(source, tmp_path / "src")
    theirs = add_model(target, tmp_path / "dst")
    with pytest.raises(TransferConflictError, match=f"id {theirs.model_id}, not"):
        import_model(target, export_model(source, ours.model_id))


def test_file_id_used_for_other_content_is_a_conflict(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)
    import_model(target, transfer)

    def change_hash(payload: dict[str, Any]) -> None:
        payload["files"][0]["sha256"] = "0" * 64

    with pytest.raises(TransferConflictError, match="exists .* with other content"):
        import_model(
            target, ModelTransfer.model_validate_json(_edited(transfer, change_hash))
        )


def test_retired_models_are_refused(
    source: Session, target: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)
    import_model(target, transfer)
    retire_model(target, lineage.model_id)
    with pytest.raises(TransferError, match="is retired in the target"):
        import_model(target, transfer, dry_run=True)
    retire_model(source, lineage.model_id)
    with pytest.raises(TransferError, match="is retired"):
        export_model(source, lineage.model_id)


def test_reproduced_runs_come_along_without_their_models(
    source: Session, target: Session, tmp_path: Path
) -> None:
    """Ancestor runs are copied; their link waits for their own model."""
    first = add_model(source, tmp_path / "src", alias=None)
    second = add_model(
        source,
        tmp_path / "src",
        version="2",
        alias=None,
        source_run_id=first.run_id,
    )
    third = add_model(
        source, tmp_path / "src", version="3", source_run_id=second.run_id
    )
    transfer = export_model(source, third.model_id)
    assert [run.id for run in transfer.training_runs] == [
        first.run_id,
        second.run_id,
        third.run_id,
    ]

    result = import_model(target, transfer)

    assert len(result.unlinked) == 2
    assert get_training_run(target, first.run_id).model_id is None
    assert get_training_run(target, third.run_id).source_run_id == second.run_id
    assert not import_model(target, transfer).inserted

    import_model(target, export_model(source, first.model_id))
    assert get_training_run(target, first.run_id).model_id == first.model_id
    # The link stays when the later model is transferred again.
    assert len(import_model(target, transfer).unlinked) == 1
    assert get_training_run(target, first.run_id).model_id == first.model_id


def test_unfinished_job_is_completed_by_a_later_transfer(
    source: Session, target: Session, tmp_path: Path
) -> None:
    """An evaluation is recorded just before its validate job finishes."""
    lineage = add_model(source, tmp_path / "src")
    transfer = export_model(source, lineage.model_id)

    def still_running(payload: dict[str, Any]) -> None:
        job = next(
            row for row in payload["job_runs"] if row["id"] == str(lineage.validate_id)
        )
        job.update(status="running", model_id=None, finished_at=None)

    import_model(
        target, ModelTransfer.model_validate_json(_edited(transfer, still_running))
    )
    assert target.get(JobRun, lineage.validate_id).status == "running"
    import_model(target, transfer)
    job = target.get(JobRun, lineage.validate_id)
    assert (job.status, job.model_id) == ("succeeded", lineage.model_id)


def test_jobs_of_the_similarity_embedder_belong_to_its_model(
    source: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    config = add_file(source, tmp_path / "s.yml", "job_config", "similarity")
    job = create_job_run(
        source,
        stage="similarity",
        config_file_id=config.id,
        config_hash=config.sha256,
        resolved_config={"embedder": {"model_id": str(lineage.model_id)}},
    )
    assert job_matches_model(job, get_model_by_id(source, lineage.model_id))
    # It hasn't succeeded, and no evaluation refers to it.
    exported = export_model(source, lineage.model_id)
    assert job.id not in {run.id for run in exported.job_runs}


# --- The document ---------------------------------------------------------


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda p: p.update(format_version=2), "format_version"),
        (lambda p: p.pop("format_version"), "format_version"),
        (lambda p: p.update(predictions=[]), "predictions"),
        (lambda p: p["model"].update(owner="me"), "model.owner"),
        (lambda p: p["files"][0].update(size_bytes="1"), "files.0.size_bytes"),
        (lambda p: p["files"][0].update(kind="binary"), "files.0.kind"),
        (lambda p: p["model"].update(alias="latest"), "model.alias"),
        (lambda p: p["files"].pop(), "refers to rows that are not listed"),
        (lambda p: p["job_runs"].clear(), "refers to rows that are not listed"),
        (lambda p: p["files"].append(p["files"][0]), "duplicate id"),
        (
            lambda p: p["evaluations"][0].update(model_id=str(uuid.uuid4())),
            "refers to rows that are not listed",
        ),
    ],
)
def test_document_is_validated_strictly(
    edit: Callable[[dict[str, Any]], None],
    message: str,
    source: Session,
    tmp_path: Path,
) -> None:
    lineage = add_model(source, tmp_path / "src")
    text = _edited(export_model(source, lineage.model_id), edit)
    with pytest.raises(ValidationError, match=message) as error:
        ModelTransfer.model_validate_json(text)
    assert "input_value" not in str(error.value)


@pytest.mark.parametrize(
    "config",
    [
        {"mlflow": {"tracking_uri": "https://user:hunter2@mlflow.example"}},
        {"mlflow": {"tracking_uri": "https://hunter2@mlflow.example"}},
        {"storage": [{"aws_secret_access_key": "hunter2"}]},
        {"api_key": "hunter2"},
        {"dsn": "host=db user=app password=hunter2"},
        {"uri": "https://blob.example/x?se=1&sig=hunter2"},
        {"uri": "https://blob.example/x?X-Amz-Signature=hunter2"},
    ],
)
def test_credentials_are_never_exported(
    config: dict[str, Any], source: Session, tmp_path: Path
) -> None:
    lineage = add_model(source, tmp_path / "src")
    run = get_training_run(source, lineage.run_id)
    run.resolved_config = config
    source.add(run)
    source.commit()
    with pytest.raises(TransferError, match="look like credentials") as error:
        export_model(source, lineage.model_id)
    assert "training_runs[0].resolved_config" in str(error.value)
    assert "hunter2" not in str(error.value)


def test_harmless_values_are_exported(source: Session, tmp_path: Path) -> None:
    lineage = add_model(source, tmp_path / "src")
    run = get_training_run(source, lineage.run_id)
    run.resolved_config = {
        "max_tokens": 5,
        "api_key": None,
        "uri": "s3://bucket/key",
        "database": "postgresql://app:***@db/catalog",
        "monkey": "business",
    }
    source.add(run)
    source.commit()
    exported = export_model(source, lineage.model_id)
    assert exported.training_runs[0].resolved_config == run.resolved_config


# --- Bundles and the command line -----------------------------------------


def _write_bundle(directory: Path, name: str, payload: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(payload))
    return directory


def _metadata(model_id: uuid.UUID) -> dict[str, Any]:
    return {
        "task": "classification",
        "class_labels": ["a"],
        "input_size": 8,
        "resize": {"height": 8, "width": 8},
        "normalize": {"mean": [0.5] * 3, "std": [0.5] * 3},
        "default_format": "fp32",
        "model_id": str(model_id),
        "training_run_id": "t",
        "optimize_run_id": "o",
        "validate_metrics": {},
    }


def test_bundle_names_its_model(tmp_path: Path) -> None:
    model_id = uuid.uuid4()
    bundle = _write_bundle(tmp_path / "net/1", METADATA_NAME, _metadata(model_id))
    assert read_bundle_model(bundle).model_id == str(model_id)
    assert read_bundle_model(bundle).carries_alias

    index = _write_bundle(
        tmp_path / "net_similarity/1",
        INDEX_MANIFEST_NAME,
        {"embedder": {"model_id": str(model_id)}},
    )
    assert read_bundle_model(index).model_id == str(model_id)
    assert not read_bundle_model(index).carries_alias


@pytest.mark.parametrize(
    ("name", "payload", "message"),
    [
        ("README.md", {}, "No serving bundle at"),
        (METADATA_NAME, {"task": "classification"}, "missing required key"),
        (INDEX_MANIFEST_NAME, {"embedder": None}, "no embedder.model_id"),
        (INDEX_MANIFEST_NAME, [], "Invalid serving bundle"),
    ],
)
def test_broken_bundle_is_refused(
    name: str, payload: object, message: str, tmp_path: Path
) -> None:
    with pytest.raises(TransferError, match=message):
        read_bundle_model(_write_bundle(tmp_path / "net/1", name, payload))


@pytest.fixture
def use_catalog(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Session], None]]:
    """Yield a function that points the CLI at a session's catalog."""

    def point_at(session: Session) -> None:
        url = session.get_bind().url.render_as_string(hide_password=False)
        monkeypatch.setenv(ENV_DATABASE_URL, url)
        monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
        reset_engine()

    yield point_at
    reset_engine()


def test_cli_exports_and_imports(
    source: Session,
    target: Session,
    tmp_path: Path,
    use_catalog: Callable[[Session], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lineage = add_model(source, tmp_path / "src")
    bundle = _write_bundle(
        tmp_path / "net/1", METADATA_NAME, _metadata(lineage.model_id)
    )
    use_catalog(source)
    assert main(["export", "--bundle", str(bundle)]) == 0
    document = capsys.readouterr().out
    saved = tmp_path / "model.json"
    assert main(["export", "--bundle", str(bundle), "--output", str(saved)]) == 0
    assert saved.read_text() == document

    use_catalog(target)
    monkeypatch.setattr("sys.stdin", io.StringIO(document))
    assert main(["import", "--dry-run"]) == 0
    assert f"Checked {MODEL_NAME}" in capsys.readouterr().out
    assert _snapshot(target)["model_records"] == {}

    assert main(["import", "--input", str(saved)]) == 0
    output = capsys.readouterr().out
    assert f"Imported {MODEL_NAME} ({lineage.model_id})" in output
    assert "alias: production_ready" in output
    assert set(_snapshot(target)["model_records"]) == {lineage.model_id}


def test_cli_leaves_the_alias_out_for_a_similarity_index(
    source: Session,
    tmp_path: Path,
    use_catalog: Callable[[Session], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    lineage = add_model(source, tmp_path / "src")
    index = _write_bundle(
        tmp_path / "net_similarity/1",
        INDEX_MANIFEST_NAME,
        {"embedder": {"model_id": str(lineage.model_id)}},
    )
    use_catalog(source)
    assert main(["export", "--bundle", str(index)]) == 0
    model = json.loads(capsys.readouterr().out)["model"]
    assert (model["id"], model["alias"]) == (str(lineage.model_id), None)


def test_cli_reports_errors(
    target: Session,
    tmp_path: Path,
    use_catalog: Callable[[Session], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["import"]) == 1
    assert "database is disabled" in capsys.readouterr().err

    use_catalog(target)
    unknown = _write_bundle(tmp_path / "net/1", METADATA_NAME, _metadata(uuid.uuid4()))
    assert main(["export", "--bundle", str(unknown)]) == 1
    assert "Model not found" in capsys.readouterr().err

    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main(["import"]) == 1
    assert "Transfer failed" in capsys.readouterr().err

    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{tmp_path / 'empty.db'}")
    reset_engine()
    assert main(["export", "--bundle", str(unknown)]) == 1
    assert "no such table" in capsys.readouterr().err


def test_tables_cover_the_catalog() -> None:
    """``_snapshot`` compares every table, so no change goes unnoticed."""
    names = {table.__tablename__ for table in _TABLES}
    assert names == set(SQLModel.metadata.tables)
