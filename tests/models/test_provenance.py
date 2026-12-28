"""Run and model lookups that trace report numbers to catalog jobs."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from models.db.repositories.models import create_model_record, set_alias
from models.db.session import get_session
from models.db.tables.files import CatalogFile
from models.db.tables.job_runs import JobRun
from models.db.tables.models import ModelRecordCreate
from models.db.tables.training_runs import TrainingRun
from models.mlflow_tracking.client import configure_mlflow, start_run
from models.mlflow_tracking.lineage import (
    STAGE_OPTIMIZE,
    STAGE_SIMILARITY,
    STAGE_TRAIN,
    STAGE_VALIDATE,
    lineage_tags,
)
from models.provenance import format_duration, load_provenance, short_sha

_START = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
_SHA = "2c9e608" + "0" * 33


def _add_model(name: str, version: int, *, production: bool = False) -> str:
    with get_session() as session:
        row = create_model_record(
            session,
            ModelRecordCreate(
                name=name,
                model_type="classification",
                artifact_uri=f"/tmp/{name}-{version}.pt",
                mlflow_model_uri=f"models:/{name}/{version}",
                registry_version=str(version),
            ),
        )
        if production:
            set_alias(session, row.id, "production_ready")
        return str(row.id)


def _add_run(
    run_id: str, *, stage: str, model_id: str | None = None, seconds: int = 90
) -> None:
    linked = uuid.UUID(model_id) if model_id else None
    with get_session() as session:
        config = CatalogFile(
            kind="job_config",
            uri=f"/tmp/{run_id}.yml",
            sha256=run_id.ljust(64, "0"),
            size_bytes=1,
        )
        session.add(config)
        session.flush()
        common = {
            "status": "succeeded",
            "config_file_id": config.id,
            "config_hash": "a" * 64,
            "git_sha": _SHA,
            "mlflow_run_id": run_id,
            "model_id": linked,
            "created_at": _START,
            "finished_at": _START + timedelta(seconds=seconds),
        }
        if stage == "train":
            session.add(TrainingRun(**common))
        else:
            session.add(JobRun(stage=stage, **common))
        session.commit()


def test_load_provenance_links_runs_models_and_commits(catalog_db: Path) -> None:
    model_id = _add_model("demo", 1, production=True)
    _add_run("a1", stage="validate", model_id=model_id, seconds=754)
    _add_run("b2", stage="train", model_id=model_id)

    provenance = load_provenance()

    assert provenance.model_id("models:/demo/1") == model_id
    assert provenance.model_id("models:/demo/9") is None
    validate = provenance.latest_run("validate", "models:/demo/1")
    assert validate is not None
    assert (validate.mlflow_run_id, validate.git_sha) == ("a1", _SHA)
    assert validate.seconds == 754
    training = provenance.latest_run("train", "models:/demo/1")
    assert training is not None and training.mlflow_run_id == "b2"
    assert provenance.latest_run("validate", "models:/demo/9") is None


def test_only_versions_replaced_by_production_are_superseded(catalog_db: Path) -> None:
    _add_model("demo", 1)
    _add_model("demo", 2, production=True)
    _add_model("unreleased", 1)

    provenance = load_provenance()

    assert provenance.is_superseded("models:/demo/1")
    assert not provenance.is_superseded("models:/demo/2")
    assert not provenance.is_superseded("models:/unreleased/1")
    assert not provenance.is_superseded("models:/not_in_catalog/1")
    assert not provenance.is_superseded(None)


def test_load_provenance_without_a_catalog_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("models.provenance.database_catalog_enabled", lambda: False)
    with caplog.at_level(logging.WARNING):
        provenance = load_provenance()
    assert not provenance.runs and not provenance.models
    assert "Catalog disabled" in caplog.text


def test_load_provenance_survives_an_unreachable_catalog(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from sqlalchemy.exc import OperationalError

    def refuse():
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr("models.provenance.database_catalog_enabled", lambda: True)
    monkeypatch.setattr("models.provenance.get_session", refuse)
    with caplog.at_level(logging.WARNING):
        assert not load_provenance().runs
    assert "Catalog unavailable (OperationalError)" in caplog.text


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, "n/a"),
        (45.4, "45 s"),
        (738, "12 min 18 s"),
        (3599.6, "1 h 0 min"),
        (11100, "3 h 5 min"),
    ],
)
def test_format_duration(seconds: float | None, expected: str) -> None:
    assert format_duration(seconds) == expected


def test_short_sha() -> None:
    assert short_sha(_SHA) == "2c9e608"
    assert short_sha(None) == "n/a"


def test_benchmark_report_shows_each_production_model_once(
    catalog_db: Path, mlflow_env: Path, tmp_path: Path
) -> None:
    """A rejected challenger is left out; a promoted, re-timed one appears once."""
    from models.optimization.report import write_benchmark_report
    from tests.models.test_benchmarks_mlflow import _log_optimize, _log_validate

    _add_model("kept", 1, production=True)
    _add_model("kept", 2)
    _add_model("promoted", 1)
    promoted_id = _add_model("promoted", 2, production=True)

    def optimize(name: str, version: int, folder: str, latency: float) -> str:
        return _log_optimize(
            experiment_name=f"{name}_optimize",
            export_dir=tmp_path / folder / name,
            files={"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": latency}},
            model_uri=f"models:/{name}/{version}",
        )

    optimize("promoted", 1, "production", 50.0)
    optimize("promoted", 2, "challenger", 60.0)
    kept_run = optimize("kept", 1, "production", 10.0)
    # The newest run in production's folder is a rejected version.
    optimize("kept", 2, "production", 12.0)
    promoted_run = optimize("promoted", 2, "production", 40.0)
    validate_run = _log_validate(model_uri="models:/promoted/2", metrics={"top1": 0.7})
    _log_optimize(
        experiment_name="promoted_embedder",
        export_dir=tmp_path / "embedder",
        files={"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": 5.0}},
        model_uri="models:/promoted/2",
        extra_params={"export_output": "embeddings"},
    )
    _add_run(promoted_run, stage="optimize", seconds=754)

    write_benchmark_report(output_dir=tmp_path / "out")

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    shown = {
        (row["experiment"], row["model_uri"], row["latency_ms_cpu"])
        for row in summary["rows"]
    }
    assert shown == {
        ("kept_optimize", "models:/kept/1", 10.0),
        ("promoted_optimize", "models:/promoted/2", 40.0),
        ("promoted_embedder", "models:/promoted/2", 5.0),
    }
    sources = {source["run_id"]: source for source in summary["sources"]}
    assert {kept_run, promoted_run, validate_run} <= set(sources)
    assert sources[promoted_run]["model_id"] == promoted_id
    assert sources[validate_run]["stage"] == "validate"
    markdown = (tmp_path / "out" / "comparison.md").read_text()
    assert (
        f"| optimize | {promoted_run} | models:/promoted/2 | {promoted_id} "
        "| 2c9e608 | 12 min 34 s |"
    ) in markdown


def test_benchmark_report_is_not_replaced_by_smoke_models(
    catalog_db: Path,
    mlflow_env: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``make demo`` promotes smoke models; full results must survive that."""
    from models.benchmarks_report import main
    from tests.models.test_benchmarks_mlflow import _log_optimize

    out = tmp_path / "out"
    configure_mlflow()

    def add_version(version: int, train_config: str) -> str:
        """Train, promote and export one version, as ``make part1`` does."""
        model_id = _add_model("demo", version, production=True)
        with start_run(
            run_name="demo",
            tags=lineage_tags(
                stage=STAGE_TRAIN,
                model_type="classification",
                architecture="efficientnet",
                variant="efficientnet_b0",
                config_path=train_config,
            ),
        ) as run:
            train_run_id = run.info.run_id
        _add_run(train_run_id, stage="train", model_id=model_id)
        optimize(version, "demo_optimize")
        return model_id

    def optimize(version: int, experiment: str, output: str = "logits") -> None:
        _log_optimize(
            experiment_name=experiment,
            export_dir=tmp_path / f"{experiment}_v{version}",
            files={"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": 1.0}},
            model_uri=f"models:/demo/{version}",
            extra_params={"export_output": output},
        )

    # Only smoke models exist, as in a fresh clone: the report is written.
    add_version(1, "configs/train/demo_smoke.yml")
    assert main(["--output-dir", str(out)]) == 0

    full_id = add_version(2, "configs/train/demo.yml")
    assert main(["--output-dir", str(out)]) == 0
    published = (out / "summary.json").read_text()
    assert "models:/demo/2" in published

    add_version(3, "models/artifacts/part1/demo_smoke/configs/challenger_train.yml")
    # Exporting the smoke model with a full config doesn't make it a full model.
    optimize(3, "demo_embedder", output="embeddings")
    assert main(["--output-dir", str(out)]) == 1
    assert "production_ready for: demo." in capsys.readouterr().err
    assert (out / "summary.json").read_text() == published

    with get_session() as session:
        set_alias(session, uuid.UUID(full_id), "production_ready")
    assert main(["--output-dir", str(out)]) == 0
    rows = json.loads((out / "summary.json").read_text())["rows"]
    assert {row["model_uri"] for row in rows} == {"models:/demo/2"}


@pytest.mark.parametrize(
    "unreadable", [STAGE_OPTIMIZE, STAGE_VALIDATE, STAGE_TRAIN, STAGE_SIMILARITY]
)
def test_benchmark_report_needs_readable_runs(
    catalog_db: Path,
    mlflow_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unreadable: str,
) -> None:
    """An MLflow read error must not replace the published report."""
    from models.optimization import report
    from tests.models.test_benchmarks_mlflow import _log_optimize

    _add_model("demo", 1, production=True)
    _log_optimize(
        experiment_name="demo_optimize",
        export_dir=tmp_path / "export",
        files={"model.onnx": {"size_mb": 1.0, "latency_ms_cpu": 1.0}},
        model_uri="models:/demo/1",
    )
    search = report.search_runs_by_stage

    def fail_on_stage(stage: str, **kwargs):
        if stage == unreadable:
            raise OSError("database is locked")
        return search(stage, **kwargs)

    monkeypatch.setattr(report, "search_runs_by_stage", fail_on_stage)
    out = tmp_path / "out"
    with pytest.raises(report.BenchmarkReportError, match="database is locked"):
        report.write_benchmark_report(output_dir=out)
    assert not out.exists()


def test_part1_report_lists_runs_models_and_commits(
    catalog_db: Path, mlflow_env: Path, tmp_path: Path
) -> None:
    from models.part1 import write_part1_report
    from tests.models.test_part1 import _write_job_summaries

    name = "efficientnet_b0_tiny_imagenet"
    baseline_id = _add_model(name, 1, production=True)
    candidate_id = _add_model(name, 2)
    _add_run("c1", stage="validate", model_id=baseline_id, seconds=754)
    _add_run("d2", stage="ab_test")
    _add_run("e3", stage="train", model_id=baseline_id, seconds=11100)
    root = tmp_path / "repo"
    _write_job_summaries(root)
    artifacts = root / "models" / "artifacts"
    # Validate writes its JSON before the MLflow run exists, so it has no run id.
    validate_path = next(artifacts.rglob("validation_metrics.json"))
    validate_path.write_text(
        json.dumps({"model_uri": f"models:/{name}/1", "validation_passed": 1})
    )
    next(artifacts.rglob("ab_test_report.json")).write_text(
        json.dumps(
            {
                "mlflow_run_id": "d2",
                "challenger_wins": False,
                "baseline_model_uri": f"models:/{name}/1",
                "candidate_model_uri": f"models:/{name}/2",
            }
        )
    )

    dest = write_part1_report(name, root=root, dest_root=tmp_path / "out")

    assert json.loads((dest / "validate.json").read_text())["provenance"] == {
        "run_id": "c1",
        "git_sha": _SHA,
        "wall_time": "12 min 34 s",
        "model_id": baseline_id,
    }
    ab_test = (dest / "ab_test.md").read_text()
    assert f"- `candidate_model_id`: {candidate_id}" in ab_test
    index = (dest / "index.md").read_text()
    assert (
        "| [validate](validate.md) | `validation_passed`: yes | `c1` "
        "| 2c9e608 | 12 min 34 s |"
    ) in index
    assert "| [ab_test](ab_test.md) | `challenger_wins`: no | `d2` " in index
    assert (
        f"| `models:/{name}/1` | baseline | production_ready | {baseline_id} "
        "| `e3` | 2c9e608 | 3 h 5 min |"
    ) in index
    assert f"| `models:/{name}/2` | challenger | none | {candidate_id} " in index
