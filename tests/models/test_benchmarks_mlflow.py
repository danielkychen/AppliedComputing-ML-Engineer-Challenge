"""Benchmarks report discovery via MLflow optimize runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
    STAGE_OPTIMIZE,
)
from models.mlflow_tracking.search import search_runs_by_stage
from models.mlflow_tracking.stage_runs import (
    OptimizeRunSpec,
    ValidateRunSpec,
    flatten_export_file_latency_errors,
    flatten_export_file_metrics,
    log_optimize_run,
    log_validate_run,
)
from models.optimization.report import (
    collect_rows,
    metric_stem_to_artifact,
    rows_from_optimize_run,
    write_benchmark_report,
)


def _log_optimize(
    *,
    experiment_name: str,
    export_dir: Path | None,
    files: dict,
    model_uri: str = "models:/demo/1",
    architecture: str = "efficientnet",
    variant: str = "efficientnet_b0",
    model_type: str = "classification",
    extra_params: dict[str, str] | None = None,
    config_path: str | None = None,
) -> str:
    export_metrics = {"files": files}
    params: dict[str, str] = {
        "experiment": experiment_name,
        "architecture": architecture,
        "variant": variant,
        "image_size": "224",
        "batch_size": "1",
        "mlflow_model_uri": model_uri,
    }
    if extra_params:
        params.update(extra_params)
    if export_dir is not None:
        params["export_dir"] = str(export_dir.resolve())
    params.update(flatten_export_file_latency_errors(export_metrics))
    result = log_optimize_run(
        OptimizeRunSpec(
            experiment_name=experiment_name,
            model_type=model_type,
            architecture=architecture,
            variant=variant,
            params=params,
            metrics=flatten_export_file_metrics(export_metrics),
            candidate_model_uri=model_uri,
            config_path=config_path,
        )
    )
    return result.run_id


def test_search_runs_by_stage_optimize(mlflow_env: Path):
    _log_optimize(
        experiment_name="search_opt",
        export_dir=None,
        files={"model.onnx": {"size_mb": 1.5, "latency_ms_cpu": 3.0}},
    )
    runs = search_runs_by_stage(STAGE_OPTIMIZE)
    assert len(runs) == 1
    assert runs[0].tags["stage"] == "optimize"
    assert "model_onnx__size_mb" in runs[0].metrics


def test_rows_from_optimize_run_roundtrip(mlflow_env: Path):
    export_dir = mlflow_env / "artifacts" / "roundtrip" / "export"
    export_dir.mkdir(parents=True)
    err = "gpu: CUDAExecutionProvider is not available in onnxruntime"
    run_id = _log_optimize(
        experiment_name="roundtrip_opt",
        export_dir=export_dir,
        files={
            "model.onnx": {
                "size_mb": 2.0,
                "latency_ms_cpu": 4.0,
                "latency_cpu": {
                    "p50": 4.0,
                    "p90": 4.5,
                    "p99": 5.0,
                    "mean": 4.1,
                    "std": 0.2,
                    "throughput_ips": 250.0,
                },
                "latency_error": err,
            },
            "model_fp16.engine": {"size_mb": 1.0, "latency_ms_gpu": 0.5},
        },
        model_uri="models:/roundtrip/1",
    )
    run = search_runs_by_stage(STAGE_OPTIMIZE)[0]
    rows = rows_from_optimize_run(run)
    assert len(rows) == 2
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["model.onnx"].size_mb == 2.0
    assert by_artifact["model.onnx"].latency_ms_cpu == 4.0
    assert by_artifact["model.onnx"].p50 == 4.0
    assert by_artifact["model.onnx"].p90 == 4.5
    assert by_artifact["model.onnx"].p99 == 5.0
    assert by_artifact["model.onnx"].throughput_ips == 250.0
    assert by_artifact["model.onnx"].latency_error == err
    assert by_artifact["model_fp16.engine"].latency_ms_gpu == 0.5
    assert by_artifact["model_fp16.engine"].latency_error is None
    assert by_artifact["model.onnx"].run_id == run_id
    assert by_artifact["model.onnx"].model_uri == "models:/roundtrip/1"
    assert by_artifact["model.onnx"].source == "mlflow"
    assert by_artifact["model.onnx"].export_dir == str(export_dir.resolve())
    assert by_artifact["model.onnx"].model_type == "efficientnet"


def test_collect_rows_from_mlflow(mlflow_env: Path):
    _log_optimize(
        experiment_name="mlflow_a",
        export_dir=None,
        files={"model.onnx": {"size_mb": 3.0, "latency_ms_cpu": 5.0}},
        model_uri="models:/a/1",
    )
    _log_optimize(
        experiment_name="mlflow_b",
        export_dir=None,
        files={"model.onnx": {"size_mb": 4.0, "latency_ms_cpu": 6.0}},
        model_uri="models:/b/1",
        architecture="resnet",
        variant="resnet50",
    )
    rows = collect_rows()
    assert len(rows) == 2
    by_exp = {row.experiment: row for row in rows}
    assert by_exp["mlflow_a"].model_type == "efficientnet"
    assert by_exp["mlflow_b"].model_type == "resnet"
    assert all(row.source == "mlflow" for row in rows)
    assert all(row.run_id for row in rows)


def test_collect_rows_ignores_disk_exports(mlflow_env: Path, tmp_path: Path):
    export_dir = tmp_path / "disk_only" / "export"
    export_dir.mkdir(parents=True)
    (export_dir / "export_metrics.json").write_text(
        json.dumps(
            {
                "files": {
                    "model.onnx": {"size_mb": 7.0, "latency_ms_cpu": 11.0},
                }
            }
        )
    )
    rows = collect_rows()
    assert rows == []


def test_collect_rows_newest_wins_same_export_dir(mlflow_env: Path, tmp_path: Path):
    shared = tmp_path / "shared" / "export"
    shared.mkdir(parents=True)
    old_id = _log_optimize(
        experiment_name="shared_opt",
        export_dir=shared,
        files={"model.onnx": {"size_mb": 9.0, "latency_ms_cpu": 20.0}},
        model_uri="models:/shared/old",
    )
    new_id = _log_optimize(
        experiment_name="shared_opt",
        export_dir=shared,
        files={"model.onnx": {"size_mb": 8.0, "latency_ms_cpu": 15.0}},
        model_uri="models:/shared/new",
    )
    rows = collect_rows()
    assert len(rows) == 1
    assert rows[0].run_id == new_id
    assert rows[0].run_id != old_id
    assert rows[0].size_mb == 8.0
    assert rows[0].latency_ms_cpu == 15.0
    assert rows[0].model_uri == "models:/shared/new"


def test_unbatched_rows_label_timed_benchmark_batch(mlflow_env: Path):
    _log_optimize(
        experiment_name="batch_label",
        export_dir=None,
        files={
            "pytorch": {
                "size_mb": 5.0,
                "batch_size": 8,
                "latency_ms_cpu": 9.0,
            },
            "model.onnx": {
                "size_mb": 2.0,
                "batch_size": 8,
                "latency_ms_cpu": 4.0,
            },
        },
        extra_params={"batch_size": "1", "batch_sizes": "8"},
    )
    run = search_runs_by_stage(STAGE_OPTIMIZE)[0]
    rows = rows_from_optimize_run(run)
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].batch_size == 8
    assert by_artifact["model.onnx"].batch_size == 8


def test_unbatched_rows_fall_back_to_batch_sizes_param(mlflow_env: Path):
    _log_optimize(
        experiment_name="batch_param",
        export_dir=None,
        files={"model.onnx": {"size_mb": 2.0, "latency_ms_cpu": 4.0}},
        extra_params={"batch_size": "1", "batch_sizes": "8"},
    )
    run = search_runs_by_stage(STAGE_OPTIMIZE)[0]
    rows = rows_from_optimize_run(run)
    assert len(rows) == 1
    assert rows[0].batch_size == 8


def test_collect_rows_newer_run_drops_omitted_batch_sizes(
    mlflow_env: Path, tmp_path: Path
):
    shared = tmp_path / "sweep" / "export"
    shared.mkdir(parents=True)
    sweep_files = {
        "model.onnx": {
            "size_mb": 2.0,
            "batch_size": 1,
            "latency_ms_cpu": 4.0,
            "latency_cpu": {"p50": 4.0, "throughput_ips": 250.0},
            "batches": {
                "1": {
                    "size_mb": 2.0,
                    "batch_size": 1,
                    "latency_ms_cpu": 4.0,
                    "latency_cpu": {"p50": 4.0, "throughput_ips": 250.0},
                },
                "8": {
                    "size_mb": 2.0,
                    "batch_size": 8,
                    "latency_ms_cpu": 11.0,
                    "latency_cpu": {"p50": 11.0, "throughput_ips": 720.0},
                },
            },
        }
    }
    _log_optimize(
        experiment_name="sweep_opt",
        export_dir=shared,
        files=sweep_files,
        extra_params={"batch_sizes": "1,8"},
    )
    new_id = _log_optimize(
        experiment_name="sweep_opt",
        export_dir=shared,
        files={
            "model.onnx": {
                "size_mb": 2.0,
                "batch_size": 1,
                "latency_ms_cpu": 5.0,
            }
        },
        extra_params={"batch_sizes": "1"},
    )
    rows = collect_rows()
    assert len(rows) == 1
    assert rows[0].run_id == new_id
    assert rows[0].batch_size == 1
    assert rows[0].latency_ms_cpu == 5.0


def test_write_benchmark_report_includes_mlflow_count(mlflow_env: Path, tmp_path: Path):
    _log_optimize(
        experiment_name="report_opt",
        export_dir=None,
        files={"model.onnx": {"size_mb": 2.5, "latency_ms_cpu": 3.5}},
    )
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(output_dir=out)
    assert result["mlflow_optimize_runs"] == 1
    assert result["rows"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["mlflow_optimize_runs"] == 1
    assert "artifacts_root" not in summary
    assert summary["rows"][0]["run_id"]
    assert summary["rows"][0]["model_type"] == "efficientnet"
    assert "run_id" in (out / "comparison.md").read_text()


def test_rows_from_optimize_run_emits_one_row_per_batch(mlflow_env: Path):
    from models.mlflow_tracking.stage_runs import flatten_export_file_metrics

    files = {
        "pytorch": {
            "size_mb": 5.0,
            "batch_size": 1,
            "latency_ms_cpu": 7.0,
            "latency_cpu": {
                "p50": 7.0,
                "p90": 8.0,
                "p99": 9.0,
                "mean": 7.2,
                "std": 0.3,
                "throughput_ips": 140.0,
            },
            "batches": {
                "1": {
                    "size_mb": 5.0,
                    "batch_size": 1,
                    "latency_ms_cpu": 7.0,
                    "latency_cpu": {
                        "p50": 7.0,
                        "p90": 8.0,
                        "p99": 9.0,
                        "mean": 7.2,
                        "std": 0.3,
                        "throughput_ips": 140.0,
                    },
                },
                "8": {
                    "size_mb": 5.0,
                    "batch_size": 8,
                    "latency_ms_cpu": 18.0,
                    "latency_cpu": {
                        "p50": 18.0,
                        "p90": 19.0,
                        "p99": 20.0,
                        "mean": 18.1,
                        "std": 0.4,
                        "throughput_ips": 440.0,
                    },
                },
            },
        },
        "model.onnx": {
            "size_mb": 2.0,
            "batch_size": 1,
            "latency_ms_cpu": 4.0,
            "latency_cpu": {
                "p50": 4.0,
                "p90": 4.5,
                "p99": 5.0,
                "mean": 4.1,
                "std": 0.2,
                "throughput_ips": 250.0,
            },
            "batches": {
                "1": {
                    "size_mb": 2.0,
                    "latency_ms_cpu": 4.0,
                    "latency_cpu": {
                        "p50": 4.0,
                        "p90": 4.5,
                        "p99": 5.0,
                        "mean": 4.1,
                        "std": 0.2,
                        "throughput_ips": 250.0,
                    },
                },
                "8": {
                    "size_mb": 2.0,
                    "latency_ms_cpu": 11.0,
                    "latency_cpu": {
                        "p50": 11.0,
                        "p90": 12.0,
                        "p99": 13.0,
                        "mean": 11.2,
                        "std": 0.3,
                        "throughput_ips": 720.0,
                    },
                },
            },
        },
    }
    flat = flatten_export_file_metrics({"files": files})
    assert flat["model_onnx__latency_ms_cpu"] == 4.0
    assert flat["latency_ms_cpu"] == 4.0
    assert flat["model_onnx__b8__cpu_p50"] == 11.0
    assert flat["pytorch__b1__cpu_p50"] == 7.0
    _log_optimize(
        experiment_name="sweep_opt",
        export_dir=None,
        files=files,
    )
    run = search_runs_by_stage(STAGE_OPTIMIZE)[0]
    rows = rows_from_optimize_run(run)
    keys = {(row.artifact, row.batch_size) for row in rows}
    assert keys == {
        ("pytorch", 1),
        ("pytorch", 8),
        ("model.onnx", 1),
        ("model.onnx", 8),
    }


def test_flatten_stem_inverse_matches_logging():
    files = {
        "model.onnx": {"size_mb": 1.0},
        "model_int8.onnx": {"size_mb": 0.5},
        "model_fp16.engine": {"size_mb": 0.4},
    }
    flat = flatten_export_file_metrics({"files": files})
    for name in files:
        stem = name.replace(".", "_")
        assert metric_stem_to_artifact(stem) == name
        assert f"{stem}__size_mb" in flat


def test_flatten_export_file_latency_errors():
    files = {
        "model.onnx": {
            "size_mb": 1.0,
            "latency_error": "gpu: CUDAExecutionProvider is not available",
        },
        "model_fp16.engine": {"size_mb": 0.4, "latency_ms_gpu": 1.0},
    }
    errors = flatten_export_file_latency_errors({"files": files})
    assert errors == {
        "model_onnx__latency_error": "gpu: CUDAExecutionProvider is not available"
    }


def test_flatten_export_file_latency_errors_truncates():
    long_err = "x" * 600
    errors = flatten_export_file_latency_errors(
        {"files": {"model.onnx": {"latency_error": long_err}}}
    )
    assert len(errors["model_onnx__latency_error"]) == 500
    assert errors["model_onnx__latency_error"].endswith("...")


def _log_validate(
    *,
    model_uri: str,
    metrics: dict[str, float],
    architecture: str = "efficientnet",
    variant: str = "efficientnet_b0",
    model_type: str = MODEL_TYPE_CLASSIFICATION,
    experiment_name: str = "demo_validate",
    config_path: str | None = None,
    artifacts: str | None = None,
    max_batches: str | None = None,
) -> str:
    params = {"model_uri": model_uri, "version": model_uri.rsplit("/", 1)[-1]}
    if artifacts is not None:
        params["artifacts"] = artifacts
    if max_batches is not None:
        params["max_batches"] = max_batches
    result = log_validate_run(
        ValidateRunSpec(
            experiment_name=experiment_name,
            model_type=model_type,
            architecture=architecture,
            variant=variant,
            params=params,
            metrics=metrics,
            candidate_model_uri=model_uri,
            config_path=config_path,
            validation_passed=True,
        )
    )
    return result.run_id


def test_collect_rows_joins_validate_accuracy(mlflow_env: Path):
    _log_optimize(
        experiment_name="join_opt",
        export_dir=None,
        files={
            "pytorch": {"size_mb": 12.0, "latency_ms_cpu": 10.0},
            "model.onnx": {"size_mb": 10.0, "latency_ms_cpu": 5.0},
            "model_int8.onnx": {"size_mb": 4.0, "latency_ms_cpu": 4.0},
            "model_int8_dynamic.onnx": {"size_mb": 4.5, "latency_ms_cpu": 6.0},
        },
        model_uri="models:/join/1",
    )
    _log_validate(
        model_uri="models:/join/1",
        metrics={
            "top1": 0.80,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.02,
        },
    )
    rows = collect_rows()
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].top1 == pytest.approx(0.80)
    assert by_artifact["pytorch"].delta_vs_pytorch == pytest.approx(0.0)
    assert by_artifact["model.onnx"].top1 == pytest.approx(0.80)
    assert by_artifact["model.onnx"].delta_vs_pytorch == pytest.approx(0.0)
    assert by_artifact["model_int8.onnx"].top1 == pytest.approx(0.78)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(-0.02)
    assert by_artifact["model_int8_dynamic.onnx"].top1 is None
    assert by_artifact["model_int8_dynamic.onnx"].delta_vs_pytorch is None


def test_collect_rows_copies_accuracy_across_batch_rows(mlflow_env: Path):
    files = {
        "pytorch": {
            "size_mb": 5.0,
            "batch_size": 1,
            "latency_ms_cpu": 7.0,
            "batches": {
                "1": {"size_mb": 5.0, "latency_ms_cpu": 7.0},
                "8": {"size_mb": 5.0, "latency_ms_cpu": 18.0},
            },
        },
        "model.onnx": {
            "size_mb": 2.0,
            "batch_size": 1,
            "latency_ms_cpu": 4.0,
            "batches": {
                "1": {"size_mb": 2.0, "latency_ms_cpu": 4.0},
                "8": {"size_mb": 2.0, "latency_ms_cpu": 11.0},
            },
        },
    }
    _log_optimize(
        experiment_name="batch_join",
        export_dir=None,
        files=files,
        model_uri="models:/batch/1",
        extra_params={"batch_sizes": "1,8"},
    )
    _log_validate(
        model_uri="models:/batch/1",
        metrics={"top1": 0.75, "onnx_top1_drop": 0.01},
    )
    rows = collect_rows()
    assert {(row.artifact, row.batch_size) for row in rows} == {
        ("pytorch", 1),
        ("pytorch", 8),
        ("model.onnx", 1),
        ("model.onnx", 8),
    }
    pytorch_rows = [row for row in rows if row.artifact == "pytorch"]
    onnx_rows = [row for row in rows if row.artifact == "model.onnx"]
    assert [row.top1 for row in pytorch_rows] == [pytest.approx(0.75)] * 2
    assert [row.top1 for row in onnx_rows] == [pytest.approx(0.74)] * 2
    assert pytorch_rows[0].latency_ms_cpu != pytorch_rows[1].latency_ms_cpu


def test_collect_rows_ignores_other_model_version(mlflow_env: Path):
    _log_optimize(
        experiment_name="version_opt",
        export_dir=None,
        files={"pytorch": {"size_mb": 5.0, "latency_ms_cpu": 7.0}},
        model_uri="models:/versioned/1",
    )
    _log_validate(
        model_uri="models:/versioned/2",
        metrics={"top1": 0.91},
    )
    rows = collect_rows()
    assert len(rows) == 1
    assert rows[0].model_uri == "models:/versioned/1"
    assert rows[0].top1 is None
    assert rows[0].delta_vs_pytorch is None


def test_missing_validate_leaves_accuracy_empty(mlflow_env: Path, tmp_path: Path):
    _log_optimize(
        experiment_name="no_validate",
        export_dir=None,
        files={"model.onnx": {"size_mb": 2.0, "latency_ms_cpu": 4.0}},
        model_uri="models:/missing/1",
    )
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(output_dir=out)
    assert result["rows"] == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rows"][0]["top1"] is None
    assert summary["rows"][0]["map50_95"] is None
    assert summary["rows"][0]["delta_vs_pytorch"] is None
    markdown = (out / "comparison.md").read_text()
    data_lines = [
        line for line in markdown.splitlines() if line.startswith("| no_validate |")
    ]
    assert len(data_lines) == 1
    cells = [cell.strip() for cell in data_lines[0].strip("|").split("|")]
    header = [
        cell.strip()
        for cell in next(
            line for line in markdown.splitlines() if line.startswith("| experiment |")
        )
        .strip("|")
        .split("|")
    ]
    assert cells[header.index("top1")] == ""
    assert cells[header.index("map50_95")] == ""
    assert cells[header.index("delta_vs_pytorch")] == ""
    csv_text = (out / "comparison.csv").read_text()
    assert "delta_vs_pytorch" in csv_text


def test_collect_rows_joins_yolo_map50_95(mlflow_env: Path):
    _log_optimize(
        experiment_name="yolo_opt",
        export_dir=None,
        files={
            "pytorch": {"size_mb": 6.0, "latency_ms_cpu": 20.0},
            "model.onnx": {"size_mb": 6.0, "latency_ms_cpu": 12.0},
            "model_int8.onnx": {"size_mb": 3.0, "latency_ms_cpu": 15.0},
        },
        model_uri="models:/yolo/1",
        architecture="yolo",
        variant="yolov8n",
        model_type=MODEL_TYPE_DETECTION,
    )
    _log_validate(
        model_uri="models:/yolo/1",
        architecture="yolo",
        variant="yolov8n",
        model_type=MODEL_TYPE_DETECTION,
        metrics={
            "map50_95": 0.40,
            "onnx_map50_95_drop": 0.01,
            "onnx_int8_map50_95_drop": 0.03,
        },
    )
    rows = collect_rows()
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].map50_95 == pytest.approx(0.40)
    assert by_artifact["pytorch"].top1 is None
    assert by_artifact["model.onnx"].map50_95 == pytest.approx(0.39)
    assert by_artifact["model_int8.onnx"].map50_95 == pytest.approx(0.37)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(-0.03)


def test_later_pytorch_only_validate_keeps_export_accuracy(mlflow_env: Path):
    _log_optimize(
        experiment_name="partial_validate",
        export_dir=None,
        files={
            "pytorch": {"size_mb": 12.0, "latency_ms_cpu": 10.0},
            "model.onnx": {"size_mb": 10.0, "latency_ms_cpu": 5.0},
            "model_int8.onnx": {"size_mb": 4.0, "latency_ms_cpu": 4.0},
        },
        model_uri="models:/partial/1",
    )
    _log_validate(
        model_uri="models:/partial/1",
        metrics={
            "top1": 0.80,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.02,
        },
    )
    _log_validate(
        model_uri="models:/partial/1",
        metrics={"top1": 0.81},
        experiment_name="partial_validate_pytorch_only",
    )
    rows = collect_rows()
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].top1 == pytest.approx(0.80)
    assert by_artifact["model.onnx"].top1 == pytest.approx(0.80)
    assert by_artifact["model_int8.onnx"].top1 == pytest.approx(0.78)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(-0.02)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(
        by_artifact["model_int8.onnx"].top1 - by_artifact["pytorch"].top1
    )


def test_later_smoke_validate_does_not_replace_full_accuracy(mlflow_env: Path):
    _log_optimize(
        experiment_name="smoke_join",
        export_dir=None,
        files={
            "pytorch": {"size_mb": 12.0, "latency_ms_cpu": 10.0},
            "model.onnx": {"size_mb": 10.0, "latency_ms_cpu": 5.0},
            "model_int8.onnx": {"size_mb": 4.0, "latency_ms_cpu": 4.0},
        },
        model_uri="models:/smoke/1",
    )
    _log_validate(
        model_uri="models:/smoke/1",
        config_path="configs/validate/efficientnet_b0_tiny_imagenet.yml",
        artifacts="pytorch,onnx,onnx_int8",
        metrics={
            "top1": 0.80,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.02,
        },
    )
    _log_validate(
        model_uri="models:/smoke/1",
        experiment_name="smoke_join_validate",
        config_path="configs/validate/efficientnet_b0_tiny_imagenet_smoke.yml",
        artifacts="pytorch,onnx,onnx_int8",
        max_batches="4",
        metrics={
            "top1": 0.10,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.05,
        },
    )
    rows = collect_rows()
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].top1 == pytest.approx(0.80)
    assert by_artifact["model.onnx"].top1 == pytest.approx(0.80)
    assert by_artifact["model_int8.onnx"].top1 == pytest.approx(0.78)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(-0.02)


def test_later_capped_validate_keeps_full_accuracy(mlflow_env: Path, tmp_path: Path):
    shared_cfg = tmp_path / "efficientnet_shared.yml"
    shared_cfg.write_text("eval:\n  batch_size: 64\n")
    _log_optimize(
        experiment_name="capped_join",
        export_dir=None,
        files={
            "pytorch": {"size_mb": 12.0, "latency_ms_cpu": 10.0},
            "model.onnx": {"size_mb": 10.0, "latency_ms_cpu": 5.0},
            "model_int8.onnx": {"size_mb": 4.0, "latency_ms_cpu": 4.0},
        },
        model_uri="models:/capped/1",
    )
    _log_validate(
        model_uri="models:/capped/1",
        config_path=str(shared_cfg),
        artifacts="pytorch,onnx,onnx_int8",
        max_batches="",
        metrics={
            "top1": 0.80,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.02,
        },
    )
    _log_validate(
        model_uri="models:/capped/1",
        experiment_name="capped_join_validate",
        config_path=str(shared_cfg),
        artifacts="pytorch,onnx,onnx_int8",
        max_batches="4",
        metrics={
            "top1": 0.10,
            "onnx_top1_drop": 0.00,
            "onnx_int8_top1_drop": 0.05,
        },
    )
    shared_cfg.write_text("eval:\n  max_batches: 4\n")
    rows = collect_rows()
    by_artifact = {row.artifact: row for row in rows}
    assert by_artifact["pytorch"].top1 == pytest.approx(0.80)
    assert by_artifact["model.onnx"].top1 == pytest.approx(0.80)
    assert by_artifact["model_int8.onnx"].top1 == pytest.approx(0.78)
    assert by_artifact["model_int8.onnx"].delta_vs_pytorch == pytest.approx(-0.02)
