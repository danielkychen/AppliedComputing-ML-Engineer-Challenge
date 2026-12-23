"""Tests for YOLO optimize export with mocked Ultralytics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from models.optimization.config import (
    BenchmarkConfig,
    DetectCalibrationConfig,
    DetectOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
    load_optimize_config,
)
from models.optimization.pipeline import run_optimize
from models.optimization.tensorrt_utils import TensorRTStatus
from models.optimization.yolo_export import export_yolo, resolve_export_path
from models.training.config import DatasetSpec


@pytest.fixture(autouse=True)
def _disable_optimize_mlflow_logging(monkeypatch):
    from models.mlflow_tracking.stage_runs import OptimizeTrackingResult

    monkeypatch.setattr(
        "models.optimization.pipeline.log_optimize_run",
        lambda *args, **kwargs: OptimizeTrackingResult(run_id="test-optimize-run"),
    )


def test_resolve_export_path_from_string(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    assert resolve_export_path(str(onnx), tmp_path, (".onnx",)) == onnx


def test_resolve_export_path_fallback_glob(tmp_path: Path):
    onnx = tmp_path / "weights.onnx"
    onnx.write_bytes(b"onnx")
    resolved = resolve_export_path("missing.onnx", tmp_path, (".onnx",))
    assert resolved == onnx


def test_resolve_export_path_excludes_int8_for_fp32(tmp_path: Path):
    fp32 = tmp_path / "yolov8n.onnx"
    int8 = tmp_path / "yolov8n_int8.onnx"
    fp32.write_bytes(b"fp32")
    int8.write_bytes(b"int8")
    # Lexicographic last would be int8; exclusions must prefer fp32.
    resolved = resolve_export_path(
        "missing.onnx",
        tmp_path,
        (".onnx",),
        name_excludes=("int8",),
    )
    assert resolved == fp32


def test_resolve_export_path_prefers_int8_when_requested(tmp_path: Path):
    fp32 = tmp_path / "yolov8n.onnx"
    int8 = tmp_path / "yolov8n_int8.onnx"
    fp32.write_bytes(b"fp32")
    int8.write_bytes(b"int8")
    resolved = resolve_export_path(
        "missing.onnx",
        [tmp_path],
        (".onnx",),
        name_includes="int8",
    )
    assert resolved == int8


def test_resolve_export_path_searches_multiple_dirs(tmp_path: Path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    onnx = second / "weights.onnx"
    onnx.write_bytes(b"onnx")
    resolved = resolve_export_path(
        "missing.onnx",
        [first, second],
        (".onnx",),
    )
    assert resolved == onnx


def test_yolo_onnx_export_copies_and_skips_engines(
    tmp_path: Path, monkeypatch, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("yolo_opt_export", weights)
    produced_onnx = tmp_path / "best.onnx"

    mock_model = MagicMock()

    def fake_export(**kwargs):
        produced_onnx.write_bytes(b"fake-onnx")
        return str(produced_onnx)

    mock_model.export.side_effect = fake_export

    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "engine_fp16"],
            "image_size": 640,
            "batch_size": 1,
        },
        "calibration": {},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)
    assert isinstance(config, DetectOptimizeConfig)

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=unavailable,
        ),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 0.1, "latency_ms_cpu": 4.2},
        ),
    ):
        summary = run_optimize(config)

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "model.onnx").read_bytes() == b"fake-onnx"
    assert summary["artifacts"]["onnx_fp32"]
    assert "engine_fp16" in summary["skipped"]
    assert summary["metrics"]["files"]["model.onnx"]["latency_ms_cpu"] == 4.2
    mock_model.export.assert_called()


def test_yolo_int8_onnx_export_mocked(
    tmp_path: Path, monkeypatch, mlflow_env: Path, catalog_db: Path
):
    from tests.models.conftest import register_local_checkpoint, register_yolo_dataset

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    model_uri = register_local_checkpoint("yolo_int8_export", weights)
    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "yolo_int8")
    fp32_onnx = tmp_path / "best.onnx"

    mock_model = MagicMock()

    def fake_export(**kwargs):
        assert "int8" not in kwargs
        fp32_onnx.write_bytes(b"fp32-onnx")
        return str(fp32_onnx)

    mock_model.export.side_effect = fake_export
    quantize_calls: list[dict] = []

    def fake_quantize(fp32, int8, loader, **kwargs):
        assert fp32.read_bytes() == b"fp32-onnx"
        quantize_calls.append({"loader": loader, **kwargs})
        int8.write_bytes(b"int8-onnx")
        return int8

    cfg = {
        "experiment": {"name": "yolo_int8", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": str(weights),
            "mlflow_model_uri": model_uri,
        },
        "export": {"formats": ["onnx_int8"], "image_size": 640},
        "calibration": {
            "dataset": {"dataset_id": dataset_id, "split": "train"},
            "num_samples": 7,
        },
        "quantization": {"activation_type": "quint8", "reduce_range": True},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 0.2, "latency_ms_cpu": 3.1},
        ),
        patch(
            "models.optimization.yolo_export.build_yolo_calibration_loader",
            return_value="train-loader",
        ) as build_loader,
        patch(
            "models.optimization.yolo_export.quantize_onnx_static",
            side_effect=fake_quantize,
        ),
        patch(
            "models.optimization.ort_quantize.yolo_nodes_to_exclude",
            return_value=["/model.22/Sigmoid"],
        ),
    ):
        summary = run_optimize(config)

    assert build_loader.call_args.args[0].calibration.dataset.split == "train"
    (call,) = quantize_calls
    assert call["loader"] == "train-loader"
    assert call["num_samples"] == 7
    assert call["image_size"] == 640
    assert call["quantization"].activation_type == "quint8"
    assert call["quantization"].reduce_range is True
    assert call["quantization"].nodes_to_exclude == ["/model.22/Sigmoid"]

    assert Path(summary["artifacts"]["onnx_int8"]).exists()
    assert Path(summary["artifacts"]["onnx_int8"]).read_bytes() == b"int8-onnx"
    assert summary["metrics"]["files"]["model_int8.onnx"]["latency_ms_cpu"] == 3.1


def _available_trt() -> TensorRTStatus:
    return TensorRTStatus(
        available=True,
        trtexec_path="/usr/bin/trtexec",
        cuda_available=True,
        gpu_name="FakeGPU",
    )


def test_yolo_engine_builders_invoked(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")

    mock_model = MagicMock()

    def fake_export(**kwargs):
        fmt = kwargs.get("format")
        if fmt == "onnx":
            path = tmp_path / "fp32.onnx"
        else:
            path = tmp_path / ("int8.engine" if kwargs.get("int8") else "fp16.engine")
        path.write_bytes(b"payload")
        return str(path)

    mock_model.export.side_effect = fake_export

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(
            formats=["onnx", "onnx_int8", "engine_fp16", "engine_int8"],
            image_size=64,
            batch_size=1,
            opset=18,
        ),
        calibration=DetectCalibrationConfig(
            dataset=DatasetSpec(name="yolo", root=str(tmp_path), split="train"),
            yolo_data_yaml=str(data_yaml.resolve()),
        ),
    )

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=_available_trt(),
        ),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 1.0},
        ),
        patch(
            "models.optimization.yolo_export.engine_file_metrics",
            return_value={"size_mb": 0.5, "latency_ms_gpu": 0.3},
        ),
        patch("models.optimization.yolo_export.build_yolo_calibration_loader"),
        patch("models.optimization.yolo_export.resolve_quantization"),
        patch(
            "models.optimization.yolo_export.quantize_onnx_static",
            side_effect=lambda fp32, int8, *args, **kwargs: int8,
        ),
    ):
        result = export_yolo(config)

    assert result.artifacts["onnx_fp32"]
    assert result.artifacts["onnx_int8"]
    assert result.artifacts["engine_fp16"]
    assert result.artifacts["engine_int8"]
    assert result.metrics["files"]["model_fp16.engine"]["latency_ms_gpu"] == 0.3


def test_yolo_int8_export_failure_is_skipped(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")

    mock_model = MagicMock()
    mock_model.export.side_effect = RuntimeError("export failed")

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(formats=["onnx_int8"], image_size=64, opset=18),
        calibration=DetectCalibrationConfig(
            dataset=DatasetSpec(name="yolo", root=str(tmp_path), split="train"),
            yolo_data_yaml=str(data_yaml.resolve()),
        ),
    )

    with patch("models.optimization.yolo_export.YoloModel", return_value=mock_model):
        result = export_yolo(config)

    assert result.artifacts["onnx_int8"] is None
    assert "export failed" in result.skipped["onnx_int8"]


def test_yolo_batch_sweep_uses_dynamic_export_and_one_row_per_size(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    produced_onnx = tmp_path / "best.onnx"
    mock_model = MagicMock()
    seen_batches: list[int] = []

    def fake_export(**kwargs):
        produced_onnx.write_bytes(b"fake-onnx")
        return str(produced_onnx)

    def fake_metrics(path, *, image_size, batch_size, **kwargs):
        seen_batches.append(batch_size)
        return {
            "size_mb": 0.1,
            "latency_ms_cpu": float(batch_size),
            "latency_cpu": {
                "p50": float(batch_size),
                "p90": float(batch_size),
                "p99": float(batch_size),
                "mean": float(batch_size),
                "std": 0.0,
                "throughput_ips": 100.0,
            },
        }

    mock_model.export.side_effect = fake_export
    mock_model.nn_module = MagicMock()

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1, opset=18),
        calibration=DetectCalibrationConfig(),
        benchmark=BenchmarkConfig(
            warmup=0, runs=1, intra_op_threads=1, batch_sizes=[1, 8]
        ),
    )

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            side_effect=fake_metrics,
        ),
        patch(
            "models.optimization.yolo_export.sweep_pytorch_file_metrics",
            return_value={"size_mb": 0.2, "batch_size": 1, "latency_ms_cpu": 3.0},
        ),
    ):
        result = export_yolo(config)

    assert mock_model.export.call_args.kwargs["dynamic"] is True
    assert seen_batches == [1, 8]
    onnx_metrics = result.metrics["files"]["model.onnx"]
    assert onnx_metrics["latency_ms_cpu"] == 1.0
    assert set(onnx_metrics["batches"]) == {"1", "8"}
    assert onnx_metrics["batches"]["8"]["latency_ms_cpu"] == 8.0
    assert "pytorch" in result.metrics["files"]


def test_yolo_single_nondefault_batch_enables_dynamic_export(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    produced_onnx = tmp_path / "best.onnx"
    mock_model = MagicMock()
    seen_batches: list[int] = []

    def fake_export(**kwargs):
        produced_onnx.write_bytes(b"fake-onnx")
        return str(produced_onnx)

    def fake_metrics(path, *, image_size, batch_size, **kwargs):
        seen_batches.append(batch_size)
        return {"size_mb": 0.1, "latency_ms_cpu": 8.0}

    mock_model.export.side_effect = fake_export

    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1, opset=18),
        calibration=DetectCalibrationConfig(),
        benchmark=BenchmarkConfig(
            warmup=0, runs=1, intra_op_threads=1, batch_sizes=[8]
        ),
    )

    with (
        patch("models.optimization.yolo_export.YoloModel", return_value=mock_model),
        patch(
            "models.optimization.yolo_export.onnx_file_metrics",
            side_effect=fake_metrics,
        ),
        patch(
            "models.optimization.yolo_export.sweep_pytorch_file_metrics",
            return_value={"size_mb": 0.2, "batch_size": 8, "latency_ms_cpu": 3.0},
        ),
    ):
        result = export_yolo(config)

    assert mock_model.export.call_args.kwargs["dynamic"] is True
    assert seen_batches == [8]
    assert result.metrics["files"]["model.onnx"]["batch_size"] == 8
