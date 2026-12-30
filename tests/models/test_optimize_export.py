"""Smoke tests for classifier ONNX export and TensorRT skip behavior."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.classify_export import export_classifier, load_classifier
from models.optimization.config import (
    BenchmarkConfig,
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
    TensorRTConfig,
    load_optimize_config,
)
from models.optimization.onnx_export import export_classifier_onnx
from models.optimization.ort_quantize import (
    OrtCalibrationReader,
    build_calibration_loader,
    quantize_onnx_dynamic,
    quantize_onnx_static,
)
from models.optimization.pipeline import run_optimize
from models.optimization.tensorrt_utils import (
    TensorRTStatus,
    attempt_engines,
    build_engine_with_trtexec,
)
from models.training.config import DatasetSpec


@pytest.fixture(autouse=True)
def _disable_optimize_mlflow_logging(monkeypatch):
    """Keep path-based optimize tests from writing to the real MLflow store."""
    from models.mlflow_tracking.stage_runs import OptimizeTrackingResult

    monkeypatch.setattr(
        "models.optimization.pipeline.log_optimize_run",
        lambda *args, **kwargs: OptimizeTrackingResult(run_id="test-optimize-run"),
    )


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        device="cpu",
    )
    path = tmp_path / "best.pt"
    model.save(str(path))
    return path


@pytest.fixture
def tiny_checkpoint_three_class(tmp_path: Path) -> Path:
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        device="cpu",
    )
    path = tmp_path / "best_three.pt"
    model.save(str(path))
    return path


def _available_trt() -> TensorRTStatus:
    return TensorRTStatus(
        available=True,
        trtexec_path="/usr/bin/trtexec",
        cuda_available=True,
        gpu_name="FakeGPU",
    )


def test_classifier_onnx_export_skips_tensorrt(
    tmp_path: Path, tiny_checkpoint: Path, mlflow_env: Path
):
    from tests.models.conftest import register_local_checkpoint

    model_uri = register_local_checkpoint("eff_opt_export", tiny_checkpoint)
    out_dir = tmp_path / "artifacts"
    cfg = {
        "experiment": {"name": "eff_opt", "output_dir": str(out_dir)},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "weights_path": str(tiny_checkpoint),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "engine_fp16"],
            "image_size": 64,
            "batch_size": 1,
            "opset": 18,
        },
        "benchmark": {"warmup": 1, "runs": 3, "intra_op_threads": 1},
        "calibration": {},
        "tensorrt": {"workspace_gb": 1},
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=unavailable,
    ):
        summary = run_optimize(config)

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "manifest.json").exists()
    assert (export_dir / "export_metrics.json").exists()
    assert summary["artifacts"]["onnx_fp32"]
    assert summary["skipped"]["engine_fp16"]
    assert not (export_dir / "model_fp16.engine").exists()
    assert "metrics" in summary
    assert "model.onnx" in summary["metrics"]["files"]
    onnx_metrics = summary["metrics"]["files"]["model.onnx"]
    assert "size_mb" in onnx_metrics
    cpu_stats = onnx_metrics["latency_cpu"]
    assert {"p50", "p90", "p99", "throughput_ips"} <= set(cpu_stats)
    assert onnx_metrics["latency_ms_cpu"] == cpu_stats["p50"]
    pytorch_metrics = summary["metrics"]["files"]["pytorch"]
    assert pytorch_metrics["latency_ms_cpu"] == pytorch_metrics["latency_cpu"]["p50"]
    manifest = json.loads((export_dir / "manifest.json").read_text())
    assert manifest["environment"]["cpu_model"]
    assert "vnni" in manifest["environment"]
    assert manifest["quantization"]["format"] == "qdq"
    assert manifest["quantization"]["activation_type"] == "qint8"
    assert manifest["quantization"]["calibrate_method"] == "minmax"
    assert manifest["quantization"]["per_channel"] is False
    assert manifest["benchmark"]["batch_sizes"] == [1]


def test_export_onnx_helper_runs(tiny_checkpoint: Path, tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="t", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint),
            num_classes=5,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=ClassifyCalibrationConfig(),
    )
    from models.optimization.classify_export import load_classifier

    model = load_classifier(config, torch.device("cpu"))
    out = tmp_path / "model.onnx"
    export_classifier_onnx(
        model,
        out,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )
    assert out.exists() and out.stat().st_size > 0


def test_load_classifier_pretrained_when_weights_omitted(tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="t", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="resnet",
            variant="resnet18",
            weights_path=None,
            num_classes=7,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=ClassifyCalibrationConfig(),
    )
    from models.optimization.classify_export import load_classifier

    with patch("models.optimization.classify_export.ResNetModel") as mock_cls:
        mock_cls.return_value = MagicMock()
        load_classifier(config, torch.device("cpu"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["pretrained"] is True
        assert kwargs["weights_path"] is None
        assert kwargs["num_classes"] == 7


def test_ort_calibration_reader_limits_samples():
    images = torch.randn(4, 3, 8, 8)
    targets = torch.zeros(4, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, targets), batch_size=2)
    reader = OrtCalibrationReader(loader, input_name="input", num_samples=2)

    first = reader.get_next()
    assert first is not None
    assert first["input"].shape == (2, 3, 8, 8)
    assert reader.get_next() is None


def test_classifier_int8_path_with_mocked_quantize(
    tmp_path: Path, tiny_checkpoint: Path, mlflow_env: Path, catalog_db: Path
):
    from tests.models.conftest import register_folder_dataset, register_local_checkpoint

    model_uri = register_local_checkpoint("eff_int8_export", tiny_checkpoint)
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    dataset_id = register_folder_dataset(calib_root, "export_int8_folder")
    cfg = {
        "experiment": {"name": "eff_int8", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 5,
            "weights_path": str(tiny_checkpoint),
            "mlflow_model_uri": model_uri,
        },
        "export": {
            "formats": ["onnx", "onnx_int8"],
            "image_size": 32,
            "batch_size": 1,
        },
        "calibration": {
            "dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "num_samples": 1,
            "seed": 42,
            "num_workers": 0,
        },
    }
    config_path = tmp_path / "opt.yml"
    config_path.write_text(yaml.safe_dump(cfg))
    config = load_optimize_config(config_path)

    fake_loader = DataLoader(
        TensorDataset(torch.randn(2, 3, 32, 32), torch.zeros(2, dtype=torch.long)),
        batch_size=1,
    )

    def fake_quantize(fp32_onnx, int8_onnx, loader, *, num_samples, **kwargs):
        assert fp32_onnx.exists()
        assert num_samples == 1
        quant = kwargs["quantization"]
        assert quant.format == "qdq"
        assert quant.activation_type == "qint8"
        int8_onnx.write_bytes(b"int8")
        return int8_onnx

    with (
        patch(
            "models.optimization.classify_export.build_calibration_loader",
            return_value=fake_loader,
        ),
        patch(
            "models.optimization.classify_export.quantize_onnx_static",
            side_effect=fake_quantize,
        ),
        patch(
            "models.optimization.classify_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 1.23},
        ),
    ):
        summary = run_optimize(config)

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "model_int8.onnx").exists()
    assert summary["artifacts"]["onnx_int8"]
    export_metrics = json.loads((export_dir / "export_metrics.json").read_text())
    assert export_metrics["files"]["model_int8.onnx"]["latency_ms_cpu"] == 1.23
    manifest = json.loads((export_dir / "manifest.json").read_text())
    assert manifest["calibration"]["split"] == "val"
    assert manifest["calibration"]["num_samples"] == 1
    assert manifest["calibration"]["seed"] == 42


def test_build_engine_with_trtexec_mocked_success(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    engine = tmp_path / "model.engine"

    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = ""
    completed.stderr = ""

    def fake_run(cmd, check, capture_output, text):
        engine.write_bytes(b"engine")
        return completed

    with patch(
        "models.optimization.tensorrt_utils.subprocess.run", side_effect=fake_run
    ):
        result = build_engine_with_trtexec(
            onnx,
            engine,
            fp16=True,
            trtexec_path="/usr/bin/trtexec",
        )

    assert result["fp16"] is True
    assert Path(result["engine_path"]).exists()


def test_build_engine_with_trtexec_missing_onnx(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        build_engine_with_trtexec(
            tmp_path / "missing.onnx",
            tmp_path / "out.engine",
            trtexec_path="/usr/bin/trtexec",
        )


def test_attempt_engines_skips_when_unavailable():
    from models.optimization.tensorrt_utils import attempt_engines

    unavailable = TensorRTStatus(
        available=False,
        reason="CUDA is not available",
        cuda_available=False,
    )
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt", return_value=unavailable
    ):
        artifacts, skipped, meta = attempt_engines(
            {"engine_fp16", "onnx"},
            build_fp16=lambda: Path("x.engine"),
        )
    assert artifacts["engine_fp16"] is None
    assert skipped["engine_fp16"] == "CUDA is not available"
    assert meta["available"] is False


def test_attempt_engines_success_and_builder_failure():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=_available_trt(),
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_fp16", "engine_int8"},
            build_fp16=lambda: (_ for _ in ()).throw(RuntimeError("fp16 boom")),
            build_int8=lambda: Path("/tmp/int8.engine"),
        )
    assert artifacts["engine_fp16"] is None
    assert skipped["engine_fp16"] == "fp16 boom"
    assert artifacts["engine_int8"] == "/tmp/int8.engine"

    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=_available_trt(),
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_int8"},
            build_int8=lambda: (_ for _ in ()).throw(RuntimeError("int8 boom")),
        )
    assert artifacts["engine_int8"] is None
    assert skipped["engine_int8"] == "int8 boom"


def test_attempt_engines_missing_builders():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=_available_trt(),
    ):
        artifacts, skipped, _meta = attempt_engines(
            {"engine_fp16", "engine_int8"},
            build_fp16=None,
            build_int8=None,
        )
    assert artifacts["engine_fp16"] is None
    assert artifacts["engine_int8"] is None
    assert "No fp16 engine builder" in skipped["engine_fp16"]
    assert "No int8 engine builder" in skipped["engine_int8"]


def test_attempt_engines_no_engine_formats():
    with patch(
        "models.optimization.tensorrt_utils.probe_tensorrt",
        return_value=_available_trt(),
    ):
        artifacts, skipped, meta = attempt_engines(
            {"onnx"}, build_fp16=lambda: Path("x")
        )
    assert artifacts == {}
    assert skipped == {}
    assert meta["available"] is True


def test_ort_calibration_reader_stop_iteration():
    loader = DataLoader(
        TensorDataset(torch.randn(1, 3, 8, 8), torch.zeros(1, dtype=torch.long)),
        batch_size=1,
    )
    reader = OrtCalibrationReader(loader, "input", num_samples=5)
    assert reader.get_next() is not None
    assert reader.get_next() is None
    reader.rewind()
    assert reader.get_next() is not None


def test_build_calibration_loader_and_quantize(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    class_dir = tmp_path / "calib" / "class_a"
    class_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(128, 64, 32)).save(class_dir / "a.png")

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="q", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx_int8"], image_size=32, batch_size=1, opset=18
        ),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(
                name="image_folder",
                root=str(tmp_path / "calib"),
                split="val",
            ),
            transforms_recipe="imagenet_classify@1",
            num_samples=1,
            seed=42,
            num_workers=0,
        ),
    )

    loader = build_calibration_loader(config)
    assert len(loader) >= 1

    model = load_classifier(config, torch.device("cpu"))
    onnx_path = tmp_path / "model.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    export_classifier_onnx(
        model,
        onnx_path,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )
    quantize_onnx_static(onnx_path, int8_path, loader, num_samples=1)
    assert int8_path.exists() and int8_path.stat().st_size > 0


def test_quantize_dynamic_tiny_model_runs(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    import numpy as np
    import onnxruntime as ort

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="qd", output_dir=str(tmp_path / "out")
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx", "onnx_int8_dynamic"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(),
    )
    model = load_classifier(config, torch.device("cpu"))
    onnx_path = tmp_path / "model.onnx"
    dynamic_path = tmp_path / "model_int8_dynamic.onnx"
    export_classifier_onnx(
        model,
        onnx_path,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )
    quantize_onnx_dynamic(onnx_path, dynamic_path)
    assert dynamic_path.exists() and dynamic_path.stat().st_size > 0

    session = ort.InferenceSession(
        str(dynamic_path), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(
        None,
        {"input": np.random.randn(1, 3, 32, 32).astype(np.float32)},
    )
    assert outputs[0].shape == (1, 3)


def test_export_classifier_dynamic_int8_records_metrics(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="dyn", output_dir=str(tmp_path / "out")
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx_int8_dynamic"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(),
        benchmark=BenchmarkConfig(warmup=1, runs=3, intra_op_threads=1),
    )
    result = export_classifier(config)
    dynamic_path = Path(result.artifacts["onnx_int8_dynamic"])
    assert dynamic_path.is_file()
    assert result.artifacts["onnx_fp32"]
    metrics = result.metrics["files"]["model_int8_dynamic.onnx"]
    assert "size_mb" in metrics
    assert metrics["latency_ms_cpu"] == metrics["latency_cpu"]["p50"]
    manifest = result.to_manifest_artifacts()
    assert manifest["onnx_int8_dynamic"] == str(dynamic_path)


def test_quantize_static_receives_default_ort_settings(tmp_path: Path):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType

    from models.optimization.config import QuantizationConfig

    fp32 = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    fp32.write_bytes(b"onnx")
    loader = DataLoader(
        TensorDataset(torch.randn(1, 3, 8, 8), torch.zeros(1, dtype=torch.long)),
        batch_size=1,
    )
    captured: dict = {}

    def fake_pre_process(*, input_model_path, output_model_path):
        Path(output_model_path).write_bytes(b"preprocessed")

    def fake_quantize_static(**kwargs):
        captured.update(kwargs)
        Path(kwargs["model_output"]).write_bytes(b"int8")

    with (
        patch(
            "onnxruntime.quantization.shape_inference.quant_pre_process",
            side_effect=fake_pre_process,
        ),
        patch(
            "onnxruntime.quantization.quantize_static",
            side_effect=fake_quantize_static,
        ),
    ):
        result = quantize_onnx_static(fp32, int8, loader, num_samples=1)

    assert result == int8
    assert captured["quant_format"] == QuantFormat.QDQ
    assert captured["activation_type"] == QuantType.QInt8
    assert captured["weight_type"] == QuantType.QInt8
    assert captured["calibrate_method"] == CalibrationMethod.MinMax
    assert captured["per_channel"] is False
    assert captured["reduce_range"] is False
    assert captured["nodes_to_exclude"] is None
    assert captured["op_types_to_quantize"] is None
    # One calibration item, so chunked collection strides over it once.
    assert captured["extra_options"] == {"CalibStridedMinMax": 1}

    captured.clear()
    settings = QuantizationConfig(
        format="qoperator",
        activation_type="quint8",
        weight_type="qint8",
        per_channel=True,
        reduce_range=True,
        calibrate_method="percentile",
        nodes_to_exclude=["Concat_0"],
        op_types_to_quantize=["Conv"],
    )
    with (
        patch(
            "onnxruntime.quantization.shape_inference.quant_pre_process",
            side_effect=fake_pre_process,
        ),
        patch(
            "onnxruntime.quantization.quantize_static",
            side_effect=fake_quantize_static,
        ),
    ):
        quantize_onnx_static(fp32, int8, loader, num_samples=1, quantization=settings)

    assert captured["quant_format"] == QuantFormat.QOperator
    assert captured["activation_type"] == QuantType.QUInt8
    assert captured["weight_type"] == QuantType.QInt8
    assert captured["calibrate_method"] == CalibrationMethod.Percentile
    assert captured["per_channel"] is True
    assert captured["reduce_range"] is True
    assert captured["nodes_to_exclude"] == ["Concat_0"]
    assert captured["op_types_to_quantize"] == ["Conv"]


def test_classify_engine_builders_invoked(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(1, 2, 3)).save(calib_root / "class_a" / "a.png")

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx", "onnx_int8", "engine_fp16", "engine_int8"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(name="image_folder", root=str(calib_root), split="val"),
            transforms_recipe="imagenet_classify@1",
            num_samples=1,
            seed=42,
            num_workers=0,
        ),
        tensorrt=TensorRTConfig(workspace_gb=1),
    )

    def fake_build(onnx_path, engine_path, **kwargs):
        engine_path.write_bytes(b"engine")
        return {"engine_path": str(engine_path), "fp16": True, "int8": False}

    def fake_quantize(fp32_onnx, int8_onnx, loader, *, num_samples, **kwargs):
        # Dynamic ONNX graphs may batch independently; one sample stays batch 1.
        batch = next(iter(loader))[0]
        assert batch.shape[0] == 1
        assert num_samples == 1
        assert kwargs["quantization"].format == "qdq"
        int8_onnx.write_bytes(b"int8")
        return int8_onnx

    with (
        patch(
            "models.optimization.tensorrt_utils.probe_tensorrt",
            return_value=_available_trt(),
        ),
        patch(
            "models.optimization.classify_export.build_engine_with_trtexec",
            side_effect=fake_build,
        ),
        patch(
            "models.optimization.classify_export.quantize_onnx_static",
            side_effect=fake_quantize,
        ),
        patch(
            "models.optimization.classify_export.onnx_file_metrics",
            return_value={"size_mb": 1.0, "latency_ms_cpu": 0.5},
        ),
        patch(
            "models.optimization.classify_export.engine_file_metrics",
            return_value={"size_mb": 0.5, "latency_ms_gpu": 0.2},
        ),
    ):
        result = export_classifier(config)

    assert Path(result.artifacts["engine_fp16"]).exists()
    assert Path(result.artifacts["engine_int8"]).exists()
    assert Path(result.artifacts["onnx_int8"]).exists()
    assert result.metrics["files"]["model_fp16.engine"]["latency_ms_gpu"] == 0.2
    assert result.metrics["files"]["model_int8.engine"]["latency_ms_gpu"] == 0.2


def test_resolve_int8_engine_inputs_prefers_qdq(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    from models.optimization.classify_export import _resolve_int8_engine_inputs

    onnx = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    cache = tmp_path / "calib.cache"
    onnx.write_bytes(b"fp32")
    int8.write_bytes(b"qdq")
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(formats=["engine_int8"]),
        calibration=ClassifyCalibrationConfig(),
    )
    source, calib = _resolve_int8_engine_inputs(
        formats={"engine_int8"},
        onnx_path=onnx,
        int8_path=int8,
        calib_cache=cache,
        config=config,
    )
    assert source == int8
    assert calib is None


def test_resolve_int8_engine_inputs_requires_cache_or_qdq(
    tmp_path: Path, tiny_checkpoint_three_class: Path
):
    from models.optimization.classify_export import _resolve_int8_engine_inputs

    onnx = tmp_path / "model.onnx"
    int8 = tmp_path / "model_int8.onnx"
    cache = tmp_path / "calib.cache"
    onnx.write_bytes(b"fp32")
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="e", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(formats=["engine_int8"]),
        calibration=ClassifyCalibrationConfig(),
    )
    with pytest.raises(RuntimeError, match="onnx_int8|calib.cache"):
        _resolve_int8_engine_inputs(
            formats={"engine_int8"},
            onnx_path=onnx,
            int8_path=int8,
            calib_cache=cache,
            config=config,
        )


def test_build_engine_trtexec_missing_binary(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    with (
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="trtexec not found"),
    ):
        build_engine_with_trtexec(onnx, tmp_path / "out.engine")


def test_build_engine_trtexec_nonzero_exit(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    completed = MagicMock(returncode=1, stdout="out", stderr="err")
    with (
        patch(
            "models.optimization.tensorrt_utils.subprocess.run", return_value=completed
        ),
        pytest.raises(RuntimeError, match="trtexec failed"),
    ):
        build_engine_with_trtexec(
            onnx,
            tmp_path / "out.engine",
            trtexec_path="/usr/bin/trtexec",
            int8=True,
            calib_cache=tmp_path / "calib.cache",
        )


def test_build_engine_trtexec_missing_output(tmp_path: Path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"onnx")
    completed = MagicMock(returncode=0, stdout="", stderr="")
    with (
        patch(
            "models.optimization.tensorrt_utils.subprocess.run", return_value=completed
        ),
        pytest.raises(RuntimeError, match="engine missing"),
    ):
        build_engine_with_trtexec(
            onnx, tmp_path / "out.engine", trtexec_path="/usr/bin/trtexec", fp16=True
        )


def test_load_classifier_unknown_architecture(
    tiny_checkpoint_three_class: Path, tmp_path: Path
):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="x", output_dir=str(tmp_path)),
        model=OptimizeModelConfig(
            architecture="resnet",
            variant="resnet18",
            weights_path=str(tiny_checkpoint_three_class),
            num_classes=3,
        ),
        export=ExportConfig(formats=["onnx"]),
        calibration=ClassifyCalibrationConfig(),
    )
    # Force bad architecture after construction
    config.model.architecture = "not_a_model"
    with pytest.raises(ValueError, match="Not a classifier architecture"):
        load_classifier(config, torch.device("cpu"))
