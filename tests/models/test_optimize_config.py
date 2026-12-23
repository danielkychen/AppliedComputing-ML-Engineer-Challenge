"""Tests for optimize config loading and TensorRT probe helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from models.mlflow_tracking.resolve import resolve_optimize_checkpoint
from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    load_optimize_config,
)
from models.optimization.tensorrt_utils import (
    probe_tensorrt,
    tensorrt_environment_metadata,
)

_FAKE_URI = "models:/test_model/1"


def _write_optimize_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload))
    return path


def _model(**kwargs) -> dict:
    model = {"mlflow_model_uri": _FAKE_URI, **kwargs}
    return model


def test_load_optimize_config_benchmark_defaults(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
    }
    loaded = load_optimize_config(_write_optimize_yaml(tmp_path / "opt.yml", cfg))
    assert loaded.benchmark.warmup == 10
    assert loaded.benchmark.runs == 100
    assert loaded.benchmark.intra_op_threads == 0
    assert loaded.benchmark.batch_sizes == [1]


def test_load_optimize_config_parses_benchmark_block(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "benchmark": {
            "warmup": 2,
            "runs": 8,
            "intra_op_threads": 4,
            "batch_sizes": [1, 8],
        },
    }
    loaded = load_optimize_config(_write_optimize_yaml(tmp_path / "opt.yml", cfg))
    assert loaded.benchmark.warmup == 2
    assert loaded.benchmark.runs == 8
    assert loaded.benchmark.intra_op_threads == 4
    assert loaded.benchmark.batch_sizes == [1, 8]


def test_load_optimize_config_rejects_unknown_benchmark_keys(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "benchmark": {"warmup": 10, "runs": 100, "mystery": True},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unknown config key"):
        load_optimize_config(path)


@pytest.mark.parametrize(
    "batch_sizes",
    [[], [0], [-1], [1, 1], [1.5], "1", [True]],
)
def test_load_optimize_config_rejects_invalid_batch_sizes(tmp_path: Path, batch_sizes):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "benchmark": {"batch_sizes": batch_sizes},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="benchmark.batch_sizes"):
        load_optimize_config(path)


def test_load_optimize_config_quantization_defaults(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
    }
    loaded = load_optimize_config(_write_optimize_yaml(tmp_path / "opt.yml", cfg))
    quant = loaded.quantization
    assert quant.format == "qdq"
    assert quant.activation_type == "qint8"
    assert quant.weight_type == "qint8"
    assert quant.per_channel is False
    assert quant.reduce_range is False
    assert quant.calibrate_method == "minmax"
    assert quant.nodes_to_exclude is None
    assert quant.op_types_to_quantize is None
    assert loaded.calibration.num_samples == 512
    assert loaded.calibration.seed == 42


def test_load_optimize_config_rejects_unknown_calibration_keys(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "calibration": {"mystery": True},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unknown config key"):
        load_optimize_config(path)

    cfg["calibration"] = {"max_batches": 50}
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unknown config key"):
        load_optimize_config(path)


def test_load_optimize_config_rejects_invalid_calibration_sample_settings(
    tmp_path: Path,
):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "calibration": {"num_samples": 0},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="num_samples"):
        load_optimize_config(path)

    cfg["calibration"] = {"seed": "42"}
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="calibration.seed"):
        load_optimize_config(path)


def test_load_optimize_config_parses_quantization_block(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "quantization": {
            "format": "qoperator",
            "activation_type": "quint8",
            "weight_type": "qint8",
            "per_channel": True,
            "reduce_range": True,
            "calibrate_method": "entropy",
            "nodes_to_exclude": ["Concat_0"],
            "op_types_to_quantize": ["Conv", "MatMul"],
        },
    }
    loaded = load_optimize_config(_write_optimize_yaml(tmp_path / "opt.yml", cfg))
    quant = loaded.quantization
    assert quant.format == "qoperator"
    assert quant.activation_type == "quint8"
    assert quant.weight_type == "qint8"
    assert quant.per_channel is True
    assert quant.reduce_range is True
    assert quant.calibrate_method == "entropy"
    assert quant.nodes_to_exclude == ["Concat_0"]
    assert quant.op_types_to_quantize == ["Conv", "MatMul"]


def test_load_optimize_config_rejects_unknown_quantization_keys(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "quantization": {"format": "qdq", "mystery": True},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unknown config key"):
        load_optimize_config(path)


def test_load_optimize_config_rejects_invalid_quantization_values(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    base = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
    }

    def dump(quant: dict) -> Path:
        return _write_optimize_yaml(
            tmp_path / "opt.yml", {**base, "quantization": quant}
        )

    with pytest.raises(ValueError, match="quantization.format"):
        load_optimize_config(dump({"format": "fp16"}))
    with pytest.raises(ValueError, match="quantization.activation_type"):
        load_optimize_config(dump({"activation_type": "int4"}))
    with pytest.raises(ValueError, match="quantization.calibrate_method"):
        load_optimize_config(dump({"calibrate_method": "mse"}))
    with pytest.raises(ValueError, match="quantization.per_channel"):
        load_optimize_config(dump({"per_channel": "yes"}))
    with pytest.raises(ValueError, match="quantization.nodes_to_exclude"):
        load_optimize_config(dump({"nodes_to_exclude": "Conv_0"}))
    with pytest.raises(ValueError, match="quantization must be a mapping"):
        load_optimize_config(
            _write_optimize_yaml(
                tmp_path / "opt.yml", {**base, "quantization": ["qdq"]}
            )
        )


def test_load_optimize_config_classifier_onnx_only(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {
            "formats": ["onnx"],
            "image_size": 224,
            "batch_size": 1,
        },
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.model.architecture == "efficientnet"
    assert loaded.export.formats == ["onnx"]
    assert loaded.calibration.dataset is None
    assert loaded.model.mlflow_model_uri == _FAKE_URI


def test_load_optimize_config_accepts_onnx_int8_dynamic(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "onnx_int8_dynamic"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.export.formats == ["onnx", "onnx_int8_dynamic"]
    assert loaded.calibration.dataset is None


def test_load_optimize_config_requires_calib_dataset_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="resnet",
            variant="resnet18",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="calibration.dataset"):
        load_optimize_config(path)


def test_load_optimize_config_missing_weights_file(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(tmp_path / "missing.pt"),
        ),
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(FileNotFoundError, match="weights_path"):
        load_optimize_config(path)


def test_load_optimize_config_model_uri_overrides_missing_weights(
    tmp_path: Path,
):
    """CLI ``--model-uri`` must win even when YAML weights_path is gone."""
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
            "weights_path": str(tmp_path / "missing.pt"),
            "mlflow_model_name": "old_model",
            "mlflow_model_version": "9",
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path, model_uri="models:/demo/1")
    assert loaded.model.weights_path is None
    assert loaded.model.mlflow_model_uri == "models:/demo/1"
    assert loaded.model.mlflow_model_name is None
    assert loaded.model.mlflow_model_version is None
    assert loaded.model.mlflow_model_alias is None


def test_load_optimize_config_requires_mlflow_identity(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 10,
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="mlflow_model_uri|mlflow_model_name"):
        load_optimize_config(path)


def test_resolve_rejects_missing_mlflow_without_weights(tmp_path: Path):
    with pytest.raises(ValueError, match="mlflow_model_uri|mlflow_model_name"):
        resolve_optimize_checkpoint(
            weights_path=None,
            download_dir=tmp_path / "dl",
        )


def test_load_optimize_config_mlflow_name_allows_null_weights(tmp_path: Path):
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": {
            "architecture": "yolo",
            "variant": "yolov8n",
            "weights_path": None,
            "mlflow_model_name": "yolov8n_detection",
        },
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.weights_path is None
    assert loaded.model.mlflow_model_name == "yolov8n_detection"


def test_load_optimize_config_rejects_disabled_mlflow(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
        "mlflow": {"enabled": False},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="mlflow.enabled cannot be false"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_rejects_onnx_int8_dynamic(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "onnx_int8_dynamic"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unsupported export formats"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_requires_data_yaml_for_int8(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="dataset_id"):
        load_optimize_config(path)


def test_probe_tensorrt_returns_status():
    status = probe_tensorrt()
    assert isinstance(status.available, bool)
    meta = tensorrt_environment_metadata(status)
    assert "available" in meta
    assert "cuda_available" in meta


def test_load_optimize_config_rejects_unknown_format(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "tensorrt"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="Unsupported export formats"):
        load_optimize_config(path)


def test_load_optimize_config_requires_num_classes_for_classifier(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="resnet",
            variant="resnet18",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"]},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="num_classes"):
        load_optimize_config(path)


def test_load_optimize_config_rejects_nonpositive_image_size(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=10,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx"], "image_size": 0},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="image_size"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_int8_with_data_yaml(
    tmp_path: Path, catalog_db: Path
):
    from tests.models.conftest import register_yolo_dataset

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    yolo_root = tmp_path / "yolo_ds"
    yolo_root.mkdir()
    data_yaml = yolo_root / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images\nval: images\nnames: {0: a}\n")
    dataset_id = register_yolo_dataset(yolo_root, "opt_yolo")
    cfg = {
        "experiment": {"name": "yolo_opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="yolo",
            variant="yolov8n",
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx", "onnx_int8"]},
        "calibration": {"dataset": {"dataset_id": dataset_id, "split": "val"}},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, DetectOptimizeConfig)
    assert loaded.model.architecture == "yolo"
    assert loaded.calibration.yolo_data_yaml == str(data_yaml.resolve())


def test_load_optimize_config_classifier_int8_with_image_folder(
    tmp_path: Path, catalog_db: Path
):
    from tests.models.conftest import register_folder_dataset

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")
    calib_root = tmp_path / "calib"
    (calib_root / "class_a").mkdir(parents=True)
    dataset_id = register_folder_dataset(calib_root, "opt_int8_folder")
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=2,
            weights_path=str(weights),
        ),
        "export": {"formats": ["onnx_int8"]},
        "calibration": {
            "dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "num_samples": 2,
            "seed": 7,
        },
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    loaded = load_optimize_config(path)
    assert isinstance(loaded, ClassifyOptimizeConfig)
    assert loaded.calibration.dataset is not None
    assert loaded.calibration.dataset.name == "image_folder"
    assert loaded.calibration.num_samples == 2
    assert loaded.calibration.seed == 7


def test_probe_tensorrt_cuda_without_trtexec():
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_name", return_value="Fake"),
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        # ``import tensorrt`` raises ModuleNotFoundError when mapped to None.
        patch.dict("sys.modules", {"tensorrt": None}),
    ):
        status = probe_tensorrt()
    assert status.available is False
    assert status.cuda_available is True
    assert "TensorRT not found" in (status.reason or "")


def test_probe_tensorrt_require_trtexec_ignores_python_package():
    import types

    fake_mod = types.ModuleType("tensorrt")
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_name", return_value="Fake"),
        patch("models.optimization.tensorrt_utils.shutil.which", return_value=None),
        patch.dict("sys.modules", {"tensorrt": fake_mod}),
    ):
        status_yolo = probe_tensorrt(require_trtexec=False)
        status_cls = probe_tensorrt(require_trtexec=True)
    assert status_yolo.available is True
    assert status_cls.available is False
    assert "trtexec not found" in (status_cls.reason or "")


def test_config_validation_edge_cases(tmp_path: Path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")

    def dump(payload: dict) -> Path:
        path = tmp_path / "cfg.yml"
        path.write_text(yaml.safe_dump(payload))
        return path

    base = {
        "experiment": {"name": "e", "output_dir": str(tmp_path / "o")},
        "model": {
            "architecture": "efficientnet",
            "variant": "efficientnet_b0",
            "num_classes": 2,
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
        "export": {"formats": ["onnx"]},
    }

    with pytest.raises(FileNotFoundError, match="Optimize config not found"):
        load_optimize_config(tmp_path / "missing.yml")

    (tmp_path / "cfg.yml").write_text("just a string\n")
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_optimize_config(tmp_path / "cfg.yml")

    payload = {**base, "export": "bad"}
    with pytest.raises(ValueError, match="export must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {**base, "calibration": ["not", "a", "mapping"]}
    with pytest.raises(ValueError, match="calibration must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {**base, "tensorrt": ["not", "a", "mapping"]}
    with pytest.raises(ValueError, match="tensorrt must be a mapping"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "architecture": "transformer"},
    }
    with pytest.raises(ValueError, match="Unsupported architecture"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "variant": "efficientnet_b99"},
    }
    with pytest.raises(ValueError, match="Unknown EfficientNet variant"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {
            "architecture": "resnet",
            "variant": "resnet999",
            "num_classes": 2,
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
    }
    with pytest.raises(ValueError, match="Unknown ResNet variant"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {
            "architecture": "yolo",
            "variant": "yolo-not-real",
            "weights_path": str(weights),
            "mlflow_model_uri": "models:/test_model/1",
        },
    }
    with pytest.raises(ValueError, match="Unknown YOLO variant"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": ["onnx"], "batch_size": 0}}
    with pytest.raises(ValueError, match="batch_size"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": ["onnx"], "opset": 0}}
    with pytest.raises(ValueError, match="opset"):
        load_optimize_config(dump(payload))

    payload = {**base, "export": {"formats": []}}
    with pytest.raises(ValueError, match="non-empty list"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "num_classes": 0},
    }
    with pytest.raises(ValueError, match="num_classes must be > 0"):
        load_optimize_config(dump(payload))

    payload = {
        **base,
        "model": {**base["model"], "weights_path": None},
    }
    loaded_null = load_optimize_config(dump(payload))
    assert loaded_null.model.weights_path is None
    assert loaded_null.model.mlflow_model_uri == "models:/test_model/1"

    # weights_path omitted; MLflow identity still required / retained
    payload = {**base}
    payload["model"] = {k: v for k, v in base["model"].items() if k != "weights_path"}
    loaded_omitted = load_optimize_config(dump(payload))
    assert loaded_omitted.model.weights_path is None
    assert loaded_omitted.model.mlflow_model_uri == "models:/test_model/1"


def _onnx_classifier_cfg(tmp_path: Path, **export) -> dict:
    return {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(
            architecture="efficientnet", variant="efficientnet_b0", num_classes=10
        ),
        "export": {"formats": ["onnx"], **export},
    }


def test_load_optimize_config_export_output_defaults_to_logits(tmp_path: Path):
    path = _write_optimize_yaml(tmp_path / "opt.yml", _onnx_classifier_cfg(tmp_path))
    assert load_optimize_config(path).export.output == "logits"


def test_load_optimize_config_parses_embeddings_output(tmp_path: Path):
    cfg = _onnx_classifier_cfg(tmp_path, output="Embeddings")
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    assert load_optimize_config(path).export.output == "embeddings"


def test_load_optimize_config_rejects_unknown_export_output(tmp_path: Path):
    cfg = _onnx_classifier_cfg(tmp_path, output="features")
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="export.output must be one of"):
        load_optimize_config(path)


def test_load_optimize_config_yolo_rejects_embeddings_output(tmp_path: Path):
    cfg = {
        "experiment": {"name": "opt", "output_dir": str(tmp_path / "out")},
        "model": _model(architecture="yolo", variant="yolov8n"),
        "export": {"formats": ["onnx"], "output": "embeddings"},
    }
    path = _write_optimize_yaml(tmp_path / "opt.yml", cfg)
    with pytest.raises(ValueError, match="only supported for classifiers"):
        load_optimize_config(path)
