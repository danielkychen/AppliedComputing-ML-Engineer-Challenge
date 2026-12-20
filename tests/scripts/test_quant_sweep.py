"""Tests for the INT8 quantization sweep script."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.config import (
    BenchmarkConfig,
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    DetectCalibrationConfig,
    DetectOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
)
from models.optimization.ort_quantize import (
    build_yolo_calibration_loader,
    letterbox_yolo_image,
    onnx_input_name,
)
from models.training.config import DatasetSpec
from scripts.quant_sweep import (
    iter_sweep_variants,
    run_quant_sweep,
    sibling_validate_config_path,
)


def _tiny_eval_loader(*, n: int = 8, image_size: int = 32, classes: int = 3):
    images = torch.randn(n, 3, image_size, image_size)
    targets = torch.arange(n, dtype=torch.long) % classes
    return DataLoader(TensorDataset(images, targets), batch_size=4)


def _tiny_calib_loader(*, n: int = 16, image_size: int = 32):
    images = torch.rand(n, 3, image_size, image_size)
    targets = torch.zeros(n, dtype=torch.long)
    return DataLoader(TensorDataset(images, targets), batch_size=1)


def test_iter_sweep_variants_covers_full_grid():
    from models.optimization.config import QuantizationConfig

    variants = iter_sweep_variants(QuantizationConfig())
    assert len(variants) == 24
    keys = {
        (item.format, item.activation_type, item.per_channel, item.calibrate_method)
        for item in variants
    }
    assert len(keys) == 24
    assert all(item.weight_type == "qint8" for item in variants)


def test_sibling_validate_config_uses_optimize_stem():
    path = sibling_validate_config_path(Path("configs/optimize/resnet50_cifar100.yml"))
    assert path.name == "resnet50_cifar100.yml"
    assert path.parent.name == "validate"
    assert path.is_file()


def test_letterbox_yolo_image_is_square_unit_tensor():
    image = Image.new("RGB", (20, 10), color=(255, 0, 0))
    tensor = letterbox_yolo_image(image, 16)
    assert tuple(tensor.shape) == (3, 16, 16)
    assert float(tensor.max()) <= 1.0
    assert float(tensor.min()) >= 0.0


def test_onnx_input_name_reads_graph_and_falls_back(tmp_path: Path):
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"not-onnx")
    assert onnx_input_name(dummy) == "input"

    class Tiny(torch.nn.Module):
        def forward(self, images):
            return images.mean(dim=(2, 3))

    onnx_path = tmp_path / "images.onnx"
    model = Tiny().eval()
    torch.onnx.export(
        model,
        torch.randn(1, 3, 8, 8),
        str(onnx_path),
        input_names=["images"],
        output_names=["output0"],
        opset_version=18,
        dynamo=False,
    )
    assert onnx_input_name(onnx_path) == "images"


def test_yolo_calibration_loader_samples_train_split(tmp_path: Path):
    root = tmp_path / "coco"
    images = root / "images"
    images.mkdir(parents=True)
    for index in range(6):
        Image.new("RGB", (24, 16), color=(index * 20, 8, 16)).save(
            images / f"img_{index}.jpg"
        )
    (root / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
    )
    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(architecture="yolo", variant="yolov8n"),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=DetectCalibrationConfig(
            dataset=DatasetSpec(name="yolo", root=str(root), split="train"),
            num_samples=4,
            seed=42,
        ),
    )
    loader = build_yolo_calibration_loader(config)
    batch, labels = next(iter(loader))
    assert batch.shape[1:] == (3, 32, 32)
    assert labels.tolist() == [0] * batch.shape[0]
    assert len(loader.dataset) == 4
    again = build_yolo_calibration_loader(config)
    assert list(loader.dataset.indices) == list(again.dataset.indices)


def _write_tiny_fp32_onnx(_config, work_dir: Path) -> Path:
    class TinyClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            hidden = torch.relu(self.conv(inputs))
            hidden = self.pool(hidden).flatten(1)
            return self.fc(hidden)

    onnx_path = work_dir / "model.onnx"
    torch.onnx.export(
        TinyClassifier().eval(),
        torch.randn(1, 3, 32, 32),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=False,
    )
    return onnx_path


def test_quant_sweep_tiny_efficientnet_under_30s(tmp_path: Path, monkeypatch):
    weights = tmp_path / "best.pt"
    EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        device="cpu",
    ).save(str(weights))
    monkeypatch.setattr(
        "scripts.quant_sweep.export_fp32_onnx",
        _write_tiny_fp32_onnx,
    )

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="sweep",
            output_dir=str(tmp_path / "artifacts"),
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(weights),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(num_samples=16, seed=42, num_workers=0),
        benchmark=BenchmarkConfig(warmup=0, runs=2, intra_op_threads=1),
    )
    output = tmp_path / "quant_sweep_tiny.md"
    started = time.perf_counter()
    written = run_quant_sweep(
        config,
        config_path=Path("configs/optimize/efficientnet_b0_tiny_imagenet.yml"),
        output=output,
        eval_limit=8,
        calib_loader=_tiny_calib_loader(),
        eval_loader=_tiny_eval_loader(),
    )
    elapsed = time.perf_counter() - started
    assert written == output
    assert output.is_file()
    text = output.read_text(encoding="utf-8")
    assert "Quantization sweep: efficientnet_b0_tiny_imagenet" in text
    assert "| fp32 |" in text
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| ")
        and not line.startswith("| variant")
        and "---" not in line
    ]
    assert len(rows) == 25
    for line in rows:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert cells[-1] == ""
        assert cells[5] != ""
        assert cells[6] != ""
    assert elapsed < 30.0
