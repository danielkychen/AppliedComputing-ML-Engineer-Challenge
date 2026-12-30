"""INT8 calibration sampling: stratified, seeded, and off the eval split."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from models.data.datasets import (
    build_dataset,
    classification_labels,
    stratified_sample_indices,
)
from models.optimization.config import (
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
)
from models.optimization.onnx_export import export_classifier_onnx
from models.optimization.ort_quantize import (
    DEFAULT_CALIBRATION_BATCH_SIZE,
    build_calibration_loader,
    calibration_loader_batch_size,
)
from models.training.config import DatasetSpec


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=color).save(path)


def _tiny_imagenet_train_and_val(
    root: Path, *, classes: int = 4, per_class: int = 10
) -> Path:
    wnids = [f"n{class_id:08d}" for class_id in range(classes)]
    for class_id, wnid in enumerate(wnids):
        class_dir = root / "train" / wnid
        for index in range(per_class):
            _write_image(
                class_dir / f"train_{index}.JPEG",
                color=(class_id * 40, index * 10, 80),
            )
    val_images = root / "val" / "images"
    val_images.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for class_id, wnid in enumerate(wnids):
        name = f"val_{class_id}.JPEG"
        _write_image(val_images / name, color=(200, class_id * 20, 10))
        lines.append(f"{name}\t{wnid}\t0\t0\t31\t31")
    (root / "wnids.txt").write_text("\n".join(wnids) + "\n")
    (root / "val" / "val_annotations.txt").write_text("\n".join(lines) + "\n")
    return root


def test_stratified_sample_indices_are_deterministic_and_proportional() -> None:
    labels = [0] * 20 + [1] * 20 + [2] * 20
    first = stratified_sample_indices(labels, 15, seed=42)
    second = stratified_sample_indices(labels, 15, seed=42)
    other = stratified_sample_indices(labels, 15, seed=7)

    assert first == second
    assert first != other
    assert first == sorted(first)
    assert len(first) == 15
    counts = Counter(labels[i] for i in first)
    assert counts == {0: 5, 1: 5, 2: 5}

    all_indices = stratified_sample_indices(labels, 100, seed=42)
    assert all_indices == list(range(len(labels)))


def test_stratified_sample_indices_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="num_samples"):
        stratified_sample_indices([0, 1], 0, seed=42)
    with pytest.raises(ValueError, match="empty"):
        stratified_sample_indices([], 4, seed=42)


def test_calibration_loader_never_touches_eval_split(tmp_path: Path) -> None:
    root = _tiny_imagenet_train_and_val(tmp_path / "tiny")
    train = build_dataset("tiny_imagenet", "train", root=str(root))
    val = build_dataset("tiny_imagenet", "val", root=str(root))
    train_paths = {Path(path) for path, _label in train.dataset.samples}
    val_paths = {Path(path) for path, _label in val.samples}

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="cal", output_dir=str(tmp_path / "out")
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            num_classes=4,
        ),
        export=ExportConfig(formats=["onnx_int8"], image_size=32, batch_size=1),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(
                name="tiny_imagenet",
                root=str(root),
                split="train",
            ),
            transforms_recipe="imagenet_classify@1",
            num_samples=8,
            seed=42,
            num_workers=0,
        ),
    )
    loader = build_calibration_loader(config)
    subset = loader.dataset
    sampled_paths = {Path(train.dataset.samples[index][0]) for index in subset.indices}

    assert sampled_paths
    assert sampled_paths <= train_paths
    assert sampled_paths.isdisjoint(val_paths)
    assert len(subset) == 8
    labels = classification_labels(train)
    counts = Counter(labels[i] for i in subset.indices)
    assert set(counts) <= {0, 1, 2, 3}


def test_calibration_batch_independent_of_export_batch(
    tmp_path: Path,
) -> None:
    import torch

    from models.architectures.efficientnet import EfficientNetModel
    from models.optimization.classify_export import load_classifier

    calib = tmp_path / "calib"
    for index in range(6):
        _write_image(calib / "class_a" / f"{index}.png", color=(index * 10, 20, 30))

    weights = tmp_path / "best.pt"
    EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        device="cpu",
    ).save(str(weights))

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="dyn", output_dir=str(tmp_path / "out")
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(weights),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx_int8"], image_size=32, batch_size=1, opset=18
        ),
        calibration=ClassifyCalibrationConfig(
            dataset=DatasetSpec(
                name="image_folder",
                root=str(calib),
                split="train",
            ),
            transforms_recipe="imagenet_classify@1",
            num_samples=4,
            seed=42,
            num_workers=0,
        ),
    )
    model = load_classifier(config, torch.device("cpu"))
    onnx_path = tmp_path / "model.onnx"
    export_classifier_onnx(
        model,
        onnx_path,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )

    assert calibration_loader_batch_size(num_samples=4, onnx_path=onnx_path) == 4
    loader = build_calibration_loader(config, onnx_path=onnx_path)
    assert loader.batch_size == 4
    assert loader.batch_size != config.export.batch_size
    images, _targets = next(iter(loader))
    assert images.shape[0] == 4
    assert DEFAULT_CALIBRATION_BATCH_SIZE == 32
