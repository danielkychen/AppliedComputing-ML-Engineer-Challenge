"""Tests for batch MixUp / CutMix and the classification mixing train path."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.data.mixing import MixingConfig, dominant_labels, mix_batch, mixing_enabled
from models.training.classifier_trainer import train_classifier
from models.training.config import ClassifyTrainConfig, load_train_config
from models.training.resolved_config import dump_resolved_train_config
from models.training.tracking import build_train_run_spec
from tests.models.conftest import register_catalog_dataset


def _batch(
    batch_size: int = 4, num_classes: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.arange(batch_size * 3 * 8 * 8, dtype=torch.float32).reshape(
        batch_size, 3, 8, 8
    )
    targets = torch.arange(batch_size) % num_classes
    return images, targets


def _generator(seed: int = 0) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def test_mixup_targets_sum_to_one() -> None:
    images, targets = _batch()
    mixed_images, mixed_targets = mix_batch(
        images,
        targets,
        config=MixingConfig(mixup_alpha=0.8, cutmix_alpha=0.0, prob=1.0),
        num_classes=3,
        generator=_generator(),
    )
    assert mixed_images.shape == images.shape
    assert mixed_targets.shape == (images.size(0), 3)
    assert torch.allclose(mixed_targets.sum(dim=1), torch.ones(images.size(0)))


def test_cutmix_targets_sum_to_one() -> None:
    images, targets = _batch()
    mixed_images, mixed_targets = mix_batch(
        images,
        targets,
        config=MixingConfig(mixup_alpha=0.0, cutmix_alpha=1.0, prob=1.0),
        num_classes=3,
        generator=_generator(),
    )
    assert mixed_images.shape == images.shape
    assert mixed_targets.shape == (images.size(0), 3)
    assert torch.allclose(mixed_targets.sum(dim=1), torch.ones(images.size(0)))


def test_mixing_is_seeded() -> None:
    images, targets = _batch()
    config = MixingConfig(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5)
    first_images, first_targets = mix_batch(
        images.clone(),
        targets.clone(),
        config=config,
        num_classes=3,
        generator=_generator(7),
    )
    second_images, second_targets = mix_batch(
        images.clone(),
        targets.clone(),
        config=config,
        num_classes=3,
        generator=_generator(7),
    )
    other_images, other_targets = mix_batch(
        images.clone(),
        targets.clone(),
        config=config,
        num_classes=3,
        generator=_generator(8),
    )
    assert torch.equal(first_images, second_images)
    assert torch.equal(first_targets, second_targets)
    assert not (
        torch.equal(first_images, other_images)
        and torch.equal(first_targets, other_targets)
    )


def test_prob_zero_leaves_batch_byte_identical() -> None:
    images, targets = _batch()
    mixed_images, mixed_targets = mix_batch(
        images,
        targets,
        config=MixingConfig(mixup_alpha=0.8, cutmix_alpha=1.0, prob=0.0),
        num_classes=3,
        generator=_generator(),
    )
    assert mixed_images is images
    assert mixed_targets is targets
    assert mixed_images.numpy().tobytes() == images.numpy().tobytes()
    assert mixed_targets.numpy().tobytes() == targets.numpy().tobytes()


def test_dominant_labels_from_mixed_targets() -> None:
    mixed = torch.tensor([[0.1, 0.9, 0.0], [0.7, 0.2, 0.1]])
    assert torch.equal(dominant_labels(mixed), torch.tensor([1, 0]))
    hard = torch.tensor([2, 0])
    assert dominant_labels(hard) is hard


def test_mixing_enabled_requires_prob_and_alpha() -> None:
    assert mixing_enabled(None) is False
    assert mixing_enabled(MixingConfig()) is False
    assert (
        mixing_enabled(MixingConfig(prob=1.0, mixup_alpha=0.0, cutmix_alpha=0.0))
        is False
    )
    assert mixing_enabled(MixingConfig(prob=1.0)) is True


class _TinyClassifier(nn.Module):
    """Tiny stand-in with the freeze/save API the trainer expects."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 8 * 8, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc(images.flatten(1))

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def save(self, weights_path: str, **metadata) -> None:
        path = Path(weights_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ckpt")


def _fake_loaders(steps: int, batch_size: int = 2):
    images = torch.randn(steps * batch_size, 3, 8, 8)
    targets = torch.randint(0, 2, (steps * batch_size,))
    dataset = TensorDataset(images, targets)
    loader = DataLoader(dataset, batch_size=batch_size)
    return type(
        "Loaders",
        (),
        {
            "train": loader,
            "val": loader,
            "num_classes": 2,
            "transforms": None,
        },
    )()


def _write_mixing_train_config(path: Path, dataset_id: str, output_dir: Path) -> Path:
    payload = {
        "experiment": {
            "name": "mix_smoke",
            "output_dir": str(output_dir),
            "device": "cpu",
            "seed": 0,
        },
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": 2,
            "pretrained": False,
            "freeze": {"backbone": True},
        },
        "data": {
            "train_dataset": {"dataset_id": dataset_id, "split": "train"},
            "val_dataset": {"dataset_id": dataset_id, "split": "test"},
            "image_size": 8,
            "num_workers": 0,
            "transforms": {"name": "cifar100_classify", "version": "1"},
        },
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "adamw", "lr": 1e-3},
            "scheduler": {"name": "none"},
            "mixed_precision": {"enabled": False},
            "grad_clip": {"enabled": False},
            "label_smoothing": 0.1,
            "mixing": {
                "mixup_alpha": 0.8,
                "cutmix_alpha": 1.0,
                "prob": 1.0,
                "switch_prob": 0.5,
            },
        },
        "logging": {"log_every_n_steps": 1},
    }
    path.write_text(yaml.dump(payload))
    return path


@pytest.fixture
def cifar_dataset_id(catalog_db: Path, tmp_path: Path) -> str:
    return register_catalog_dataset(
        slug="cifar100",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )


def test_tiny_train_with_mixing_records_settings(
    tmp_path: Path, cifar_dataset_id: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A mixing-on CPU run trains and records approximate accuracy plus params."""
    path = _write_mixing_train_config(
        tmp_path / "mix.yml", cifar_dataset_id, tmp_path / "out"
    )
    config = load_train_config(path)
    assert isinstance(config, ClassifyTrainConfig)
    assert config.train.label_smoothing == 0.1
    assert config.train.mixing.prob == 1.0
    assert config.train.mixing.mixup_alpha == 0.8

    tiny = _TinyClassifier()
    with (
        patch(
            "models.training.classifier_trainer.build_dataloaders",
            return_value=_fake_loaders(4),
        ),
        patch(
            "models.training.classifier_trainer.build_classifier",
            return_value=tiny,
        ),
    ):
        summary = train_classifier(config)

    captured = capsys.readouterr().out
    assert "label_smoothing=0.1" in captured
    assert "mixing=on" in captured
    assert "(approx)" in captured
    assert math.isfinite(float(summary["history"][0]["train_loss"]))
    assert summary["train_accuracy_approximate"] is True
    assert summary["history"][0]["train_accuracy_approximate"] is True

    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert metrics["train_accuracy_approximate"] is True
    resolved = dump_resolved_train_config(config)
    assert resolved["train"]["label_smoothing"] == 0.1
    assert resolved["train"]["mixing"]["prob"] == 1.0
    params = build_train_run_spec(config, summary).params
    assert params["label_smoothing"] == 0.1
    assert params["mixup_alpha"] == 0.8
    assert params["cutmix_alpha"] == 1.0
    assert params["mixing_prob"] == 1.0
    assert params["mixing_switch_prob"] == 0.5
