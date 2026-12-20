"""Tests for mixed precision, grad clip, and scheduler config parsing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
from torch.utils.data import DataLoader, TensorDataset

from models.training.classifier_trainer import (
    build_scheduler,
    step_scheduler,
    train_classifier,
)
from models.training.config import load_train_config
from models.training.tracking import build_train_run_spec
from models.training.reproduce_config import train_yaml_from_resolved
from models.training.resolved_config import dump_resolved_train_config
from tests.models.conftest import register_catalog_dataset


def _write_minimal_classifier_config(
    path: Path, train_block: dict, dataset_id: str
) -> Path:
    payload = {
        "model": {"architecture": "resnet", "variant": "resnet18"},
        "data": {
            "train_dataset": {"dataset_id": dataset_id, "split": "train"},
            "val_dataset": {"dataset_id": dataset_id, "split": "test"},
            "transforms": {"name": "cifar100_classify", "version": "1"},
        },
        "train": train_block,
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


def test_sample_configs_parse_amp_clip_scheduler(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert config.train.mixed_precision.enabled is False
    assert config.train.mixed_precision.dtype == "bfloat16"
    assert config.train.grad_clip.enabled is True
    assert config.train.grad_clip.max_norm == 1.0
    assert config.train.scheduler.name == "cosine"
    assert config.train.scheduler.interval == "step"
    assert config.train.scheduler.warmup_epochs == 0.2
    assert config.train.amp is False  # alias
    smoke = load_train_config("configs/train/resnet50_cifar100_smoke.yml")
    assert smoke.train.mixed_precision.enabled is True


def test_legacy_amp_and_grad_clip_scalars(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "legacy.yml",
        {
            "epochs": 5,
            "amp": False,
            "grad_clip": 0.5,
            "scheduler": {"name": "step", "step_size": 2, "gamma": 0.5},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.mixed_precision.enabled is False
    assert config.train.grad_clip.enabled is True
    assert config.train.grad_clip.max_norm == 0.5
    assert config.train.scheduler.name == "step"


def test_grad_clip_null_disables(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "noclip.yml",
        {"epochs": 5, "grad_clip": None, "scheduler": {"name": "none"}},
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.grad_clip.enabled is False


def test_mixed_precision_bfloat16(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bf16.yml",
        {
            "epochs": 5,
            "mixed_precision": {"enabled": True, "dtype": "bfloat16"},
            "scheduler": {"name": "none"},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.mixed_precision.dtype == "bfloat16"


def test_cpu_float16_mixed_precision_rejected(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "fp16_cpu.yml",
        {
            "epochs": 1,
            "mixed_precision": {"enabled": True, "dtype": "float16"},
            "scheduler": {"name": "none"},
        },
        cifar_dataset_id,
    )
    payload = yaml.safe_load(path.read_text())
    payload["experiment"] = {"device": "cpu"}
    path.write_text(yaml.dump(payload))
    with pytest.raises(ValueError, match="bfloat16"):
        load_train_config(path)


def test_build_cosine_with_warmup_scheduler(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "warm.yml",
        {
            "epochs": 10,
            "scheduler": {"name": "cosine", "warmup_epochs": 2, "eta_min": 1e-5},
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    model = nn.Linear(4, 2)
    opt = AdamW(model.parameters(), lr=1e-3)
    sched = build_scheduler(opt, config, steps_per_epoch=8)
    assert isinstance(sched, SequentialLR)


def test_build_plateau_and_step(tmp_path: Path, cifar_dataset_id: str):
    plateau_path = _write_minimal_classifier_config(
        tmp_path / "plateau.yml",
        {
            "epochs": 10,
            "scheduler": {
                "name": "plateau",
                "monitor": "val_loss",
                "patience": 2,
                "factor": 0.5,
            },
        },
        cifar_dataset_id,
    )
    step_path = _write_minimal_classifier_config(
        tmp_path / "step.yml",
        {"epochs": 10, "scheduler": {"name": "step", "step_size": 3, "gamma": 0.1}},
        cifar_dataset_id,
    )
    model = nn.Linear(4, 2)
    opt = AdamW(model.parameters(), lr=1e-3)

    plateau_cfg = load_train_config(plateau_path)
    plateau = build_scheduler(opt, plateau_cfg)
    assert isinstance(plateau, ReduceLROnPlateau)
    step_scheduler(plateau, {"val_loss": 1.0}, plateau_cfg)

    step_cfg = load_train_config(step_path)
    step = build_scheduler(AdamW(model.parameters(), lr=1e-3), step_cfg)
    assert isinstance(step, StepLR)


def test_invalid_scheduler_rejected(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bad.yml",
        {"epochs": 5, "scheduler": {"name": "one_cycle"}},
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        load_train_config(path)


def test_warmup_epochs_must_be_less_than_epochs(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bad_warm.yml",
        {"epochs": 3, "scheduler": {"name": "cosine", "warmup_epochs": 3}},
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="warmup_epochs"):
        load_train_config(path)


def test_warmup_steps_resolved_config_reloads(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "warm_steps.yml",
        {
            "epochs": 1,
            "scheduler": {
                "name": "cosine",
                "warmup_steps": 8,
                "eta_min": 1e-5,
            },
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    resolved = dump_resolved_train_config(config)
    scheduler = resolved["train"]["scheduler"]
    assert scheduler["warmup_steps"] == 8
    assert "warmup_epochs" not in scheduler

    repro = train_yaml_from_resolved(resolved, output_dir=str(tmp_path / "repro"))
    repro_path = tmp_path / "repro.yml"
    repro_path.write_text(yaml.dump(repro))
    reloaded = load_train_config(repro_path)
    assert reloaded.train.scheduler.warmup_steps == 8
    assert reloaded.train.scheduler.warmup_epochs == 0.0

    # Older resolved dumps stored warmup_steps beside the default warmup_epochs.
    legacy = dict(repro)
    legacy["train"] = dict(repro["train"])
    legacy["train"]["scheduler"] = {
        **repro["train"]["scheduler"],
        "warmup_epochs": 0.0,
        "warmup_steps": 8,
    }
    legacy_path = tmp_path / "legacy_repro.yml"
    legacy_path.write_text(yaml.dump(legacy))
    legacy_cfg = load_train_config(legacy_path)
    assert legacy_cfg.train.scheduler.warmup_steps == 8


def test_warmup_steps_and_nonzero_warmup_epochs_rejected(
    tmp_path: Path, cifar_dataset_id: str
):
    path = _write_minimal_classifier_config(
        tmp_path / "both_warm.yml",
        {
            "epochs": 1,
            "scheduler": {
                "name": "cosine",
                "warmup_steps": 8,
                "warmup_epochs": 0.25,
            },
        },
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="warmup_steps"):
        load_train_config(path)


def test_fractional_warmup_epochs_parse(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "frac_warm.yml",
        {
            "epochs": 1,
            "scheduler": {
                "name": "cosine",
                "warmup_epochs": 0.25,
                "eta_min": 1e-5,
            },
        },
        cifar_dataset_id,
    )
    config = load_train_config(path)
    assert config.train.scheduler.interval == "step"
    assert config.train.scheduler.warmup_epochs == 0.25


def test_unknown_scheduler_interval_rejected(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "bad_interval.yml",
        {"epochs": 1, "scheduler": {"name": "cosine", "interval": "batch"}},
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="interval"):
        load_train_config(path)


def test_plateau_rejects_step_interval(tmp_path: Path, cifar_dataset_id: str):
    path = _write_minimal_classifier_config(
        tmp_path / "plateau_step.yml",
        {
            "epochs": 2,
            "scheduler": {"name": "plateau", "interval": "step"},
        },
        cifar_dataset_id,
    )
    with pytest.raises(ValueError, match="plateau"):
        load_train_config(path)


class _TinyClassifier(nn.Module):
    """Tiny stand-in with the freeze/save API the trainer expects."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * 8 * 8, 2)
        self.last_activation_dtype: torch.dtype | None = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.fc(images.flatten(1))
        # Validation runs without autocast; keep the train-time dtype.
        if self.training:
            self.last_activation_dtype = logits.dtype
        return logits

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


def test_one_epoch_cosine_lr_warms_up_then_decays(
    tmp_path: Path, cifar_dataset_id: str
):
    """A one-epoch cosine run must raise LR in warmup, then decay to eta_min."""
    eta_min = 1e-5
    steps = 16
    path = _write_minimal_classifier_config(
        tmp_path / "one_epoch.yml",
        {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "adamw", "lr": 1e-3},
            "scheduler": {
                "name": "cosine",
                "interval": "step",
                "warmup_epochs": 0.25,
                "eta_min": eta_min,
            },
            "mixed_precision": {"enabled": False},
            "grad_clip": {"enabled": False},
        },
        cifar_dataset_id,
    )
    payload = yaml.safe_load(path.read_text())
    payload["experiment"] = {
        "name": "lr_curve",
        "output_dir": str(tmp_path / "out"),
        "device": "cpu",
        "seed": 0,
    }
    payload["model"] = {
        "architecture": "resnet",
        "variant": "resnet18",
        "num_classes": 2,
        "pretrained": False,
        "freeze": {"backbone": True},
    }
    payload["data"]["image_size"] = 8
    payload["data"]["num_workers"] = 0
    payload["logging"] = {"log_every_n_steps": 1}
    path.write_text(yaml.dump(payload))

    config = load_train_config(path)
    with (
        patch(
            "models.training.classifier_trainer.build_dataloaders",
            return_value=_fake_loaders(steps),
        ),
        patch(
            "models.training.classifier_trainer.build_classifier",
            return_value=_TinyClassifier(),
        ),
    ):
        summary = train_classifier(config)

    curve = [float(row["lr"]) for row in summary["lr_history"]]
    assert len(curve) >= steps
    warmup_steps = 4  # 0.25 * 16
    warmup = curve[1 : warmup_steps + 1]
    assert warmup[-1] > warmup[0]
    assert warmup == sorted(warmup)
    decay = curve[warmup_steps + 1 :]
    assert decay[-1] < decay[0]
    assert curve[-1] == pytest.approx(eta_min, rel=1e-4, abs=1e-8)


def test_cpu_bf16_autocast_records_activations_and_finite_loss(
    tmp_path: Path, cifar_dataset_id: str, capsys: pytest.CaptureFixture[str]
):
    """CPU bf16 autocast must run in the forward pass and keep a finite loss."""
    path = _write_minimal_classifier_config(
        tmp_path / "bf16_cpu.yml",
        {
            "epochs": 1,
            "batch_size": 2,
            "optimizer": {"name": "adamw", "lr": 1e-3},
            "scheduler": {"name": "none"},
            "mixed_precision": {"enabled": True, "dtype": "bfloat16"},
            "grad_clip": {"enabled": False},
        },
        cifar_dataset_id,
    )
    payload = yaml.safe_load(path.read_text())
    payload["experiment"] = {
        "name": "bf16_cpu",
        "output_dir": str(tmp_path / "out"),
        "device": "cpu",
        "seed": 0,
    }
    payload["model"] = {
        "architecture": "resnet",
        "variant": "resnet18",
        "num_classes": 2,
        "pretrained": False,
        "freeze": {"backbone": True},
    }
    payload["data"]["image_size"] = 8
    payload["data"]["num_workers"] = 0
    payload["logging"] = {"log_every_n_steps": 1}
    path.write_text(yaml.dump(payload))

    config = load_train_config(path)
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
    assert "amp=True dtype=bfloat16" in captured
    assert tiny.last_activation_dtype == torch.bfloat16
    assert summary["amp_effective"] is True
    assert summary["amp_dtype_effective"] == "bfloat16"
    assert math.isfinite(float(summary["history"][0]["train_loss"]))
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert metrics["amp_effective"] is True
    assert metrics["amp_dtype_effective"] == "bfloat16"
    assert metrics["history"]
    spec = build_train_run_spec(config, summary)
    params = spec.params
    assert params["amp_effective"] is True
    assert params["amp_dtype_effective"] == "bfloat16"
    assert summary["wall_time_s"] > 0
    assert summary["train_images_per_sec"] > 0
    assert spec.metrics["wall_time_s"] == summary["wall_time_s"]
    assert spec.metrics["train_images_per_sec"] == summary["train_images_per_sec"]
