"""Tests for training config loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.db.seed import (
    CIFAR100_DATASET_ID,
    COCO_SAMPLE_DATASET_ID,
    TINY_IMAGENET_DATASET_ID,
)
from models.training.config import (
    ClassifyTrainConfig,
    DetectTrainConfig,
    load_train_config,
)
from tests.models.conftest import register_catalog_dataset


def test_load_resnet_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.model.architecture == "resnet"
    assert config.model.variant == "resnet50"
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.name == "cifar100"
    assert config.data.train_dataset.dataset_id == str(CIFAR100_DATASET_ID)
    assert config.data.train_dataset.split == "train_fit"
    assert config.data.val_dataset is not None
    assert config.data.val_dataset.split == "holdout"
    assert config.data.val_dataset.dataset_id == str(CIFAR100_DATASET_ID)
    assert config.data.selection is not None
    assert config.data.selection.fraction == 0.1
    assert config.data.selection.seed == 42
    assert config.model.freeze.backbone is False
    assert config.model.freeze.except_last_n == 2
    assert config.data.transforms.name == "cifar100_classify"
    assert config.data.transforms.version == "1"
    assert Path(config.data.transforms.recipe).name == "cifar100_classify.yml"
    assert not config.is_yolo
    assert seeded_catalog["cifar100"] == str(CIFAR100_DATASET_ID)


def test_load_smoke_classifier_config_reads_max_samples(
    seeded_catalog: dict[str, str],
) -> None:
    config = load_train_config("configs/train/efficientnet_b0_tiny_imagenet_smoke.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.data.max_samples == 128
    assert seeded_catalog["tiny_imagenet"]


def test_max_samples_must_be_positive(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    dataset_id = seeded_catalog["cifar100"]
    path = tmp_path / "bad_cap.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {
                        "dataset_id": dataset_id,
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": dataset_id,
                        "split": "test",
                    },
                    "max_samples": 0,
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="max_samples"):
        load_train_config(path)


def test_load_tiny_imagenet_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/efficientnet_b0_tiny_imagenet.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.dataset_id == str(TINY_IMAGENET_DATASET_ID)
    assert config.data.train_dataset.split == "train_fit"
    assert config.data.val_dataset is not None
    assert config.data.val_dataset.split == "holdout"
    assert config.data.selection is not None
    assert config.data.selection.fraction == 0.1
    assert config.data.selection.seed == 42
    assert config.model.freeze.backbone is False
    assert config.model.freeze.except_last_n == 2
    assert config.data.transforms.name == "imagenet_classify"
    assert config.data.transforms.version == "2"
    assert config.train.epochs == 2
    assert config.train.mixed_precision.enabled is False
    assert config.train.scheduler.interval == "step"
    assert config.train.scheduler.warmup_epochs == 0.5
    assert config.train.label_smoothing == 0.1
    assert config.train.mixing.prob == 1.0
    timing = load_train_config("configs/train/efficientnet_b0_tiny_imagenet_timing.yml")
    assert isinstance(timing, ClassifyTrainConfig)
    assert timing.data.max_samples == 2000
    assert timing.train.epochs == 1
    # The timing run must match production, or its images/s cannot size the epochs.
    assert timing.train.mixed_precision == config.train.mixed_precision
    assert timing.experiment.output_dir.endswith("efficientnet_b0_tiny_imagenet_timing")
    yolo = load_train_config("configs/train/yolov8n_coco_sample.yml")
    assert isinstance(yolo, DetectTrainConfig)
    assert yolo.train.epochs == 10
    assert seeded_catalog["tiny_imagenet"] == str(TINY_IMAGENET_DATASET_ID)


def test_load_yolo_detect_config(catalog_db: Path, tmp_path: Path):
    root = tmp_path / "yolo_ds"
    dataset_id = register_catalog_dataset(
        slug="yolo_local",
        format="yolo",
        root=root,
        num_classes=1,
    )
    path = tmp_path / "yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": dataset_id, "image_size": 640},
                "train": {"epochs": 2, "amp": True, "yolo_kwargs": {"patience": 5}},
            }
        )
    )
    config = load_train_config(path)
    assert isinstance(config, DetectTrainConfig)
    assert config.is_yolo
    assert config.data.dataset_id == dataset_id
    assert config.data.yolo_data_yaml == str((root / "data.yaml").resolve())
    assert config.train.amp is True
    assert config.train.yolo_kwargs["patience"] == 5


def test_load_yolo_sample_config(seeded_catalog: dict[str, str]):
    config = load_train_config("configs/train/yolov8n_coco_sample.yml")
    assert isinstance(config, DetectTrainConfig)
    assert config.data.dataset_id == str(COCO_SAMPLE_DATASET_ID)
    assert Path(config.data.yolo_data_yaml).name == "data.yaml"
    assert seeded_catalog["coco_sample"] == str(COCO_SAMPLE_DATASET_ID)


def test_classifier_config_requires_datasets(tmp_path: Path):
    path = tmp_path / "bad.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="train_dataset"):
        load_train_config(path)


def test_classifier_config_requires_dataset_id(tmp_path: Path):
    path = tmp_path / "split_only.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {"split": "train"},
                    "val_dataset": {"split": "test"},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="dataset_id"):
        load_train_config(path)


def test_classifier_name_key_rejected(tmp_path: Path):
    path = tmp_path / "name_only.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {"name": "cifar100", "split": "train"},
                    "val_dataset": {"name": "cifar100", "split": "test"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_yolo_config_requires_dataset_id(tmp_path: Path):
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {},
            }
        )
    )
    with pytest.raises(ValueError, match="dataset_id"):
        load_train_config(path)


def test_conflicting_freeze_options_rejected(catalog_db: Path, tmp_path: Path):
    dataset_id = register_catalog_dataset(
        slug="cifar_freeze",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )
    path = tmp_path / "freeze.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "freeze": {"backbone": True, "except_last_n": 2},
                },
                "data": {
                    "train_dataset": {"dataset_id": dataset_id, "split": "train"},
                    "val_dataset": {"dataset_id": dataset_id, "split": "test"},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Pass only one"):
        load_train_config(path)


def test_unsupported_architecture_rejected(tmp_path: Path):
    path = tmp_path / "vit.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "vit", "variant": "vit_b"},
                "data": {
                    "train_dataset": {"name": "cifar100", "split": "train"},
                    "val_dataset": {"name": "cifar100", "split": "test"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        load_train_config(path)


def test_unknown_classify_data_key_rejected(tmp_path: Path):
    path = tmp_path / "unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "foo": 1,
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "test",
                    },
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_nested_freeze_key_rejected(tmp_path: Path):
    path = tmp_path / "freeze_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "freeze": {"backbone": True, "layers": 2},
                },
                "data": {
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "test",
                    },
                },
            }
        )
    )
    with pytest.raises(ValueError, match="model.freeze"):
        load_train_config(path)


def test_unknown_yolo_data_key_rejected(tmp_path: Path):
    path = tmp_path / "yolo_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {
                    "dataset_id": "00000000-0000-0000-0000-000000000002",
                    "foo": True,
                },
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_top_level_key_rejected(tmp_path: Path):
    path = tmp_path / "top_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "optimizer": {"lr": 0.1},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_unknown_yolo_variant_rejected(catalog_db: Path, tmp_path: Path):
    dataset_id = register_catalog_dataset(
        slug="yolo_bad_variant",
        format="yolo",
        root=tmp_path / "yolo_bad",
    )
    path = tmp_path / "bad_yolo.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yoloX"},
                "data": {"dataset_id": dataset_id},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown YOLO variant"):
        load_train_config(path)


def _selection_payload(dataset_id: str, **data_overrides) -> dict:
    data = {
        "train_dataset": {"dataset_id": dataset_id, "split": "train_fit"},
        "val_dataset": {"dataset_id": dataset_id, "split": "holdout"},
        "selection": {"fraction": 0.1, "seed": 42},
        "transforms": {"name": "cifar100_classify", "version": "1"},
    }
    data.update(data_overrides)
    return {
        "model": {"architecture": "resnet", "variant": "resnet18"},
        "data": data,
        "train": {"epochs": 1, "scheduler": {"name": "none"}},
    }


def test_selection_rejects_official_val_split(catalog_db: Path, tmp_path: Path) -> None:
    root = tmp_path / "cifar"
    root.mkdir()
    dataset_id = register_catalog_dataset(
        slug="cifar_selection_val",
        format="cifar100",
        root=root,
        num_classes=100,
    )
    path = tmp_path / "select_val.yml"
    path.write_text(
        yaml.dump(
            _selection_payload(
                dataset_id,
                val_dataset={"dataset_id": dataset_id, "split": "val"},
            )
        )
    )
    with pytest.raises(ValueError, match="val_dataset.split"):
        load_train_config(path)


def test_selection_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "select_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train_fit",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "holdout",
                    },
                    "selection": {"fraction": 0.1, "seed": 42, "extra": True},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="data.selection"):
        load_train_config(path)


def test_holdout_split_requires_selection(catalog_db: Path, tmp_path: Path) -> None:
    root = tmp_path / "cifar"
    root.mkdir()
    dataset_id = register_catalog_dataset(
        slug="cifar_holdout_no_selection",
        format="cifar100",
        root=root,
        num_classes=100,
    )
    path = tmp_path / "holdout_no_selection.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {"dataset_id": dataset_id, "split": "train"},
                    "val_dataset": {"dataset_id": dataset_id, "split": "holdout"},
                    "transforms": {"name": "cifar100_classify", "version": "1"},
                },
                "train": {"epochs": 1, "scheduler": {"name": "none"}},
            }
        )
    )
    with pytest.raises(ValueError, match="require data.selection"):
        load_train_config(path)


def _minimal_classify_payload(dataset_id: str, train: dict | None = None) -> dict:
    payload = {
        "model": {"architecture": "resnet", "variant": "resnet18"},
        "data": {
            "train_dataset": {"dataset_id": dataset_id, "split": "train"},
            "val_dataset": {"dataset_id": dataset_id, "split": "test"},
            "transforms": {"name": "cifar100_classify", "version": "1"},
        },
        "train": {"epochs": 1, "scheduler": {"name": "none"}},
    }
    if train:
        payload["train"].update(train)
    return payload


def test_omitted_mixing_stays_off(seeded_catalog: dict[str, str]) -> None:
    config = load_train_config("configs/train/resnet50_cifar100.yml")
    assert isinstance(config, ClassifyTrainConfig)
    assert config.train.label_smoothing == 0.0
    assert config.train.mixing.prob == 0.0
    assert seeded_catalog["cifar100"]


def test_parse_mixing_and_label_smoothing(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "mix.yml"
    path.write_text(
        yaml.dump(
            _minimal_classify_payload(
                seeded_catalog["cifar100"],
                {
                    "label_smoothing": 0.1,
                    "mixing": {
                        "mixup_alpha": 0.2,
                        "cutmix_alpha": 1.0,
                        "prob": 0.5,
                        "switch_prob": 0.3,
                    },
                },
            )
        )
    )
    config = load_train_config(path)
    assert isinstance(config, ClassifyTrainConfig)
    assert config.train.label_smoothing == 0.1
    assert config.train.mixing.mixup_alpha == 0.2
    assert config.train.mixing.cutmix_alpha == 1.0
    assert config.train.mixing.prob == 0.5
    assert config.train.mixing.switch_prob == 0.3


def test_present_mixing_block_uses_on_defaults(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "mix_defaults.yml"
    path.write_text(
        yaml.dump(_minimal_classify_payload(seeded_catalog["cifar100"], {"mixing": {}}))
    )
    config = load_train_config(path)
    assert isinstance(config, ClassifyTrainConfig)
    assert config.train.mixing.mixup_alpha == 0.8
    assert config.train.mixing.cutmix_alpha == 1.0
    assert config.train.mixing.prob == 1.0
    assert config.train.mixing.switch_prob == 0.5


def test_unknown_mixing_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "mix_unknown.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "resnet", "variant": "resnet18"},
                "data": {
                    "train_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "train",
                    },
                    "val_dataset": {
                        "dataset_id": "00000000-0000-0000-0000-000000000001",
                        "split": "test",
                    },
                },
                "train": {"mixing": {"prob": 1.0, "alpha": 0.2}},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_label_smoothing_out_of_range_rejected(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "smooth.yml"
    path.write_text(
        yaml.dump(
            _minimal_classify_payload(
                seeded_catalog["cifar100"], {"label_smoothing": 1.0}
            )
        )
    )
    with pytest.raises(ValueError, match="label_smoothing"):
        load_train_config(path)


def test_mixing_prob_out_of_range_rejected(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "mix_prob.yml"
    path.write_text(
        yaml.dump(
            _minimal_classify_payload(
                seeded_catalog["cifar100"], {"mixing": {"prob": 1.5}}
            )
        )
    )
    with pytest.raises(ValueError, match="mixing.prob"):
        load_train_config(path)


def test_mixing_requires_positive_alpha_when_prob_on(
    seeded_catalog: dict[str, str], tmp_path: Path
) -> None:
    path = tmp_path / "mix_alpha.yml"
    path.write_text(
        yaml.dump(
            _minimal_classify_payload(
                seeded_catalog["cifar100"],
                {"mixing": {"mixup_alpha": 0.0, "cutmix_alpha": 0.0, "prob": 1.0}},
            )
        )
    )
    with pytest.raises(ValueError, match="mixup_alpha > 0 or cutmix_alpha > 0"):
        load_train_config(path)


def test_yolo_rejects_mixing_and_label_smoothing(tmp_path: Path) -> None:
    path = tmp_path / "yolo_mix.yml"
    path.write_text(
        yaml.dump(
            {
                "model": {"architecture": "yolo", "variant": "yolov8n"},
                "data": {"dataset_id": "00000000-0000-0000-0000-000000000002"},
                "train": {"mixing": {"prob": 1.0}, "label_smoothing": 0.1},
            }
        )
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_selection_requires_matching_dataset_ids(
    catalog_db: Path, tmp_path: Path
) -> None:
    train_root = tmp_path / "cifar_train"
    val_root = tmp_path / "cifar_val"
    train_root.mkdir()
    val_root.mkdir()
    train_id = register_catalog_dataset(
        slug="cifar_selection_train",
        format="cifar100",
        root=train_root,
        num_classes=100,
    )
    val_id = register_catalog_dataset(
        slug="cifar_selection_other",
        format="cifar100",
        root=val_root,
        num_classes=100,
    )
    path = tmp_path / "select_mismatch.yml"
    path.write_text(
        yaml.dump(
            _selection_payload(
                train_id,
                val_dataset={"dataset_id": val_id, "split": "holdout"},
            )
        )
    )
    with pytest.raises(ValueError, match="same dataset_id"):
        load_train_config(path)
