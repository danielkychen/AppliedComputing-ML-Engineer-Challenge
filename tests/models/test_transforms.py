"""Tests for Albumentations transform recipes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.data.transforms import (
    build_compose_from_steps,
    load_transform_recipe,
    resolve_recipe_path,
    resolve_recipe_version,
)
from models.training.config import load_train_config


def test_resolve_recipe_by_short_name():
    path = resolve_recipe_path("imagenet_classify")
    assert path.name == "imagenet_classify.yml"
    assert path.exists()


def test_resolve_recipe_missing():
    with pytest.raises(FileNotFoundError, match="Transform recipe not found"):
        resolve_recipe_path("does_not_exist_recipe")


def test_resolve_recipe_version_and_unknown_pair():
    path = resolve_recipe_version("cifar100_classify", "1")
    assert path.name == "cifar100_classify.yml"
    with pytest.raises(ValueError, match="Unknown transform recipe") as exc:
        resolve_recipe_version("cifar100_classify", "99")
    assert "cifar100_classify@1" in str(exc.value)
    assert "imagenet_classify@1" in str(exc.value)


def test_load_imagenet_recipe_respects_image_size():
    pair = load_transform_recipe("imagenet_classify", image_size=96)
    image = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8))
    train_t = pair.train(image)
    val_t = pair.val(image)
    assert isinstance(train_t, torch.Tensor)
    assert train_t.shape == (3, 96, 96)
    assert val_t.shape == (3, 96, 96)


def test_load_cifar_recipe():
    pair = load_transform_recipe("configs/transforms/cifar100_classify.yml", image_size=64)
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    assert pair.train(image).shape == (3, 64, 64)


def test_unknown_transform_name_raises():
    with pytest.raises(ValueError, match="Unknown albumentations transform"):
        build_compose_from_steps([{"NotARealTransform": {}}])


def test_transform_step_validation_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="single-key"):
        build_compose_from_steps([{"A": {}, "B": {}}])
    with pytest.raises(ValueError, match="params must be a mapping"):
        build_compose_from_steps([{"HorizontalFlip": [0.5]}])

    bad = tmp_path / "bad.yml"
    bad.write_text("train: []\n")
    with pytest.raises(ValueError, match="must define 'train' and 'val'"):
        load_transform_recipe(bad)
    bad.write_text("- just a list\n")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_transform_recipe(bad)


def test_train_configs_reference_recipes(seeded_catalog: dict[str, str]):
    cifar = load_train_config("configs/train/resnet50_cifar100.yml")
    assert cifar.data.transforms.name == "cifar100_classify"
    assert cifar.data.transforms.version == "1"
    assert Path(cifar.data.transforms.recipe).name == "cifar100_classify.yml"
    tiny = load_train_config("configs/train/efficientnet_b0_tiny_imagenet.yml")
    assert tiny.data.transforms.name == "imagenet_classify"
    assert tiny.data.transforms.version == "1"
    assert Path(tiny.data.transforms.recipe).name == "imagenet_classify.yml"
    assert seeded_catalog["cifar100"]
    assert seeded_catalog["tiny_imagenet"]


def test_transforms_string_form_rejected(catalog_db: Path, tmp_path: Path):
    from tests.models.conftest import register_catalog_dataset

    dataset_id = register_catalog_dataset(
        slug="cifar_transforms",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )
    path = tmp_path / "cfg.yml"
    path.write_text(
        f"""
model:
  architecture: resnet
  variant: resnet18
data:
  train_dataset: {{dataset_id: {dataset_id}, split: train}}
  val_dataset: {{dataset_id: {dataset_id}, split: test}}
  transforms: imagenet_classify
"""
    )
    with pytest.raises(ValueError, match="data.transforms must be a mapping"):
        load_train_config(path)


def test_transforms_recipe_key_rejected(catalog_db: Path, tmp_path: Path):
    from tests.models.conftest import register_catalog_dataset

    dataset_id = register_catalog_dataset(
        slug="cifar_recipe_key",
        format="cifar100",
        root=tmp_path / "cifar",
        num_classes=100,
    )
    path = tmp_path / "cfg.yml"
    path.write_text(
        f"""
model:
  architecture: resnet
  variant: resnet18
data:
  train_dataset: {{dataset_id: {dataset_id}, split: train}}
  val_dataset: {{dataset_id: {dataset_id}, split: test}}
  transforms:
    recipe: cifar100_classify
"""
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_train_config(path)


def test_custom_recipe_requires_published_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.models.conftest import publish_transform_recipe

    publish_transform_recipe(
        tmp_path,
        monkeypatch,
        {
            "name": "custom_eval",
            "version": "2",
            "train": [{"ToTensorV2": {}}],
            "val": [{"ToTensorV2": {}}],
        },
    )
    path = resolve_recipe_version("custom_eval", "2")
    assert path.exists()
    with pytest.raises(ValueError, match="Unknown transform recipe custom_eval@1"):
        resolve_recipe_version("custom_eval", "1")
