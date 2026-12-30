"""Image-folder datasets, transform edge cases, and trainer helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from PIL import Image

from models.data.dataloaders import build_dataloaders
from models.data.datasets import (
    build_dataset,
    cap_classification_dataset,
    infer_num_classes,
)
from models.data.transforms import load_transform_recipe
from models.training.classifier_trainer import build_optimizer, resolve_device, set_seed
from models.training.config import load_train_config
from tests.models.conftest import TinyClassifier, publish_transform_recipe


def test_image_folder_and_infer_num_classes(tmp_path: Path):
    for cls in ("a", "b"):
        d = tmp_path / cls
        d.mkdir()
        Image.new("RGB", (16, 16), color="red").save(d / "0.jpg")
    ds = build_dataset("image_folder", "train", root=str(tmp_path), transform=None)
    assert infer_num_classes(ds) == 2
    image, label = ds[0]
    assert label in {0, 1}


def test_infer_num_classes_fallbacks():
    class OnlyIdx:
        class_to_idx = {"a": 0, "b": 1}

    assert infer_num_classes(OnlyIdx()) == 2

    class OnlyTargets:
        targets = [0, 2, 1]

    assert infer_num_classes(OnlyTargets()) == 3

    class Empty:
        pass

    with pytest.raises(ValueError, match="Could not infer"):
        infer_num_classes(Empty())


def test_albumentations_accepts_grayscale_numpy():
    pair = load_transform_recipe("imagenet_classify@1", image_size=32)
    gray = np.zeros((40, 40), dtype=np.uint8)
    out = pair.val(gray)
    assert tuple(out.shape) == (3, 32, 32)


def test_transform_recipe_rejects_bad_steps(tmp_path: Path):
    bad = tmp_path / "bad.yml"
    bad.write_text(
        yaml.dump(
            {"train": "not-a-list", "val": [{"Resize": {"height": 8, "width": 8}}]}
        )
    )
    with pytest.raises(ValueError, match="must be a list"):
        load_transform_recipe(bad, image_size=8)


def test_build_optimizer_sgd_and_resolve_device(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
):
    # Minimal valid classifier config reused for optimizer construction helpers.
    for cls in ("a", "b"):
        d = tmp_path / "data" / cls
        d.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(d / "0.jpg")
    publish_transform_recipe(
        tmp_path,
        monkeypatch,
        {
            "name": "folder_opt",
            "version": "1",
            "train": [
                {"Resize": {"height": 8, "width": 8}},
                {"Normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
                {"ToTensorV2": {}},
            ],
            "val": [
                {"Resize": {"height": 8, "width": 8}},
                {"Normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
                {"ToTensorV2": {}},
            ],
        },
    )
    from tests.models.conftest import register_catalog_dataset

    dataset_id = register_catalog_dataset(
        slug="folder_opt",
        format="image_folder",
        root=tmp_path / "data",
        num_classes=2,
    )
    cfg_path = tmp_path / "c.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"device": "cpu"},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "pretrained": False,
                },
                "data": {
                    "train_dataset": {
                        "dataset_id": dataset_id,
                    },
                    "val_dataset": {
                        "dataset_id": dataset_id,
                    },
                    "image_size": 8,
                    "transforms": {"name": "folder_opt", "version": "1"},
                },
                "train": {
                    "epochs": 1,
                    "optimizer": {"name": "sgd", "lr": 0.01, "momentum": 0.9},
                    "scheduler": {"name": "none"},
                    "mixed_precision": {"enabled": False},
                },
            }
        )
    )
    config = load_train_config(cfg_path)
    model = TinyClassifier(num_classes=2)
    opt = build_optimizer(model, config)
    assert opt.__class__.__name__ == "SGD"

    model.freeze()
    with pytest.raises(RuntimeError, match="No trainable parameters"):
        build_optimizer(model, config)

    with patch("torch.cuda.is_available", return_value=False):
        assert resolve_device("auto").type == "cpu"
    assert resolve_device("cpu").type == "cpu"
    set_seed(0, deterministic=True)


def test_cap_classification_dataset_is_seeded_and_bounded(tmp_path: Path) -> None:
    for cls in ("a", "b"):
        folder = tmp_path / cls
        folder.mkdir()
        for index in range(6):
            Image.new("RGB", (16, 16), color="blue").save(folder / f"{index}.jpg")
    dataset = build_dataset("image_folder", "train", root=str(tmp_path), transform=None)
    capped_a = cap_classification_dataset(dataset, 4, seed=7)
    capped_b = cap_classification_dataset(dataset, 4, seed=7)
    capped_c = cap_classification_dataset(dataset, 4, seed=8)
    assert len(capped_a) == 4
    assert list(capped_a.indices) == list(capped_b.indices)
    assert list(capped_a.indices) != list(capped_c.indices)
    assert cap_classification_dataset(dataset, None) is dataset
    with pytest.raises(ValueError, match="max_samples"):
        cap_classification_dataset(dataset, 0, seed=1)


def test_build_dataloaders_honours_max_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_root = tmp_path / "train"
    val_root = tmp_path / "val"
    for root in (train_root, val_root):
        for cls in ("cat", "dog"):
            folder = root / cls
            folder.mkdir(parents=True)
            for index in range(5):
                Image.new("RGB", (16, 16), color="green").save(folder / f"{index}.jpg")
    recipe = publish_transform_recipe(
        tmp_path,
        monkeypatch,
        {
            "name": "cap_recipe",
            "version": "1",
            "image_size": 32,
            "train": [
                {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                {"ToTensorV2": {}},
            ],
            "val": [
                {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                {"ToTensorV2": {}},
            ],
        },
    )
    loaders = build_dataloaders(
        train_spec={"name": "image_folder", "root": str(train_root), "split": "train"},
        val_spec={"name": "image_folder", "root": str(val_root), "split": "val"},
        batch_size=2,
        num_workers=0,
        image_size=32,
        transforms_recipe=str(recipe),
        max_samples=3,
    )
    assert len(loaders.train.dataset) == 3
    assert len(loaders.val.dataset) == 3


def test_classification_sample_paths_follow_subsets_and_wrappers(tmp_path: Path):
    import torch
    from torch.utils.data import TensorDataset

    from models.data.datasets import build_dataset, classification_sample_paths

    for class_name in ("a", "b"):
        folder = tmp_path / "imgs" / class_name
        folder.mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (4, 4)).save(folder / f"{i}.png")

    folder_ds = build_dataset("image_folder", "val", root=str(tmp_path / "imgs"))
    paths = classification_sample_paths(folder_ds)
    assert paths is not None and len(paths) == 8
    assert paths[0] == tmp_path / "imgs" / "a" / "0.png"

    subset = build_dataset("image_folder", "train_fit", root=str(tmp_path / "imgs"))
    sub_paths = classification_sample_paths(subset)
    assert sub_paths == [paths[i] for i in subset.indices]

    class Wrapper:
        def __init__(self, inner):
            self.dataset = inner

    assert classification_sample_paths(Wrapper(folder_ds)) == paths
    assert classification_sample_paths(TensorDataset(torch.zeros(2))) is None
