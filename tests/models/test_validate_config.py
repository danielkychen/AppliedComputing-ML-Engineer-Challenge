"""Tests for validate YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.validation.config import (
    ClassifyValidateConfig,
    ValidateModelConfig,
    _has_pinned_model_identity,
    apply_model_uri_override,
    load_validate_config,
)
from tests.models.conftest import register_folder_dataset


def _write_image_folder(root: Path) -> Path:
    for cls in ("a", "b"):
        d = root / cls
        d.mkdir(parents=True)
        # Minimal valid PNG via torchvision-friendly path: write raw then use PIL
        from PIL import Image

        Image.new("RGB", (32, 32), color=(128, 64, 32)).save(d / "0.png")
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(d / "1.png")
    return root


def test_load_classify_validate_config(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_folder")
    cfg_path = tmp_path / "validate.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "val_test",
                    "output_dir": str(tmp_path / "out"),
                },
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                },
                "artifacts": ["pytorch"],
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "image_size": 64,
                    "batch_size": 2,
                    "max_batches": 1,
                },
                "gates": {"min_top1": 0.0},
                "promote_production_ready": False,
            }
        )
    )
    config = load_validate_config(cfg_path)
    assert isinstance(config, ClassifyValidateConfig)
    assert config.model.mlflow_model_name == "demo"
    assert config.artifacts[0] == "pytorch"
    assert config.gates.min_top1 == 0.0
    assert config.promote_production_ready is False


def test_promote_requires_pinned_model_identity(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_promote")
    cfg_path = tmp_path / "unpinned.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
                "promote_production_ready": True,
            }
        )
    )
    with pytest.raises(ValueError, match="pinned model identity"):
        load_validate_config(cfg_path)


def test_load_requires_mlflow_identity(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_identity")
    cfg_path = tmp_path / "bad.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                },
                "eval": {"dataset": {"dataset_id": dataset_id, "split": "val"}},
            }
        )
    )
    with pytest.raises(ValueError, match="mlflow_model"):
        load_validate_config(cfg_path)


def test_load_validate_config_accepts_cli_model_uri(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_cli_uri")
    cfg_path = tmp_path / "uri.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
                "promote_production_ready": False,
            }
        )
    )
    loaded = load_validate_config(cfg_path, model_uri="models:/x/1")
    assert loaded.model.mlflow_model_uri == "models:/x/1"


def test_apply_model_uri_override(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "val_override")
    cfg_path = tmp_path / "validate.yml"
    cfg_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "v", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_name": "demo",
                    "mlflow_model_version": "1",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                },
            }
        )
    )
    config = load_validate_config(cfg_path)
    overridden = apply_model_uri_override(config, "models:/demo/1")
    assert overridden.model.mlflow_model_uri == "models:/demo/1"
    assert overridden.model.mlflow_model_name is None


def test_validate_identity_helpers(tmp_path: Path, catalog_db: Path) -> None:
    assert _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="catalog:demo/production_ready",
        )
    )
    assert not _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="not-a-uri",
        )
    )
    assert _has_pinned_model_identity(
        ValidateModelConfig(
            architecture="resnet",
            variant="resnet18",
            mlflow_model_uri="models:/demo/challenger",
        )
    )

    from PIL import Image

    data_root = tmp_path / "images"
    (data_root / "a").mkdir(parents=True)
    Image.new("RGB", (16, 16), color=(1, 2, 3)).save(data_root / "a" / "0.png")
    from tests.models.conftest import register_folder_dataset

    dataset_id = register_folder_dataset(data_root, "review_folder")
    cfg = tmp_path / "val.yml"
    cfg.write_text(
        "experiment: {name: v, output_dir: " + str(tmp_path / "o") + "}\n"
        "model:\n"
        "  architecture: efficientnet\n"
        "  variant: efficientnet_b0\n"
        "  num_classes: 2\n"
        "  mlflow_model_uri: catalog:demo/production_ready\n"
        "eval:\n"
        "  dataset:\n"
        f"    dataset_id: {dataset_id}\n"
        "    split: val\n"
        "  transforms:\n"
        "    name: imagenet_classify\n"
        "    version: '1'\n"
        "promote_production_ready: true\n"
    )
    loaded = load_validate_config(cfg)
    assert isinstance(loaded, ClassifyValidateConfig)


def test_num_workers_zero_preserved_in_validate(tmp_path: Path, catalog_db: Path):
    data_root = _write_image_folder(tmp_path / "images")
    dataset_id = register_folder_dataset(data_root, "workers_folder")
    val_path = tmp_path / "val.yml"
    val_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "v", "output_dir": str(tmp_path / "vo")},
                "model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "num_classes": 2,
                    "mlflow_model_uri": "models:/x/1",
                },
                "eval": {
                    "dataset": {"dataset_id": dataset_id, "split": "val"},
                    "transforms": {"name": "imagenet_classify", "version": "1"},
                    "num_workers": 0,
                },
            }
        )
    )
    assert load_validate_config(val_path).eval.num_workers == 0
