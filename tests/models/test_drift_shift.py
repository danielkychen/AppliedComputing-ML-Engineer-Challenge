"""Tests for current.shift parsing and image corruptions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from models.validation.drift_config import load_drift_config
from models.validation.drift_shift import (
    SHIFT_CORRUPTIONS,
    DriftShiftConfig,
    ShiftedEvalDataset,
    apply_corruption,
    build_drift_eval_loader,
)
from tests.models.conftest import register_folder_dataset


def _write_eval_yaml(
    path: Path,
    *,
    dataset_id: str,
    output_dir: Path,
    shift: dict | None = None,
    extra_shift_key: bool = False,
) -> Path:
    current: dict = {
        "eval": {
            "dataset": {"dataset_id": dataset_id, "split": "val"},
            "transforms": {"name": "imagenet_classify", "version": "1"},
            "num_workers": 0,
            "batch_size": 2,
        }
    }
    if shift is not None:
        payload_shift = dict(shift)
        if extra_shift_key:
            payload_shift["mystery"] = 1
        current["shift"] = payload_shift
    path.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "shift", "output_dir": str(output_dir)},
                "embedding_model": {
                    "architecture": "efficientnet",
                    "variant": "efficientnet_b0",
                    "pretrained": True,
                },
                "current": current,
            }
        )
    )
    return path


def _solid_image(value: int = 128, size: int = 32) -> Image.Image:
    array = np.full((size, size, 3), value, dtype=np.uint8)
    array[8:24, 8:24] = min(255, value + 40)
    return Image.fromarray(array)


def _textured_image(size: int = 32) -> Image.Image:
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(array)


def test_shift_block_parsed_strictly(tmp_path: Path, catalog_db: Path) -> None:
    root = tmp_path / "imgs"
    (root / "c0").mkdir(parents=True)
    dataset_id = register_folder_dataset(root, "drift_shift_folder")
    cfg_path = _write_eval_yaml(
        tmp_path / "ok.yml",
        dataset_id=dataset_id,
        output_dir=tmp_path / "o",
        shift={"corruption": "gaussian_blur", "severity": 3, "seed": 7},
    )
    cfg = load_drift_config(cfg_path)
    assert cfg.current.shift is not None
    assert cfg.current.shift.corruption == "gaussian_blur"
    assert cfg.current.shift.severity == 3
    assert cfg.current.shift.seed == 7


def test_shift_unknown_key_fails(tmp_path: Path, catalog_db: Path) -> None:
    root = tmp_path / "imgs"
    (root / "c0").mkdir(parents=True)
    dataset_id = register_folder_dataset(root, "drift_shift_unknown")
    cfg_path = _write_eval_yaml(
        tmp_path / "bad.yml",
        dataset_id=dataset_id,
        output_dir=tmp_path / "o",
        shift={"corruption": "jpeg", "severity": 2},
        extra_shift_key=True,
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        load_drift_config(cfg_path)


def test_shift_rejects_invalid_severity_and_corruption(
    tmp_path: Path, catalog_db: Path
) -> None:
    root = tmp_path / "imgs"
    (root / "c0").mkdir(parents=True)
    dataset_id = register_folder_dataset(root, "drift_shift_invalid")
    bad_sev = _write_eval_yaml(
        tmp_path / "sev.yml",
        dataset_id=dataset_id,
        output_dir=tmp_path / "o",
        shift={"corruption": "brightness", "severity": 9},
    )
    with pytest.raises(ValueError, match="severity"):
        load_drift_config(bad_sev)
    bad_name = _write_eval_yaml(
        tmp_path / "name.yml",
        dataset_id=dataset_id,
        output_dir=tmp_path / "o2",
        shift={"corruption": "fog", "severity": 1},
    )
    with pytest.raises(ValueError, match="corruption"):
        load_drift_config(bad_name)


def test_shift_requires_eval(tmp_path: Path) -> None:
    path = tmp_path / "noshift_eval.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "x", "output_dir": str(tmp_path / "o")},
                "current": {
                    "embeddings_path": str(tmp_path / "e.npy"),
                    "shift": {"corruption": "jpeg", "severity": 1},
                },
            }
        )
    )
    with pytest.raises(ValueError, match="requires current.eval"):
        load_drift_config(path)


@pytest.mark.parametrize("corruption", sorted(SHIFT_CORRUPTIONS))
def test_corruption_changes_pixels_and_is_seeded(corruption: str) -> None:
    image = _textured_image()
    rng_a = np.random.default_rng(11)
    rng_b = np.random.default_rng(11)
    out_a = apply_corruption(image, corruption=corruption, severity=3, rng=rng_a)
    out_b = apply_corruption(image, corruption=corruption, severity=3, rng=rng_b)
    original = np.asarray(image)
    assert out_a.shape == original.shape
    assert out_a.dtype == np.uint8
    assert not np.array_equal(out_a, original)
    np.testing.assert_array_equal(out_a, out_b)


def test_higher_severity_increases_brightness_shift() -> None:
    image = _solid_image(80)
    mild = apply_corruption(image, corruption="brightness", severity=1)
    strong = apply_corruption(image, corruption="brightness", severity=5)
    assert float(strong.mean()) > float(mild.mean()) > float(np.asarray(image).mean())


def test_shifted_eval_loader_differs_from_clean(
    tmp_path: Path, catalog_db: Path
) -> None:
    root = tmp_path / "imgs"
    class_dir = root / "c0"
    class_dir.mkdir(parents=True)
    for i in range(4):
        _solid_image(90 + i * 10).save(class_dir / f"{i}.png")
    dataset_id = register_folder_dataset(root, "drift_shift_loader")
    cfg = load_drift_config(
        _write_eval_yaml(
            tmp_path / "loader.yml",
            dataset_id=dataset_id,
            output_dir=tmp_path / "o",
            shift={"corruption": "gaussian_noise", "severity": 5, "seed": 0},
        )
    )
    assert cfg.current.eval is not None
    cfg.current.eval.num_workers = 0
    clean = build_drift_eval_loader(cfg.current.eval)
    shifted = build_drift_eval_loader(cfg.current.eval, shift=cfg.current.shift)
    clean_batch, _ = next(iter(clean))
    shifted_batch, _ = next(iter(shifted))
    assert clean_batch.shape == shifted_batch.shape
    assert not np.allclose(clean_batch.numpy(), shifted_batch.numpy())
    assert isinstance(shifted.dataset, ShiftedEvalDataset)
    assert cfg.current.shift == DriftShiftConfig(
        corruption="gaussian_noise", severity=5, seed=0
    )


def test_apply_corruption_rejects_unknown_and_bad_severity() -> None:
    image = _solid_image()
    with pytest.raises(ValueError, match="Unknown corruption"):
        apply_corruption(image, corruption="fog", severity=1)
    with pytest.raises(ValueError, match="severity"):
        apply_corruption(image, corruption="jpeg", severity=0)


def test_apply_corruption_accepts_chw_float_and_grayscale() -> None:
    chw = np.full((3, 8, 8), 0.5, dtype=np.float32)
    gray = np.full((8, 8), 40, dtype=np.uint8)
    chw_out = apply_corruption(chw, corruption="brightness", severity=1)
    gray_out = apply_corruption(gray, corruption="brightness", severity=1)
    assert chw_out.shape == (8, 8, 3)
    assert gray_out.shape == (8, 8, 3)
    with pytest.raises(ValueError, match="RGB"):
        apply_corruption(
            np.zeros((8, 8, 4), dtype=np.uint8), corruption="jpeg", severity=1
        )
