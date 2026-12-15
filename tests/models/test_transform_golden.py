"""Golden locks for released transform recipes.

A released recipe cannot change behavior without a version bump. These tests
apply each current recipe to a fixed image and compare the val tensor against
stored hashes. Editing steps while keeping ``version: "1"`` fails here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from models.data.transforms import load_transform_recipe, resolve_recipe_version
from tests.models.conftest import publish_transform_recipe

# Val pipelines are deterministic. Hashes are SHA-256 of the CHW float32 bytes
# after applying the shipped recipe at image_size=224.
GOLDEN_VAL_HASHES = {
    ("cifar100_classify", "1"): (
        "4db718252ba79a29638d149cecacb8f73144d24beffc0abde764d83ad576bf9b"
    ),
    ("imagenet_classify", "1"): (
        "c1d5ea8db15d17a957ed2088b42db9999ad91f0e52c9ae3584456f815dac3554"
    ),
}


def _fixed_image() -> Image.Image:
    """Return a deterministic 32x32 RGB image."""
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    return Image.fromarray(pixels, mode="RGB")


def _tensor_hash(tensor) -> str:
    """Hash a CHW tensor's contiguous float32 bytes."""
    array = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    return hashlib.sha256(array.tobytes()).hexdigest()


@pytest.mark.parametrize(
    ("name", "version"),
    [("cifar100_classify", "1"), ("imagenet_classify", "1")],
)
def test_released_recipe_val_tensor_matches_golden(name: str, version: str):
    pair = load_transform_recipe(resolve_recipe_version(name, version), image_size=224)
    tensor = pair.val(_fixed_image())
    assert tuple(tensor.shape) == (3, 224, 224)
    assert _tensor_hash(tensor) == GOLDEN_VAL_HASHES[(name, version)]


def test_changed_steps_without_version_bump_miss_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = resolve_recipe_version("cifar100_classify", "1")
    raw = yaml.safe_load(source.read_text())
    raw["val"][-2] = {
        "Normalize": {
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }
    }
    publish_transform_recipe(tmp_path, monkeypatch, raw, filename="cifar_mutated.yml")
    with pytest.raises(ValueError, match="Duplicate transform recipe"):
        resolve_recipe_version("cifar100_classify", "1")

    pair = load_transform_recipe(source, image_size=224)
    mutated = load_transform_recipe(
        tmp_path / "transforms" / "cifar_mutated.yml",
        image_size=224,
    )
    assert _tensor_hash(pair.val(_fixed_image())) == GOLDEN_VAL_HASHES[
        ("cifar100_classify", "1")
    ]
    assert _tensor_hash(mutated.val(_fixed_image())) != GOLDEN_VAL_HASHES[
        ("cifar100_classify", "1")
    ]
