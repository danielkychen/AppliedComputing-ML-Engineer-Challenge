"""Tests for the custom transform registry and AugMix."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from models.data.custom_transforms import CUSTOM_TRANSFORMS, AugMix
from models.data.transforms import build_compose_from_steps, load_transform_recipe


def test_custom_registry_resolves_augmix_and_rejects_unknown():
    assert "AugMix" in CUSTOM_TRANSFORMS
    compose = build_compose_from_steps([{"AugMix": {"p": 1.0}}, {"ToTensorV2": {}}])
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    tensor = compose(image=image)["image"]
    assert tuple(tensor.shape) == (3, 16, 16)
    with pytest.raises(ValueError, match="Unknown transform"):
        build_compose_from_steps([{"DefinitelyNotATransform": {}}])


def test_augmix_preserves_shape_and_uint8_range():
    image = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    transform = AugMix(severity=3, width=3, depth=-1, alpha=1.0, p=1.0)
    transform.set_random_seed(0)
    output = transform(image=image)["image"]
    assert output.shape == image.shape
    assert output.dtype == np.uint8
    assert int(output.min()) >= 0
    assert int(output.max()) <= 255


def test_augmix_rejects_invalid_constructor_args():
    with pytest.raises(ValueError, match="severity"):
        AugMix(severity=0)
    with pytest.raises(ValueError, match="width"):
        AugMix(width=0)
    with pytest.raises(ValueError, match="depth"):
        AugMix(depth=0)
    with pytest.raises(ValueError, match="alpha"):
        AugMix(alpha=0.0)


@pytest.mark.parametrize(
    "recipe",
    ["imagenet_classify@2", "cifar100_classify@2"],
)
def test_v2_recipes_emit_chw_float_tensors(recipe: str):
    pair = load_transform_recipe(recipe, image_size=224)
    image = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    train_t = pair.train(image)
    val_t = pair.val(image)
    assert isinstance(train_t, torch.Tensor)
    assert train_t.shape == (3, 224, 224)
    assert val_t.shape == (3, 224, 224)
    assert train_t.dtype == torch.float32
    assert val_t.dtype == torch.float32
