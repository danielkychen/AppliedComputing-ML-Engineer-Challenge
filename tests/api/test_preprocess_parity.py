"""Preprocessing parity with classifier eval recipes and YOLO letterbox."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from api.services.inference_service import preprocess_image
from models.data.transforms import load_transform_recipe, resolve_recipe_path
from tests.api.bundle_fixtures import fixed_rgb_image

_CLASSIFIER_RECIPES = ("imagenet_classify@1", "cifar100_classify@1")
_IMAGE_SIZE = 224


def _recipe_bundle(recipe_id: str) -> SimpleNamespace:
    """Build serving metadata from a classifier eval recipe."""
    payload = yaml.safe_load(resolve_recipe_path(recipe_id).read_text())
    normalize = payload["normalize"]
    return SimpleNamespace(
        metadata={
            "resize": {
                "mode": "resize",
                "height": _IMAGE_SIZE,
                "width": _IMAGE_SIZE,
            },
            "normalize": {
                "mean": [float(v) for v in normalize["mean"]],
                "std": [float(v) for v in normalize["std"]],
                "max_pixel_value": 255.0,
            },
        }
    )


def _yolo_bundle(*, image_size: int = 64) -> SimpleNamespace:
    """Build letterbox serving metadata for a detector."""
    return SimpleNamespace(
        metadata={
            "resize": {
                "mode": "letterbox",
                "height": image_size,
                "width": image_size,
                "fill": 114,
            },
            "normalize": {
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "max_pixel_value": 255.0,
            },
        }
    )


@pytest.mark.parametrize("recipe_id", _CLASSIFIER_RECIPES)
@pytest.mark.parametrize(
    ("size", "seed"),
    [((480, 640), 11), ((32, 40), 13)],
)
def test_classifier_preprocess_matches_eval_recipe(
    recipe_id: str,
    size: tuple[int, int],
    seed: int,
) -> None:
    image = fixed_rgb_image(size=size, seed=seed)
    prepared = preprocess_image(_recipe_bundle(recipe_id), image)
    expected = load_transform_recipe(recipe_id, image_size=_IMAGE_SIZE).val(image)
    expected_nchw = np.expand_dims(np.asarray(expected, dtype=np.float32), axis=0)
    np.testing.assert_allclose(prepared.tensor, expected_nchw, atol=1e-3, rtol=0.0)
    assert prepared.letterbox is None


def test_yolo_letterbox_matches_ultralytics_on_non_square_image() -> None:
    pytest.importorskip("ultralytics")
    from ultralytics.data.augment import LetterBox

    image_size = 64
    image = fixed_rgb_image(size=(80, 50), seed=17)
    prepared = preprocess_image(_yolo_bundle(image_size=image_size), image)
    rgb = np.asarray(image.convert("RGB"))
    letterbox = LetterBox(
        new_shape=(image_size, image_size),
        auto=False,
        scale_fill=False,
        scaleup=True,
        center=True,
        padding_value=114,
    )
    params = letterbox.get_params({"img": rgb})
    expected = letterbox(image=rgb)
    canvas = prepared.tensor[0].transpose(1, 2, 0) * 255.0
    np.testing.assert_allclose(canvas, expected.astype(np.float32), atol=1e-3, rtol=0.0)
    assert prepared.letterbox is not None
    assert prepared.letterbox.pad_x == int(params["left"])
    assert prepared.letterbox.pad_y == int(params["top"])
    assert prepared.letterbox.input_width == image_size
    assert prepared.letterbox.input_height == image_size
    assert prepared.letterbox.orig_width == 50
    assert prepared.letterbox.orig_height == 80
