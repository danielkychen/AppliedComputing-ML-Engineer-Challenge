"""Preprocessing parity with classifier eval recipes and YOLO letterbox."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from api.services.inference_service import (
    _map_letterbox_to_original,
    preprocess_image,
)
from models.data.transforms import load_transform_recipe, resolve_recipe_path
from tests.api.bundle_fixtures import fixed_rgb_image

_CLASSIFIER_RECIPES = ("imagenet_classify@1", "cifar100_classify@1")
_IMAGE_SIZE = 224


def _recipe_bundle(recipe_id: str) -> SimpleNamespace:
    """Build serving metadata from a classifier eval recipe."""
    payload = yaml.safe_load(resolve_recipe_path(recipe_id).read_text())
    normalize = payload["normalize"]
    return SimpleNamespace(
        preprocessing={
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
        preprocessing={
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
    assert prepared.letterbox.gain_x == pytest.approx(int(params["new_unpad"][0]) / 50)
    assert prepared.letterbox.gain_y == pytest.approx(int(params["new_unpad"][1]) / 80)


def test_yolo_letterbox_scales_up_small_images_like_inference() -> None:
    """Serving matches Ultralytics inference LetterBox, which scales images up."""
    pytest.importorskip("ultralytics")
    from ultralytics.data.augment import LetterBox

    image_size = 64
    image = fixed_rgb_image(size=(24, 20), seed=19)
    prepared = preprocess_image(_yolo_bundle(image_size=image_size), image)
    rgb = np.asarray(image.convert("RGB"))
    expected = LetterBox(
        new_shape=(image_size, image_size),
        auto=False,
        scale_fill=False,
        scaleup=True,
        center=True,
        padding_value=114,
    )(image=rgb)
    canvas = prepared.tensor[0].transpose(1, 2, 0) * 255.0
    np.testing.assert_allclose(canvas, expected.astype(np.float32), atol=1e-3, rtol=0.0)
    # Both sides are below 64, so the long side fills the canvas.
    assert int(np.any(expected != 114, axis=2).sum()) > 24 * 20


def test_yolo_box_mapping_matches_ultralytics_rounded_gains() -> None:
    """Mapped boxes use the rounded LetterBox gains, not the raw scale."""
    pytest.importorskip("ultralytics")
    from ultralytics.utils.ops import scale_boxes

    image = fixed_rgb_image(size=(212, 358), seed=23)
    prepared = preprocess_image(_yolo_bundle(image_size=320), image)
    assert prepared.letterbox is not None
    info = prepared.letterbox
    box = np.array(
        [
            info.pad_x + 3,
            info.pad_y + 3,
            info.input_width - info.pad_x - 3,
            info.input_height - info.pad_y - 3,
        ],
        dtype=np.float32,
    )
    mapped = _map_letterbox_to_original(box.copy(), info)
    expected = np.asarray(
        scale_boxes(
            (info.input_height, info.input_width),
            box.reshape(1, 4).copy(),
            (info.orig_height, info.orig_width),
        )
    ).reshape(-1)
    np.testing.assert_allclose(mapped, expected, atol=1e-4, rtol=0.0)
