"""Project-defined Albumentations transforms and the custom-name registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import albumentations as A
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# Severity helpers follow the AugMix paper / reference implementation.
_MAX_LEVEL = 10


def _sample_level(rng: Any, severity: int) -> float:
    """Sample a per-op magnitude in ``[0.1, severity]``."""
    return float(rng.uniform(0.1, float(severity)))


def _int_parameter(level: float, maxval: float) -> int:
    """Map a sampled level onto an integer magnitude."""
    return int(level * maxval / _MAX_LEVEL)


def _float_parameter(level: float, maxval: float) -> float:
    """Map a sampled level onto a float magnitude."""
    return float(level) * maxval / _MAX_LEVEL


def _autocontrast(image: Image.Image, _level: float, _rng: Any) -> Image.Image:
    return ImageOps.autocontrast(image)


def _equalize(image: Image.Image, _level: float, _rng: Any) -> Image.Image:
    return ImageOps.equalize(image)


def _posterize(image: Image.Image, level: float, rng: Any) -> Image.Image:
    bits = 4 - _int_parameter(_sample_level(rng, int(level)), 4)
    bits = min(8, max(1, bits))
    return ImageOps.posterize(image, bits)


def _rotate(image: Image.Image, level: float, rng: Any) -> Image.Image:
    degrees = _int_parameter(_sample_level(rng, int(level)), 30)
    if rng.random() > 0.5:
        degrees = -degrees
    return image.rotate(degrees, resample=Image.BILINEAR)


def _solarize(image: Image.Image, level: float, rng: Any) -> Image.Image:
    threshold = 256 - _int_parameter(_sample_level(rng, int(level)), 256)
    threshold = min(255, max(0, threshold))
    return ImageOps.solarize(image, threshold)


def _shear_x(image: Image.Image, level: float, rng: Any) -> Image.Image:
    coeff = _float_parameter(_sample_level(rng, int(level)), 0.3)
    if rng.random() > 0.5:
        coeff = -coeff
    return image.transform(
        image.size,
        Image.AFFINE,
        (1, coeff, 0, 0, 1, 0),
        resample=Image.BILINEAR,
    )


def _shear_y(image: Image.Image, level: float, rng: Any) -> Image.Image:
    coeff = _float_parameter(_sample_level(rng, int(level)), 0.3)
    if rng.random() > 0.5:
        coeff = -coeff
    return image.transform(
        image.size,
        Image.AFFINE,
        (1, 0, 0, coeff, 1, 0),
        resample=Image.BILINEAR,
    )


def _translate_x(image: Image.Image, level: float, rng: Any) -> Image.Image:
    pixels = _int_parameter(_sample_level(rng, int(level)), image.size[0] / 3)
    if rng.random() > 0.5:
        pixels = -pixels
    return image.transform(
        image.size,
        Image.AFFINE,
        (1, 0, pixels, 0, 1, 0),
        resample=Image.BILINEAR,
    )


def _translate_y(image: Image.Image, level: float, rng: Any) -> Image.Image:
    pixels = _int_parameter(_sample_level(rng, int(level)), image.size[1] / 3)
    if rng.random() > 0.5:
        pixels = -pixels
    return image.transform(
        image.size,
        Image.AFFINE,
        (1, 0, 0, 0, 1, pixels),
        resample=Image.BILINEAR,
    )


def _enhance(
    image: Image.Image,
    level: float,
    rng: Any,
    enhancer: Callable[[Image.Image], ImageEnhance.Color],
) -> Image.Image:
    factor = _float_parameter(_sample_level(rng, int(level)), 1.8) + 0.1
    return enhancer(image).enhance(factor)


def _color(image: Image.Image, level: float, rng: Any) -> Image.Image:
    return _enhance(image, level, rng, ImageEnhance.Color)


def _contrast(image: Image.Image, level: float, rng: Any) -> Image.Image:
    return _enhance(image, level, rng, ImageEnhance.Contrast)


def _brightness(image: Image.Image, level: float, rng: Any) -> Image.Image:
    return _enhance(image, level, rng, ImageEnhance.Brightness)


def _sharpness(image: Image.Image, level: float, rng: Any) -> Image.Image:
    return _enhance(image, level, rng, ImageEnhance.Sharpness)


_AUGMIX_OPS: dict[str, Callable[[Image.Image, float, Any], Image.Image]] = {
    "autocontrast": _autocontrast,
    "equalize": _equalize,
    "posterize": _posterize,
    "rotate": _rotate,
    "solarize": _solarize,
    "shear_x": _shear_x,
    "shear_y": _shear_y,
    "translate_x": _translate_x,
    "translate_y": _translate_y,
    "color": _color,
    "contrast": _contrast,
    "brightness": _brightness,
    "sharpness": _sharpness,
}
_AUGMIX_OP_NAMES: tuple[str, ...] = tuple(_AUGMIX_OPS)


def _as_uint8_hwc(image: np.ndarray) -> np.ndarray:
    """Return a contiguous HWC uint8 view of ``image``."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.require(array, requirements=["C_CONTIGUOUS"])


def _apply_chain(
    image: Image.Image,
    chain: list[str],
    severity: int,
    rng: Any,
) -> Image.Image:
    """Apply one randomly ordered AugMix operator chain."""
    augmented = image
    for op_name in chain:
        augmented = _AUGMIX_OPS[op_name](augmented, float(severity), rng)
    return augmented


class AugMix(A.ImageOnlyTransform):
    """Mix the input with randomly chained augmentation paths (AugMix).

    Albumentations does not ship AugMix. This implementation follows
    Hendrycks et al., 2020: ``width`` chains of stochastic depth are mixed
    with Dirichlet weights, then blended with the original image using a
    Beta(``alpha``, ``alpha``) coefficient. The transform expects HWC
    ``uint8`` images and should run before Normalize.

    Args:
        severity: Base operator strength in ``[1, 10]``. Defaults to 3.
        width: Number of augmentation chains. Defaults to 3.
        depth: Chain length. ``-1`` samples a length in ``{1, 2, 3}``.
        alpha: Dirichlet / Beta concentration. Defaults to 1.0.
        p: Probability of applying the transform. Defaults to 1.0.
    """

    def __init__(
        self,
        severity: int = 3,
        width: int = 3,
        depth: int = -1,
        alpha: float = 1.0,
        p: float = 1.0,
    ):
        """Store AugMix hyperparameters after validating their ranges.

        Args:
            severity: Base operator strength in ``[1, 10]``.
            width: Number of augmentation chains.
            depth: Chain length, or ``-1`` to sample ``{1, 2, 3}``.
            alpha: Dirichlet / Beta concentration.
            p: Apply probability.
        """
        if severity < 1:
            raise ValueError(f"AugMix severity must be >= 1, got {severity}")
        if width < 1:
            raise ValueError(f"AugMix width must be >= 1, got {width}")
        if depth != -1 and depth < 1:
            raise ValueError(f"AugMix depth must be -1 or >= 1, got {depth}")
        if alpha <= 0:
            raise ValueError(f"AugMix alpha must be > 0, got {alpha}")
        super().__init__(p=p)
        self.severity = int(severity)
        self.width = int(width)
        self.depth = int(depth)
        self.alpha = float(alpha)

    def get_params(self) -> dict[str, Any]:
        """Sample chain operators, mixture weights, and the blend coefficient.

        Returns:
            Mapping of sampled AugMix parameters for :meth:`apply`.
        """
        chains: list[list[str]] = []
        for _ in range(self.width):
            chain_depth = (
                self.depth if self.depth > 0 else int(self.py_random.randint(1, 3))
            )
            chain = [
                str(self.py_random.choice(_AUGMIX_OP_NAMES)) for _ in range(chain_depth)
            ]
            chains.append(chain)
        weights = self.random_generator.dirichlet([self.alpha] * self.width)
        mix = float(self.random_generator.beta(self.alpha, self.alpha))
        return {
            "chains": chains,
            "mix_weights": np.asarray(weights, dtype=np.float32),
            "mix_coeff": mix,
        }

    def apply(
        self,
        img: np.ndarray,
        chains: list[list[str]] | None = None,
        mix_weights: np.ndarray | None = None,
        mix_coeff: float = 0.0,
        **params: Any,
    ) -> np.ndarray:
        """Apply AugMix to an HWC image.

        Args:
            img: Input image, typically ``uint8`` HWC.
            chains: Sampled operator names for each mixture chain.
            mix_weights: Dirichlet weights aligned with ``chains``.
            mix_coeff: Beta blend between the original image and the mixture.
            **params: Unused Albumentations parameters.

        Returns:
            Mixed image with the same shape and ``uint8`` dtype as the input
            after clipping to ``[0, 255]``.
        """
        del params
        source = _as_uint8_hwc(img)
        if not chains or mix_weights is None:
            return source

        original = Image.fromarray(source, mode="RGB")
        original_f = source.astype(np.float32)
        mixed = np.zeros_like(original_f)
        for weight, chain in zip(mix_weights, chains, strict=True):
            chained = _apply_chain(
                original.copy(), chain, self.severity, self.py_random
            )
            mixed += float(weight) * np.asarray(chained, dtype=np.float32)

        blended = (1.0 - float(mix_coeff)) * original_f + float(mix_coeff) * mixed
        return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


CUSTOM_TRANSFORMS: dict[str, type] = {
    "AugMix": AugMix,
}
