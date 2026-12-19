"""Covariate-shift corruptions for the drift current window."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

from models.data.datasets import build_dataset
from models.data.transforms import load_transform_recipe
from models.validation.config import ValidateEvalConfig

SHIFT_CORRUPTIONS = frozenset({"gaussian_blur", "brightness", "jpeg", "gaussian_noise"})
SHIFT_SEVERITIES = frozenset({1, 2, 3, 4, 5})

# Severity 1–5 schedules inspired by ImageNet-C.
_BLUR_SIGMA = (1.0, 2.0, 3.0, 4.0, 6.0)
_BRIGHTNESS_DELTA = (20.0, 40.0, 60.0, 80.0, 100.0)
_JPEG_QUALITY = (25, 18, 15, 10, 7)
_NOISE_STD = (0.08, 0.12, 0.18, 0.26, 0.38)


@dataclass(frozen=True)
class DriftShiftConfig:
    """Corruption applied to every image in the current drift window."""

    corruption: str
    severity: int
    seed: int = 0


def _as_uint8_hwc(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or array to an HWC uint8 RGB array."""
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.ndim == 3 and array.shape[0] in {1, 3} and array.shape[-1] != 3:
            array = np.transpose(array, (1, 2, 0))
        if array.dtype != np.uint8:
            peak = 1.0 if float(np.max(array)) <= 1.0 else 255.0
            array = np.clip(array * (255.0 / peak), 0, 255).astype(np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got shape {array.shape}")
    return array


def apply_corruption(
    image: Image.Image | np.ndarray,
    *,
    corruption: str,
    severity: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply one named corruption at ``severity`` 1–5.

    Args:
        image: PIL image or HWC/CHW array.
        corruption: ``gaussian_blur``, ``brightness``, ``jpeg``, or
            ``gaussian_noise``.
        severity: Integer in ``1..5``. Higher values are stronger.
        rng: Generator used by ``gaussian_noise``. Other corruptions ignore it.

    Returns:
        HWC uint8 RGB array after the corruption.
    """
    if corruption not in SHIFT_CORRUPTIONS:
        allowed = ", ".join(sorted(SHIFT_CORRUPTIONS))
        raise ValueError(f"Unknown corruption {corruption!r}. Allowed: {allowed}")
    if severity not in SHIFT_SEVERITIES:
        raise ValueError("severity must be an integer from 1 to 5")

    array = _as_uint8_hwc(image).astype(np.float32)
    index = severity - 1
    if corruption == "gaussian_blur":
        sigma = _BLUR_SIGMA[index]
        array = gaussian_filter(array, sigma=(sigma, sigma, 0.0))
    elif corruption == "brightness":
        array = array + _BRIGHTNESS_DELTA[index]
    elif corruption == "jpeg":
        buffer = BytesIO()
        Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(
            buffer, format="JPEG", quality=int(_JPEG_QUALITY[index])
        )
        buffer.seek(0)
        array = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    else:
        generator = rng if rng is not None else np.random.default_rng(0)
        noise = generator.normal(0.0, _NOISE_STD[index] * 255.0, size=array.shape)
        array = array + noise
    return np.clip(array, 0, 255).astype(np.uint8)


class ShiftedEvalDataset(Dataset):
    """Apply a drift corruption, then the locked val transform."""

    def __init__(
        self,
        base: Dataset,
        *,
        shift: DriftShiftConfig,
        transform: Callable[[Any], Any],
    ) -> None:
        """Wrap ``base`` so each image is corrupted before ``transform``.

        Args:
            base: Dataset that returns PIL images (``transform=None``).
            shift: Corruption, severity, and seed.
            transform: Locked eval transform applied after the corruption.
        """
        self.base = base
        self.shift = shift
        self.transform = transform

    def __len__(self) -> int:
        """Number of images in the wrapped split."""
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        """Return ``(transformed_image, label)`` after the configured shift."""
        image, label = self.base[index]
        rng = np.random.default_rng(self.shift.seed + int(index))
        corrupted = apply_corruption(
            image,
            corruption=self.shift.corruption,
            severity=self.shift.severity,
            rng=rng,
        )
        return self.transform(corrupted), label


def build_drift_eval_loader(
    eval_cfg: ValidateEvalConfig,
    *,
    shift: DriftShiftConfig | None = None,
) -> DataLoader:
    """Build a locked eval loader, optionally corrupting the current window.

    Args:
        eval_cfg: Dataset, recipe, and loader knobs.
        shift: When set, corrupt each image before the val recipe.

    Returns:
        A non-shuffled ``DataLoader``.
    """
    import torch

    transforms = load_transform_recipe(
        eval_cfg.transforms_recipe,
        image_size=eval_cfg.image_size,
    )
    if shift is None:
        dataset: Dataset = build_dataset(
            name=eval_cfg.dataset.name,
            split=eval_cfg.dataset.split,
            root=eval_cfg.dataset.root,
            transform=transforms.val,
        )
    else:
        raw = build_dataset(
            name=eval_cfg.dataset.name,
            split=eval_cfg.dataset.split,
            root=eval_cfg.dataset.root,
            transform=None,
        )
        dataset = ShiftedEvalDataset(raw, shift=shift, transform=transforms.val)
    return DataLoader(
        dataset,
        batch_size=eval_cfg.batch_size,
        shuffle=False,
        num_workers=eval_cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
