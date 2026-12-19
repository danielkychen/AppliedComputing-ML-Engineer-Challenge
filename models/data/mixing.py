"""Batch MixUp and CutMix for classification training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchvision.transforms import v2

# Defaults used when ``train.mixing`` is present but a key is omitted.
DEFAULT_MIXUP_ALPHA = 0.8
DEFAULT_CUTMIX_ALPHA = 1.0
DEFAULT_MIXING_PROB = 1.0
DEFAULT_SWITCH_PROB = 0.5


@dataclass
class MixingConfig:
    """Batch MixUp / CutMix settings.

    ``prob`` is the chance of mixing a training batch. ``switch_prob`` is the
    chance of CutMix given that the batch is mixed. Mixing is off when
    ``prob`` is 0.
    """

    mixup_alpha: float = DEFAULT_MIXUP_ALPHA
    cutmix_alpha: float = DEFAULT_CUTMIX_ALPHA
    prob: float = 0.0
    switch_prob: float = DEFAULT_SWITCH_PROB


def mixing_enabled(config: MixingConfig | None) -> bool:
    """Return whether training batches should be mixed.

    Args:
        config: Parsed mixing settings, or ``None`` when mixing is unset.

    Returns:
        ``True`` when ``prob > 0`` and at least one alpha is positive.
    """
    if config is None:
        return False
    return float(config.prob) > 0.0 and (
        float(config.mixup_alpha) > 0.0 or float(config.cutmix_alpha) > 0.0
    )


def dominant_labels(targets: torch.Tensor) -> torch.Tensor:
    """Return hard class indices from hard or mixed targets.

    Args:
        targets: Integer labels of shape ``(B,)`` or mixed labels of shape
            ``(B, C)``.

    Returns:
        Long tensor of shape ``(B,)`` with the dominant class per sample.
    """
    if targets.ndim == 2:
        return targets.argmax(dim=1)
    return targets


def mix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    config: MixingConfig,
    num_classes: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MixUp or CutMix to one training batch.

    When mixing is disabled the input tensors are returned unchanged, so
    ``prob: 0`` leaves the batch byte-identical. Draws come from
    ``generator`` so mixing is independent of DataLoader worker RNGs.
    Mixed targets are class-probability rows that sum to 1.

    Args:
        images: Batch of images, shape ``(B, C, H, W)``.
        targets: Integer class labels, shape ``(B,)``.
        config: Mixing hyperparameters.
        num_classes: Classifier output size, used for one-hot labels.
        generator: CPU generator that drives mix / skip and MixUp vs CutMix.

    Returns:
        Possibly mixed ``(images, targets)``. Mixed targets have shape
        ``(B, num_classes)``.
    """
    if not mixing_enabled(config):
        return images, targets

    if float(torch.rand((), generator=generator)) >= float(config.prob):
        return images, targets

    use_cutmix = _choose_cutmix(config, generator)
    alpha = float(config.cutmix_alpha if use_cutmix else config.mixup_alpha)
    transform: v2.CutMix | v2.MixUp
    if use_cutmix:
        transform = v2.CutMix(num_classes=num_classes, alpha=alpha)
    else:
        transform = v2.MixUp(num_classes=num_classes, alpha=alpha)

    mixed_images, mixed_targets = _apply_with_generator(
        transform, images, targets, generator
    )
    return mixed_images, mixed_targets


def _choose_cutmix(config: MixingConfig, generator: torch.Generator) -> bool:
    """Pick CutMix or MixUp from the positive alphas and ``switch_prob``."""
    mixup_on = float(config.mixup_alpha) > 0.0
    cutmix_on = float(config.cutmix_alpha) > 0.0
    if cutmix_on and not mixup_on:
        return True
    if mixup_on and not cutmix_on:
        return False
    return float(torch.rand((), generator=generator)) < float(config.switch_prob)


def _apply_with_generator(
    transform: v2.CutMix | v2.MixUp,
    images: torch.Tensor,
    targets: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a torchvision mixer under RNG seeded from ``generator``."""
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
    devices: list[int] = []
    if images.is_cuda:
        devices = [images.device.index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        mixed_images, mixed_targets = transform(images, targets)
    return mixed_images, mixed_targets
