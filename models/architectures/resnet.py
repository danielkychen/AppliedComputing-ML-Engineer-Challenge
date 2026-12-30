"""ResNet classification model (torchvision)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from models.architectures.base import ClassifierModel, Device

_RESNET_BUILDERS = {
    "resnet18": models.resnet18,
    "resnet34": models.resnet34,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "resnet152": models.resnet152,
}


class ResNetModel(ClassifierModel):
    """ResNet classifier.

    Example:
        model = ResNetModel(variant="resnet50", num_classes=200, pretrained=True)
        model.freeze_except_last_n(2)
        logits = model(images)
    """

    def __init__(
        self,
        variant: str = "resnet50",
        num_classes: int = 1000,
        pretrained: bool = True,
        weights_path: str | None = None,
        device: Device = "cpu",
        freeze_backbone: bool = False,
        freeze_except_last_n: int | None = None,
    ) -> None:
        """Build a ResNet with a custom classification head.

        Args:
            variant: One of resnet18/34/50/101/152.
            num_classes: Number of output classes.
            pretrained: Use ImageNet weights when ``weights_path`` is unset.
            weights_path: Optional checkpoint to load after construction.
            device: Torch device for the model.
            freeze_backbone: If True, train head only.
            freeze_except_last_n: If set, train the last n feature blocks and the head.
        """
        super().__init__(device=device)

        if variant not in _RESNET_BUILDERS:
            raise ValueError(
                f"Unknown ResNet variant '{variant}'. "
                f"Choose from {list(_RESNET_BUILDERS)}"
            )

        self.variant = variant
        self.num_classes = num_classes

        weights = "DEFAULT" if pretrained and weights_path is None else None
        backbone = _RESNET_BUILDERS[variant](weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone

        if weights_path is not None:
            self.load(weights_path)
        else:
            self.to(self.device)

        self.apply_freeze_policy(
            freeze_backbone=freeze_backbone,
            freeze_except_last_n=freeze_except_last_n,
        )

    def freeze_except_last_n(self, n: int) -> None:
        """Freeze all but the last ``n`` residual stages and the head.

        ResNet children include the stem, ``avgpool``, and ``fc``. Counting
        those top-level modules would make ``n=2`` train the head only.

        Args:
            n: Number of trailing ``layer1``–``layer4`` stages to leave trainable.
        """
        if n < 0:
            raise ValueError("n must be >= 0")

        blocks = [
            (name, getattr(self.backbone, name))
            for name in ("layer1", "layer2", "layer3", "layer4")
        ]
        if n > len(blocks):
            raise ValueError(
                f"n={n} exceeds number of ResNet feature blocks ({len(blocks)}): "
                f"{[name for name, _ in blocks]}"
            )

        self.freeze()
        if n == 0:
            return

        for _, module in blocks[-n:]:
            self.set_trainable(module, True)
        self.set_trainable(self.head, True)

    @property
    def head(self) -> nn.Module:
        """Final fully connected classification layer."""
        return self.backbone.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for input batch ``x``."""
        return self.backbone(x)
