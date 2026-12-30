"""Turn a ResNet / EfficientNet classifier into a penultimate-layer embedder."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor

EMBEDDING_OUTPUT_NAME = "embeddings"
# Same layer as ``classify_eval.collect_pytorch_embeddings`` and drift use.
PENULTIMATE_NODE = "avgpool"


class PenultimateEmbedder(nn.Module):
    """Return flattened ``backbone.avgpool`` features instead of logits.

    The torchvision feature extractor stops the graph at ``avgpool``, so the
    classifier head is not part of the module and an ONNX export of it
    outputs embeddings.
    """

    def __init__(self, classifier: nn.Module) -> None:
        """Build the extractor from ``classifier.backbone``.

        Args:
            classifier: ``ResNetModel`` / ``EfficientNetModel`` (or any module
                whose ``backbone`` is a torchvision classifier with
                ``avgpool``).
        """
        super().__init__()
        backbone = getattr(classifier, "backbone", None)
        if backbone is None or not hasattr(backbone, PENULTIMATE_NODE):
            raise TypeError(
                "Classifier must expose backbone.avgpool to build an embedder "
                f"(got {type(classifier)!r})"
            )
        self.extractor = create_feature_extractor(
            backbone, return_nodes={PENULTIMATE_NODE: EMBEDDING_OUTPUT_NAME}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``(N, d)`` embeddings for an image batch."""
        return torch.flatten(self.extractor(x)[EMBEDDING_OUTPUT_NAME], 1)
