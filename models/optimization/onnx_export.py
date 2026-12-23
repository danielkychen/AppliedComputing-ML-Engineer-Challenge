"""Classifier ONNX export helpers."""

from __future__ import annotations

from pathlib import Path

import torch

# Re-export timing helpers so existing imports keep working.
from models.optimization.benchmark import (  # noqa: F401
    benchmark_onnx_cpu,
    onnx_file_metrics,
)


def export_classifier_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    opset: int,
    device: torch.device,
    output_name: str = "logits",
) -> Path:
    """Export a classifier backbone (or a module without one) to ONNX.

    Args:
        model: Classifier, or a module such as ``PenultimateEmbedder``.
        onnx_path: Destination ``.onnx`` path.
        image_size: Square input size of the dummy batch.
        batch_size: Dummy batch size (the exported batch dim is dynamic).
        opset: ONNX opset.
        device: Device for the dummy batch.
        output_name: Graph output name (``logits`` or ``embeddings``).

    Returns:
        ``onnx_path``.
    """
    model.eval()
    backbone = model.backbone if hasattr(model, "backbone") else model
    backbone = backbone.to(device)
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Use the torch.export-based ONNX exporter (default since PyTorch 2.9).
    # Prefer opset >= 18 (config default) to avoid version-conversion fallbacks.
    # Dynamic batch so validate/calibrate loaders need not match export batch_size.
    batch_dim = torch.export.Dim("batch", min=1)
    torch.onnx.export(
        backbone,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=[output_name],
        opset_version=opset,
        dynamic_shapes=({0: batch_dim},),
    )
    return onnx_path
