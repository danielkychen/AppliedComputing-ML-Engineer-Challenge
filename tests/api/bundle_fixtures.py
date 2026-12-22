"""Helpers that build tiny ONNX serving bundles for API tests."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from models.db.catalog_models import register_trained_model
from models.db.repositories.models import set_alias
from models.db.session import get_session
from models.serving_metadata import (
    BUNDLE_FP32_NAME,
    BUNDLE_INT8_NAME,
    METADATA_NAME,
)


class TinyClassifier(nn.Module):
    """Tiny conv classifier used for ONNX/PyTorch parity checks."""

    def __init__(self, outputs: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class TinyYoloHead(nn.Module):
    """Tiny stand-in that emits a YOLO-shaped ``(1, 4+nc, N)`` tensor."""

    def __init__(self, num_classes: int = 2, num_boxes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.num_boxes = num_boxes
        self.stem = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.proj = nn.Linear(4, (4 + num_classes) * num_boxes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.stem(x))
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        raw = self.proj(x)
        return raw.view(x.shape[0], 4 + self.num_classes, self.num_boxes)


def export_onnx(model: nn.Module, path: Path, *, image_size: int) -> Path:
    """Export ``model`` to ``path`` with a static batch-1 NCHW input."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
    )
    return path


def write_bundle(
    root: Path,
    *,
    name: str,
    version: str,
    task: str,
    class_labels: list[str],
    image_size: int,
    model_id: str | None = None,
    default_format: str = "fp32",
    fp32_model: nn.Module | None = None,
    int8_model: nn.Module | None = None,
    validate_metrics: dict | None = None,
    metadata_overrides: dict | None = None,
) -> Path:
    """Write a complete serving bundle under ``root/name/version``.

    ``metadata_overrides`` replaces top-level ``metadata.json`` keys after the
    defaults are built, for tests of malformed or older bundles.
    """
    bundle_dir = root / name / version
    bundle_dir.mkdir(parents=True, exist_ok=True)
    resolved_id = model_id or str(uuid.uuid4())
    if task == "classification":
        fp32 = fp32_model or TinyClassifier(outputs=len(class_labels))
        int8 = int8_model or TinyClassifier(outputs=len(class_labels))
        resize = {"mode": "resize", "height": image_size, "width": image_size}
        normalize = {
            "mean": [0.1, 0.2, 0.3],
            "std": [0.4, 0.5, 0.6],
            "max_pixel_value": 255.0,
        }
    else:
        fp32 = fp32_model or TinyYoloHead(num_classes=len(class_labels))
        int8 = int8_model or TinyYoloHead(num_classes=len(class_labels))
        resize = {
            "mode": "letterbox",
            "height": image_size,
            "width": image_size,
            "fill": 114,
        }
        normalize = {
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "max_pixel_value": 255.0,
        }
    export_onnx(fp32, bundle_dir / BUNDLE_FP32_NAME, image_size=image_size)
    export_onnx(int8, bundle_dir / BUNDLE_INT8_NAME, image_size=image_size)
    metadata = {
        "name": name,
        "version": version,
        "task": task,
        "class_labels": class_labels,
        "input_size": image_size,
        "resize": resize,
        "normalize": normalize,
        "default_format": default_format,
        "formats": ["fp32", "int8"],
        "model_id": resolved_id,
        "training_run_id": str(uuid.uuid4()),
        "optimize_run_id": str(uuid.uuid4()),
        "validate_metrics": validate_metrics or {},
    }
    metadata.update(metadata_overrides or {})
    (bundle_dir / METADATA_NAME).write_text(json.dumps(metadata, indent=2))
    return bundle_dir


def register_catalog_for_bundle(
    *,
    name: str,
    model_type: str,
    weights: Path,
    alias: str | None = "production_ready",
) -> str:
    """Insert a catalog row and return its id for bundle ``metadata.model_id``."""
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        weights.write_bytes(b"bundle-placeholder")
    row = register_trained_model(
        name=name,
        model_type=model_type,
        artifact_uri=weights,
        architecture="onnx",
        variant="bundle",
        stage="optimize",
    )
    assert row is not None
    if alias:
        with get_session() as session:
            set_alias(session, row.id, alias)
    return str(row.id)


TINY_CLASSIFIER = "tiny_classifier"
TINY_DETECTOR = "tiny_yolo"
# Name, task (also the catalog ``model_type``) and class labels of the pair of
# tiny bundles that the integration, performance and end-to-end layers serve.
TINY_BUNDLE_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (TINY_CLASSIFIER, "classification", ("cat", "dog", "bird")),
    (TINY_DETECTOR, "object_detection", ("cone", "sign")),
)


def write_registered_bundles(
    models_dir: Path, *, weights_dir: Path, image_size: int = 32
) -> dict[str, str]:
    """Write the tiny classifier and detector bundles, each with a catalog row.

    The catalog is whatever ``models.db`` settings point at, so callers set
    those first (SQLite, a throwaway Postgres, or the Compose Postgres).

    Args:
        models_dir: Serving models directory; bundles go to ``<name>/1``.
        weights_dir: Directory for the placeholder weights the rows point at.
        image_size: Square input size of both bundles.

    Returns:
        Catalog model ids keyed by bundle name.
    """
    ids: dict[str, str] = {}
    for name, task, labels in TINY_BUNDLE_SPECS:
        ids[name] = register_catalog_for_bundle(
            name=name, model_type=task, weights=weights_dir / f"{name}.pt"
        )
        write_bundle(
            models_dir,
            name=name,
            version="1",
            task=task,
            class_labels=list(labels),
            image_size=image_size,
            model_id=ids[name],
        )
    return ids


def encode_jpeg(image: Image.Image, *, quality: int = 75) -> bytes:
    """Return ``image`` encoded as JPEG bytes (PIL's default quality)."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def solid_jpeg(
    *,
    size: tuple[int, int] = (48, 48),
    value: int | tuple[int, int, int] = 0,
    quality: int = 75,
) -> bytes:
    """Return a JPEG of one colour, the upload most API tests need.

    Args:
        size: Height and width in pixels.
        value: Grey level, or an RGB triple.
        quality: JPEG quality.

    Returns:
        Encoded JPEG bytes.
    """
    array = np.full((*size, 3), value, dtype=np.uint8)
    return encode_jpeg(Image.fromarray(array, mode="RGB"), quality=quality)


def fixed_rgb_image(*, size: tuple[int, int] = (48, 48), seed: int = 0) -> Image.Image:
    """Return a deterministic RGB image for parity checks."""
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)
    return Image.fromarray(array, mode="RGB")
