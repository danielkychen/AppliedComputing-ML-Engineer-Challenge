"""Export format constants, result type, and small filesystem helpers."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ONNX = "onnx"
ONNX_INT8 = "onnx_int8"
ONNX_INT8_DYNAMIC = "onnx_int8_dynamic"
ENGINE_FP16 = "engine_fp16"
ENGINE_INT8 = "engine_int8"

# Artifact key for fp32 ONNX (format name is ``onnx``, key is ``onnx_fp32``).
ONNX_FP32 = "onnx_fp32"

DEFAULT_FORMATS: list[str] = [ONNX, ONNX_INT8, ENGINE_FP16, ENGINE_INT8]
SUPPORTED_FORMATS = frozenset([*DEFAULT_FORMATS, ONNX_INT8_DYNAMIC])
# YOLO export does not implement dynamic INT8.
DETECT_FORMATS = frozenset(DEFAULT_FORMATS)
ENGINE_FORMATS = frozenset({ENGINE_FP16, ENGINE_INT8})
# Static INT8 only. Dynamic INT8 needs no calibration dataset.
INT8_FORMATS = frozenset({ONNX_INT8, ENGINE_INT8})

# ``export.output``: what a classifier graph outputs. Class logits, or the
# penultimate-layer embeddings (F5 similarity search). Classifier consumers
# (validate, regression, serving bundles) must skip embedder exports.
EXPORT_OUTPUT_LOGITS = "logits"
EXPORT_OUTPUT_EMBEDDINGS = "embeddings"
EXPORT_OUTPUTS = frozenset({EXPORT_OUTPUT_LOGITS, EXPORT_OUTPUT_EMBEDDINGS})


@dataclass
class ExportResult:
    """Normalized exporter output consumed by the optimize pipeline."""

    artifacts: dict[str, str | None] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=lambda: {"files": {}})
    tensorrt: dict[str, Any] = field(default_factory=dict)
    source_checkpoint: str = ""
    model_type: str = ""
    image_size: int = 0
    batch_size: int = 0
    export_dir: str = ""

    def to_manifest_artifacts(self) -> dict[str, str | None]:
        """Map internal artifact keys to stable manifest names."""
        return {
            "onnx_fp32": self.artifacts.get(ONNX_FP32),
            "onnx_int8": self.artifacts.get(ONNX_INT8),
            "onnx_int8_dynamic": self.artifacts.get(ONNX_INT8_DYNAMIC),
            "trt_fp16": self.artifacts.get(ENGINE_FP16),
            "trt_int8": self.artifacts.get(ENGINE_INT8),
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def replace_directory(target: Path, populate: Callable[[Path], None]) -> None:
    """Build a directory in a staging folder, then swap it in for ``target``.

    ``populate`` fills the staging folder. If it raises, ``target`` is left as
    it was. The previous ``target`` is kept as a hidden ``.bak`` sibling
    during the swap, and a crash between the two renames is repaired on the
    next call.

    Args:
        target: Directory to create or replace.
        populate: Writes the new contents into the folder it is given.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.staging"
    backup = target.parent / f".{target.name}.bak"
    # A crash between the two renames leaves the previous target only in backup.
    if backup.exists() and not target.exists():
        backup.rename(target)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        populate(staging)
        if target.exists():
            if backup.exists():
                shutil.rmtree(backup)
            target.rename(backup)
        staging.rename(target)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def file_size_mb(path: Path) -> float:
    """Return file size in mebibytes."""
    return path.stat().st_size / (1024 * 1024)


def onnx_artifact_files(path: Path) -> list[Path]:
    """Return an ONNX graph and every external-data file it names.

    Locations are read with ``onnx.load(..., load_external_data=False)`` and
    resolved relative to the model directory. Invalid ONNX yields ``[path]``
    so callers can still size dummy or truncated files.

    Args:
        path: Path to an ``.onnx`` graph.

    Returns:
        The graph path followed by unique sidecar paths, sorted by location.
    """
    files = [path]
    try:
        import onnx
        from onnx.external_data_helper import (
            ExternalDataInfo,
            _get_all_tensors,
            uses_external_data,
        )

        model = onnx.load(path, load_external_data=False)
    except Exception:  # noqa: BLE001 — invalid graphs still have a file size
        return files

    seen = {path.resolve()}
    extras: list[Path] = []
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor):
            continue
        location = ExternalDataInfo(tensor).location
        if not location:
            continue
        sidecar = Path(location)
        if not sidecar.is_absolute():
            sidecar = path.parent / sidecar
        resolved = sidecar.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        extras.append(sidecar)
    extras.sort(key=lambda item: item.as_posix())
    return files + extras


def artifact_size_mb(path: Path) -> float:
    """Return ONNX graph size plus named external-data files, in mebibytes.

    Args:
        path: Path to an ``.onnx`` graph.

    Returns:
        Combined size of existing files from :func:`onnx_artifact_files`.
    """
    total = file_size_mb(path)
    for item in onnx_artifact_files(path)[1:]:
        if item.is_file():
            total += file_size_mb(item)
    return total
