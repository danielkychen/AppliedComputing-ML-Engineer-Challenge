"""Environment settings for ONNX serving bundles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from models.serving_metadata import METADATA_FORMATS

ENV_MODELS_DIR = "SERVING_MODELS_DIR"
ENV_INTRA_OP_THREADS = "SERVING_INTRA_OP_NUM_THREADS"
ENV_FORMAT_OVERRIDES = "SERVING_FORMAT_OVERRIDES"

_DEFAULT_MODELS_DIR = Path("serving/models")
_DEFAULT_INTRA_OP_THREADS = 0


@dataclass(frozen=True)
class ServingSettings:
    """Resolved ONNX serving settings from the environment."""

    models_dir: Path
    intra_op_num_threads: int
    format_overrides: dict[str, str]


def _parse_format_overrides(raw: str | None) -> dict[str, str]:
    """Parse ``name=format`` pairs from ``SERVING_FORMAT_OVERRIDES``.

    Args:
        raw: Comma-separated overrides, for example ``yolov8n=int8,resnet50=fp32``.

    Returns:
        Mapping of model name to format (``fp32`` or ``int8``).

    Raises:
        ValueError: A pair is malformed or uses an unknown format.
    """
    if raw is None:
        return {}
    text = raw.strip()
    if not text:
        return {}
    overrides: dict[str, str] = {}
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid {ENV_FORMAT_OVERRIDES} entry {item!r}; expected name=format"
            )
        name, _, fmt = item.partition("=")
        name = name.strip()
        fmt = fmt.strip().lower()
        if not name or fmt not in METADATA_FORMATS:
            raise ValueError(
                f"Invalid {ENV_FORMAT_OVERRIDES} entry {item!r}; "
                f"format must be one of {sorted(METADATA_FORMATS)}"
            )
        overrides[name] = fmt
    return overrides


def load_serving_settings() -> ServingSettings:
    """Load serving settings from environment variables.

    Returns:
        Resolved models directory, ORT thread count, and per-model format
        overrides. Missing variables use defaults: ``serving/models``, ``0``
        threads (ORT default), and no format overrides.

    Raises:
        ValueError: ``SERVING_INTRA_OP_NUM_THREADS`` is not a non-negative int,
            or ``SERVING_FORMAT_OVERRIDES`` is malformed.
    """
    models_dir_raw = os.environ.get(ENV_MODELS_DIR, str(_DEFAULT_MODELS_DIR)).strip()
    models_dir = Path(models_dir_raw or _DEFAULT_MODELS_DIR)
    threads_raw = os.environ.get(ENV_INTRA_OP_THREADS)
    if threads_raw is None or not str(threads_raw).strip():
        threads = _DEFAULT_INTRA_OP_THREADS
    else:
        try:
            threads = int(str(threads_raw).strip())
        except ValueError as exc:
            raise ValueError(f"{ENV_INTRA_OP_THREADS} must be an integer >= 0") from exc
        if threads < 0:
            raise ValueError(f"{ENV_INTRA_OP_THREADS} must be an integer >= 0")
    overrides = _parse_format_overrides(os.environ.get(ENV_FORMAT_OVERRIDES))
    return ServingSettings(
        models_dir=models_dir,
        intra_op_num_threads=threads,
        format_overrides=overrides,
    )
