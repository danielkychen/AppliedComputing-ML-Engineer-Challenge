"""ONNX serving settings types and format-override parsing.

Environment loading lives in :mod:`api.settings`. This module keeps the
``ServingSettings`` value object used by the model registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from api.services.circuit_breaker import BreakerSettings
from models.serving_metadata import METADATA_FORMATS

ENV_MODELS_DIR = "SERVING_MODELS_DIR"
ENV_INTRA_OP_THREADS = "SERVING_INTRA_OP_NUM_THREADS"
ENV_FORMAT_OVERRIDES = "SERVING_FORMAT_OVERRIDES"
ENV_VERSION_PINS = "SERVING_VERSION_PINS"

_DEFAULT_MODELS_DIR = Path("serving/models")
_DEFAULT_INTRA_OP_THREADS = 0


@dataclass(frozen=True)
class ServingSettings:
    """Resolved ONNX serving settings from the environment.

    Attributes:
        models_dir: Root directory holding ``<name>/<version>/`` bundles.
        intra_op_num_threads: ONNX Runtime ``intra_op_num_threads`` (0 means one
            per physical core).
        format_overrides: Per-model default format, overriding metadata.
        version_pins: Per-model default version. Models without a pin serve
            their newest loaded version by default.
        breaker: Circuit-breaker thresholds for each model version and
            format (G5).
    """

    models_dir: Path
    intra_op_num_threads: int
    format_overrides: dict[str, str]
    version_pins: dict[str, str] = field(default_factory=dict)
    breaker: BreakerSettings = field(default_factory=BreakerSettings)


def parse_format_overrides(raw: str | None) -> dict[str, str]:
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


def parse_version_pins(raw: str | None) -> dict[str, str]:
    """Parse ``name=version`` pairs from ``SERVING_VERSION_PINS``.

    Args:
        raw: Comma-separated pins, for example ``resnet50=2,yolov8n=1``.

    Returns:
        Mapping of model name to the version served by default.

    Raises:
        ValueError: A pair is malformed or a model is pinned twice.
    """
    if raw is None:
        return {}
    pins: dict[str, str] = {}
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        name, sep, version = item.partition("=")
        name = name.strip()
        version = version.strip()
        if not sep or not name or not version:
            raise ValueError(
                f"Invalid {ENV_VERSION_PINS} entry {item!r}; expected name=version"
            )
        if name in pins and pins[name] != version:
            raise ValueError(f"{ENV_VERSION_PINS} pins {name!r} more than once")
        pins[name] = version
    return pins


def load_serving_settings() -> ServingSettings:
    """Load serving settings through the shared API settings module.

    Returns:
        Resolved models directory, ORT thread count, per-model format
        overrides and version pins. Missing variables use defaults:
        ``serving/models``, ``0`` threads (one per physical core), no format
        overrides and no pins.

    Raises:
        ValueError: ``SERVING_INTRA_OP_NUM_THREADS`` is not a non-negative int,
            or ``SERVING_FORMAT_OVERRIDES`` or ``SERVING_VERSION_PINS`` is
            malformed.
    """
    from api.settings import load_api_settings

    return load_api_settings().serving
