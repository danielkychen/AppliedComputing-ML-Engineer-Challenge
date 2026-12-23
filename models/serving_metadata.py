"""Dependency-free serving-bundle ``metadata.json`` schema.

The API image ships ``api/`` and ``models/db`` only (plus this module and the
similarity index module), so the schema check must not import PyTorch, MLflow,
or the rest of ``models.*``. ``models.serving_bundle`` and ``api.services``
both validate through here; :func:`validate_preprocessing` also checks the
``preprocessing`` block of a similarity index (G14).
"""

from __future__ import annotations

from typing import Any

METADATA_REQUIRED_KEYS = (
    "task",
    "class_labels",
    "input_size",
    "resize",
    "normalize",
    "default_format",
    "model_id",
    "training_run_id",
    "optimize_run_id",
    "validate_metrics",
)
METADATA_TASKS = frozenset({"classification", "object_detection"})
METADATA_FORMATS = frozenset({"fp32", "int8"})
BUNDLE_FP32_NAME = "model_fp32.onnx"
BUNDLE_INT8_NAME = "model_int8.onnx"
METADATA_NAME = "metadata.json"
FORMAT_FILENAMES = {
    "fp32": BUNDLE_FP32_NAME,
    "int8": BUNDLE_INT8_NAME,
}


class ServingMetadataError(ValueError):
    """Raised when ``metadata.json`` does not match the serving-bundle schema."""


def validate_metadata(payload: dict[str, Any]) -> None:
    """Check that ``payload`` matches the serving-bundle metadata schema.

    Args:
        payload: Parsed ``metadata.json`` mapping.

    Raises:
        ServingMetadataError: A required field is missing or has the wrong type.
    """
    if not isinstance(payload, dict):
        raise ServingMetadataError("metadata.json must be a JSON object")
    missing = [key for key in METADATA_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ServingMetadataError(
            "metadata.json is missing required key(s): " + ", ".join(missing)
        )
    task = payload["task"]
    if task not in METADATA_TASKS:
        raise ServingMetadataError(f"metadata.json task is unsupported: {task!r}")
    labels = payload["class_labels"]
    if not isinstance(labels, list) or not labels:
        raise ServingMetadataError(
            "metadata.json class_labels must be a non-empty list"
        )
    if any(not isinstance(item, str) or not item for item in labels):
        raise ServingMetadataError(
            "metadata.json class_labels must be non-empty strings"
        )
    validate_preprocessing(payload, source=METADATA_NAME)
    if payload["default_format"] not in METADATA_FORMATS:
        raise ServingMetadataError(
            "metadata.json default_format is unsupported: "
            f"{payload['default_format']!r}"
        )
    for key in ("model_id", "training_run_id", "optimize_run_id"):
        value = payload[key]
        if not isinstance(value, str) or not value:
            raise ServingMetadataError(
                f"metadata.json {key} must be a non-empty string"
            )
    if not isinstance(payload["validate_metrics"], dict):
        raise ServingMetadataError("metadata.json validate_metrics must be an object")


def validate_preprocessing(payload: dict[str, Any], *, source: str) -> None:
    """Check the ``input_size``, ``resize`` and ``normalize`` serving terms.

    Serving bundles hold them at the top of ``metadata.json``; similarity
    indexes (F5) hold the same terms in the ``preprocessing`` block of
    ``index.json``. Both feed the API's preprocessing.

    Args:
        payload: Mapping that holds the three keys.
        source: Name used in error messages, e.g. ``metadata.json``.

    Raises:
        ServingMetadataError: A key is missing or has the wrong type.
    """
    if not isinstance(payload, dict):
        raise ServingMetadataError(f"{source} must be a JSON object")
    input_size = payload.get("input_size")
    if not isinstance(input_size, int) or input_size < 1:
        raise ServingMetadataError(f"{source} input_size must be a positive integer")
    resize = payload.get("resize")
    if not isinstance(resize, dict):
        raise ServingMetadataError(f"{source} resize must be an object")
    for key in ("height", "width"):
        value = resize.get(key)
        if not isinstance(value, int) or value < 1:
            raise ServingMetadataError(
                f"{source} resize.{key} must be a positive integer"
            )
    normalize = payload.get("normalize")
    if not isinstance(normalize, dict):
        raise ServingMetadataError(f"{source} normalize must be an object")
    for key in ("mean", "std"):
        values = normalize.get(key)
        if not isinstance(values, list) or len(values) != 3:
            raise ServingMetadataError(
                f"{source} normalize.{key} must be a list of 3 numbers"
            )
        if any(not isinstance(item, (int, float)) for item in values):
            raise ServingMetadataError(f"{source} normalize.{key} must contain numbers")
