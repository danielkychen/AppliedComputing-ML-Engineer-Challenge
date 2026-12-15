"""Model package: architectures, data loaders, and training.

Architecture symbols are lazy-loaded so lightweight importers (catalog API,
``models.db``) do not pull Torch at process start.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ClassifierModel",
    "EfficientNetModel",
    "LoadedModel",
    "ResNetModel",
    "YoloModel",
    "load_model",
]

_ARCHITECTURE_EXPORTS = frozenset(
    {"ClassifierModel", "EfficientNetModel", "ResNetModel", "YoloModel"}
)
_LOAD_EXPORTS = frozenset({"LoadedModel", "load_model"})


def __getattr__(name: str) -> Any:
    if name in _ARCHITECTURE_EXPORTS:
        from models import architectures as _architectures

        return getattr(_architectures, name)
    if name in _LOAD_EXPORTS:
        from models import load_model as _load_model

        return getattr(_load_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
