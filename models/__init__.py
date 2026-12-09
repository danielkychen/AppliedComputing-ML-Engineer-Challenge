"""Model package: architectures, data loaders, and training.

Architecture symbols are lazy-loaded so lightweight importers (catalog API,
``models.db``) do not pull Torch at process start.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ClassifierModel",
    "EfficientNetModel",
    "ResNetModel",
    "YoloModel",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from models import architectures as _architectures

        return getattr(_architectures, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
