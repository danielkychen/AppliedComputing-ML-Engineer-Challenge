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

        value = getattr(_architectures, name)
        globals()[name] = value
        return value
    if name in _LOAD_EXPORTS:
        # Submodule is ``models.loading`` so it does not collide with the
        # ``load_model`` export name (``from models import load_model``).
        from models.loading import LoadedModel as _LoadedModel
        from models.loading import load_model as _load_model_fn

        globals()["LoadedModel"] = _LoadedModel
        globals()["load_model"] = _load_model_fn
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
