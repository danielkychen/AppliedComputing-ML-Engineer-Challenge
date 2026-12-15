"""Load a catalog model with hash-checked weights and the eval transform.

Inference should use the same checkpoint bytes and versioned recipe that
validation scored. ``load_model`` resolves a catalog id or
``production_ready`` alias, verifies ``artifact_file_id``, rebuilds the
architecture from ``training_run.resolved_config``, and attaches the pinned
val transform for classifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from models.architectures.yolo import YoloModel
from models.data.transforms import (
    TransformPair,
    load_transform_recipe,
    resolve_recipe_version,
)
from models.db.repositories.files import FileHashMismatchError, verify_file
from models.db.repositories.models import ModelNotFoundError, get_model_by_id
from models.db.repositories.training_runs import (
    TrainingRunNotFoundError,
    get_training_run_for_model,
)
from models.db.resolve_model import resolve_model
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.validation.classify_eval import (
    load_classifier_from_checkpoint,
    resolve_device,
)


@dataclass(frozen=True)
class LoadedModel:
    """In-memory model rebuilt from catalog lineage."""

    model_id: str
    name: str
    alias: str | None
    architecture: str
    variant: str
    num_classes: int | None
    weights_path: Path
    artifact_file_id: str
    training_run_id: str
    resolved_config: dict[str, Any]
    module: Any
    transforms: TransformPair | None
    recipe_name: str | None
    recipe_version: str | None
    image_size: int | None

    @property
    def is_detector(self) -> bool:
        """Return True when the loaded architecture is YOLO."""
        return self.architecture == "yolo"

    def preprocess(self, image: Any) -> torch.Tensor:
        """Apply the attached val transform (classifiers only).

        Args:
            image: PIL image or HWC uint8 array.

        Returns:
            CHW float tensor ready for ``module``.

        Raises:
            RuntimeError: No eval transform is attached (e.g. YOLO).
        """
        if self.transforms is None:
            raise RuntimeError(
                f"Model {self.model_id} has no eval transform "
                f"(architecture={self.architecture})"
            )
        return self.transforms.val(image)


def load_model(
    model_id: str | None = None,
    *,
    name: str | None = None,
    alias: str | None = None,
    device: str = "cpu",
    active_only: bool = True,
) -> LoadedModel:
    """Load a catalog model with verified weights and eval transform.

    Provide ``model_id``, or ``name`` with ``alias`` (typically
    ``production_ready``).

    Args:
        model_id: Explicit catalog model UUID.
        name: Model family name when resolving by alias.
        alias: Catalog alias such as ``production_ready``.
        device: Torch device string (``cpu``, ``cuda``, ``auto``, …).
        active_only: Skip retired rows when resolving by alias / id.

    Returns:
        ``LoadedModel`` with a ready ``module`` and optional val transforms.

    Raises:
        ValueError: Incomplete identity, missing artifact/file lineage, or
            incomplete ``resolved_config``.
        FileNotFoundError: Catalog row or training run is missing.
        FileHashMismatchError: On-disk weights no longer match the catalog hash.
        RuntimeError: Database catalog is disabled.
    """
    if not model_id and not (name and alias):
        raise ValueError(
            "Provide model_id or (name and alias), "
            "e.g. load_model(name='resnet50_cifar100', alias='production_ready')"
        )

    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "load_model requires database.enabled=true "
            "(or unset DATABASE_ENABLED / enable configs/database.yml)."
        )

    resolved = resolve_model(
        model_id=model_id,
        name=name,
        alias=alias,
        require_exists=False,
        active_only=active_only,
    )
    torch_device = resolve_device(device)

    with get_session(settings) as session:
        try:
            row = get_model_by_id(session, resolved.model_id)
        except ModelNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        if row.artifact_file_id is None:
            raise ValueError(
                f"Model {resolved.model_id} has no artifact_file_id; "
                "cannot verify weights for load_model"
            )
        try:
            file_row = verify_file(session, row.artifact_file_id)
        except FileHashMismatchError:
            raise
        weights_path = Path(file_row.uri)
        try:
            run = get_training_run_for_model(session, resolved.model_id)
        except TrainingRunNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        if not run.resolved_config:
            raise ValueError(
                f"Training run {run.id} for model {resolved.model_id} "
                "is missing resolved_config"
            )
        resolved_config = dict(run.resolved_config)
        training_run_id = str(run.id)
        artifact_file_id = str(file_row.id)

    architecture, variant, num_classes = _model_identity(resolved_config)
    module = _build_module(
        architecture=architecture,
        variant=variant,
        num_classes=num_classes,
        weights_path=weights_path,
        device=torch_device,
    )
    transforms, recipe_name, recipe_version, image_size = _eval_transform(
        resolved_config, architecture=architecture
    )

    return LoadedModel(
        model_id=resolved.model_id,
        name=resolved.name,
        alias=resolved.alias,
        architecture=architecture,
        variant=variant,
        num_classes=num_classes,
        weights_path=weights_path,
        artifact_file_id=artifact_file_id,
        training_run_id=training_run_id,
        resolved_config=resolved_config,
        module=module,
        transforms=transforms,
        recipe_name=recipe_name,
        recipe_version=recipe_version,
        image_size=image_size,
    )


def _model_identity(
    resolved_config: dict[str, Any],
) -> tuple[str, str, int | None]:
    """Extract architecture / variant / num_classes from resolved config."""
    model_cfg = resolved_config.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError("resolved_config.model must be a mapping")
    architecture = str(model_cfg.get("architecture") or "").strip()
    variant = str(model_cfg.get("variant") or "").strip()
    if not architecture or not variant:
        raise ValueError(
            "resolved_config.model requires architecture and variant "
            f"(got architecture={architecture!r}, variant={variant!r})"
        )
    raw_classes = model_cfg.get("num_classes")
    num_classes = int(raw_classes) if raw_classes is not None else None
    if architecture != "yolo" and num_classes is None:
        raise ValueError(
            "resolved_config.model.num_classes is required for classifiers"
        )
    return architecture, variant, num_classes


def _build_module(
    *,
    architecture: str,
    variant: str,
    num_classes: int | None,
    weights_path: Path,
    device: torch.device,
) -> Any:
    """Rebuild the architecture and load verified weights."""
    if architecture == "yolo":
        device_arg: str | None
        if device.type == "cuda":
            device_arg = "cuda"
        elif device.type == "cpu":
            device_arg = "cpu"
        else:
            device_arg = str(device)
        return YoloModel(
            variant=variant, weights_path=str(weights_path), device=device_arg
        )
    if num_classes is None:
        raise ValueError("num_classes is required for classifier load")
    return load_classifier_from_checkpoint(
        architecture=architecture,
        variant=variant,
        num_classes=num_classes,
        weights_path=weights_path,
        device=device,
    )


def _eval_transform(
    resolved_config: dict[str, Any],
    *,
    architecture: str,
) -> tuple[TransformPair | None, str | None, str | None, int | None]:
    """Resolve the versioned val transform from training ``resolved_config``."""
    if architecture == "yolo":
        return None, None, None, None
    data = resolved_config.get("data")
    if not isinstance(data, dict):
        raise ValueError("resolved_config.data must be a mapping for classifiers")
    transforms_raw = data.get("transforms")
    if not isinstance(transforms_raw, dict):
        raise ValueError(
            "resolved_config.data.transforms must pin name and version "
            "so load_model can attach the eval transform"
        )
    recipe_name = str(transforms_raw.get("name") or "").strip()
    recipe_version = str(transforms_raw.get("version") or "").strip()
    if not recipe_name or not recipe_version:
        raise ValueError("resolved_config.data.transforms requires name and version")
    image_size_raw = data.get("image_size")
    image_size = int(image_size_raw) if image_size_raw is not None else None
    recipe_path = resolve_recipe_version(recipe_name, recipe_version)
    pair = load_transform_recipe(recipe_path, image_size=image_size)
    return pair, recipe_name, recipe_version, pair.image_size
