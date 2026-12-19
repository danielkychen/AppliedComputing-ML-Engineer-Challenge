"""Serialize a loaded train config into a fully resolved mapping."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from models.data.datasets import (
    classification_train_labels,
    hash_holdout_indices,
    stratified_holdout_indices,
)
from models.data.transforms import resolve_recipe_version
from models.training.config import ClassifyTrainConfig, DetectTrainConfig, TrainConfig


def _jsonable(value: Any) -> Any:
    """Convert paths and nested dataclasses into YAML/JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _selection_lineage(config: ClassifyTrainConfig) -> dict[str, Any]:
    """Hash the holdout index list for a classification selection split.

    Args:
        config: Loaded classifier config with ``data.selection`` set.

    Returns:
        Mapping with fraction, seed, holdout hash, and split sizes.
    """
    selection = config.data.selection
    train = config.data.train_dataset
    val = config.data.val_dataset
    if selection is None or train is None:
        raise ValueError("selection lineage requires data.selection and train_dataset")
    if val is None or train.dataset_id != val.dataset_id or train.root != val.root:
        raise ValueError(
            "selection lineage requires train_dataset and val_dataset to "
            "resolve to the same catalog row and root"
        )
    labels = classification_train_labels(train.name or "", train.root)
    train_fit, holdout = stratified_holdout_indices(
        labels, fraction=selection.fraction, seed=selection.seed
    )
    return {
        "fraction": selection.fraction,
        "seed": selection.seed,
        "holdout_indices_hash": hash_holdout_indices(holdout),
        "holdout_size": len(holdout),
        "train_fit_size": len(train_fit),
    }


def dump_resolved_train_config(config: TrainConfig) -> dict[str, Any]:
    """Return the fully resolved train config, including dataset roots.

    Args:
        config: Loaded classification or YOLO config.

    Returns:
        Mapping suitable for ``resolved_config.yml`` and the training-run row.
    """
    payload = _jsonable(config)
    payload.pop("source_path", None)
    if isinstance(config, ClassifyTrainConfig):
        try:
            recipe_path = str(
                resolve_recipe_version(
                    config.data.transforms.name,
                    config.data.transforms.version,
                )
            )
        except (FileNotFoundError, ValueError):
            recipe_path = config.data.transforms.recipe
        payload.setdefault("data", {})
        if isinstance(payload["data"], dict):
            payload["data"]["transforms"] = {
                "name": config.data.transforms.name,
                "version": config.data.transforms.version,
                "recipe_path": recipe_path,
            }
            if config.data.selection is not None:
                payload["data"]["selection"] = _selection_lineage(config)
        train = payload.get("train")
        if isinstance(train, dict) and isinstance(train.get("scheduler"), dict):
            scheduler = dict(train["scheduler"])
            if scheduler.get("warmup_steps") is None:
                scheduler.pop("warmup_steps", None)
            else:
                scheduler.pop("warmup_epochs", None)
            train["scheduler"] = scheduler
    elif isinstance(config, DetectTrainConfig):
        payload.setdefault("data", {})
        if isinstance(payload["data"], dict):
            payload["data"]["dataset_id"] = config.data.dataset_id
            payload["data"]["dataset_root"] = config.data.dataset_root
            payload["data"]["yolo_data_yaml"] = config.data.yolo_data_yaml
    return payload
