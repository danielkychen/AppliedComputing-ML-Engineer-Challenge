"""Rebuild a loadable train YAML from a stored ``resolved_config``."""

from __future__ import annotations

from typing import Any

from models.data.mixing import (
    DEFAULT_CUTMIX_ALPHA,
    DEFAULT_MIXUP_ALPHA,
    DEFAULT_SWITCH_PROB,
)


def train_yaml_from_resolved(
    resolved: dict[str, Any],
    *,
    output_dir: str,
) -> dict[str, Any]:
    """Project a resolved train config into a strict, loadable YAML mapping.

    ``dump_resolved_train_config`` embeds dataset roots and recipe paths that
    ``load_train_config`` rejects. This keeps only catalog pins and job knobs,
    and redirects ``experiment.output_dir`` to the reproduce workspace.

    Args:
        resolved: ``training_runs.resolved_config`` mapping.
        output_dir: New output directory for the reproduce run.

    Returns:
        Mapping suitable for ``yaml.safe_dump`` + ``load_train_config``.

    Raises:
        ValueError: Required sections or pins are missing.
    """
    if not isinstance(resolved, dict):
        raise ValueError("resolved_config must be a mapping")

    model = resolved.get("model")
    if not isinstance(model, dict):
        raise ValueError("resolved_config.model must be a mapping")
    architecture = str(model.get("architecture") or "").strip().lower()
    if not architecture:
        raise ValueError("resolved_config.model.architecture is required")

    experiment_in = resolved.get("experiment") or {}
    if not isinstance(experiment_in, dict):
        raise ValueError("resolved_config.experiment must be a mapping")
    experiment = {
        "name": experiment_in.get("name") or "reproduce",
        "output_dir": str(output_dir),
        "seed": int(experiment_in.get("seed", 0)),
        "device": experiment_in.get("device") or "cpu",
        "deterministic": bool(experiment_in.get("deterministic", True)),
    }

    logging_in = resolved.get("logging") or {}
    if logging_in and not isinstance(logging_in, dict):
        raise ValueError("resolved_config.logging must be a mapping")
    logging = {
        "log_every_n_steps": int((logging_in or {}).get("log_every_n_steps", 50)),
        "save_best_only": bool((logging_in or {}).get("save_best_only", True)),
    }

    mlflow_in = resolved.get("mlflow")
    payload: dict[str, Any] = {
        "experiment": experiment,
        "model": _project_model(model, architecture=architecture),
        "data": _project_data(resolved.get("data"), architecture=architecture),
        "train": _project_train(resolved.get("train"), architecture=architecture),
        "logging": logging,
    }
    if isinstance(mlflow_in, dict) and "enabled" in mlflow_in:
        payload["mlflow"] = {"enabled": bool(mlflow_in["enabled"])}
    return payload


def _project_model(model: dict[str, Any], *, architecture: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "architecture": architecture,
        "variant": model.get("variant"),
        "pretrained": bool(model.get("pretrained", True)),
        "weights_path": model.get("weights_path"),
    }
    if architecture == "yolo":
        return {k: v for k, v in out.items() if v is not None or k == "weights_path"}
    out["num_classes"] = model.get("num_classes")
    freeze = model.get("freeze") or {}
    if not isinstance(freeze, dict):
        raise ValueError("resolved_config.model.freeze must be a mapping")
    out["freeze"] = {
        "backbone": bool(freeze.get("backbone", False)),
        "except_last_n": freeze.get("except_last_n"),
        "unfreeze_modules": list(freeze.get("unfreeze_modules") or []),
    }
    return out


def _project_dataset(raw: Any, *, role: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"resolved_config.data.{role} must be a mapping")
    dataset_id = raw.get("dataset_id")
    if not dataset_id:
        raise ValueError(f"resolved_config.data.{role}.dataset_id is required")
    split = raw.get("split") or ("train" if role == "train_dataset" else "val")
    return {"dataset_id": str(dataset_id), "split": str(split)}


def _project_data(raw: Any, *, architecture: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("resolved_config.data must be a mapping")
    if architecture == "yolo":
        dataset_id = raw.get("dataset_id")
        if not dataset_id:
            raise ValueError("resolved_config.data.dataset_id is required for YOLO")
        return {
            "dataset_id": str(dataset_id),
            "image_size": int(raw.get("image_size", 640)),
            "num_workers": int(raw.get("num_workers", 4)),
        }
    transforms = raw.get("transforms") or {}
    if not isinstance(transforms, dict):
        raise ValueError("resolved_config.data.transforms must be a mapping")
    name = transforms.get("name")
    version = transforms.get("version")
    if not name or not version:
        raise ValueError("resolved_config.data.transforms requires name and version")
    payload = {
        "train_dataset": _project_dataset(
            raw.get("train_dataset"), role="train_dataset"
        ),
        "val_dataset": _project_dataset(raw.get("val_dataset"), role="val_dataset"),
        "image_size": int(raw.get("image_size", 224)),
        "num_workers": int(raw.get("num_workers", 4)),
        "transforms": {"name": str(name), "version": str(version)},
    }
    selection = raw.get("selection")
    if isinstance(selection, dict):
        payload["selection"] = {
            "fraction": float(selection.get("fraction", 0.1)),
            "seed": int(selection.get("seed", 42)),
        }
    if raw.get("max_samples") is not None:
        payload["max_samples"] = int(raw["max_samples"])
    return payload


def _project_train(raw: Any, *, architecture: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("resolved_config.train must be a mapping")
    if architecture == "yolo":
        out: dict[str, Any] = {
            "epochs": int(raw.get("epochs", 1)),
            "batch_size": int(raw.get("batch_size", 16)),
            "amp": bool(raw.get("amp", True)),
        }
        if "mixed_precision" in raw and isinstance(raw["mixed_precision"], dict):
            out["mixed_precision"] = dict(raw["mixed_precision"])
        if "yolo_kwargs" in raw and isinstance(raw["yolo_kwargs"], dict):
            out["yolo_kwargs"] = dict(raw["yolo_kwargs"])
        return out

    optimizer = raw.get("optimizer") or {}
    if not isinstance(optimizer, dict):
        raise ValueError("resolved_config.train.optimizer must be a mapping")
    scheduler = raw.get("scheduler") or {}
    if not isinstance(scheduler, dict):
        raise ValueError("resolved_config.train.scheduler must be a mapping")
    out = {
        "epochs": int(raw.get("epochs", 1)),
        "batch_size": int(raw.get("batch_size", 64)),
        "optimizer": {
            "name": str(optimizer.get("name", "adamw")),
            "lr": float(optimizer.get("lr", 1e-3)),
            "weight_decay": float(optimizer.get("weight_decay", 1e-2)),
            "momentum": float(optimizer.get("momentum", 0.9)),
        },
        "scheduler": {k: v for k, v in scheduler.items() if v is not None},
        "loss": str(raw.get("loss", "cross_entropy")),
    }
    if "label_smoothing" in raw:
        out["label_smoothing"] = float(raw["label_smoothing"])
    mixing = raw.get("mixing")
    if isinstance(mixing, dict):
        out["mixing"] = {
            "mixup_alpha": float(mixing.get("mixup_alpha", DEFAULT_MIXUP_ALPHA)),
            "cutmix_alpha": float(mixing.get("cutmix_alpha", DEFAULT_CUTMIX_ALPHA)),
            "prob": float(mixing.get("prob", 0.0)),
            "switch_prob": float(mixing.get("switch_prob", DEFAULT_SWITCH_PROB)),
        }
    if "mixed_precision" in raw and isinstance(raw["mixed_precision"], dict):
        out["mixed_precision"] = dict(raw["mixed_precision"])
    elif "amp" in raw:
        out["amp"] = raw["amp"]
    if "grad_clip" in raw and isinstance(raw["grad_clip"], dict):
        out["grad_clip"] = dict(raw["grad_clip"])
    elif "grad_clip" in raw:
        out["grad_clip"] = raw["grad_clip"]
    early = raw.get("early_stopping")
    if isinstance(early, dict):
        out["early_stopping"] = {
            "patience": int(early.get("patience", 10)),
            "monitor": str(early.get("monitor", "val_accuracy")),
            "mode": str(early.get("mode", "max")),
        }
    return out
