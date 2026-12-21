"""Export a self-contained ONNX serving bundle from the catalog.

The API must serve a model without MLflow, PyTorch, or the training catalog.
``export_serving_bundle`` copies the optimize FP32 and INT8 graphs for one
catalog model version and writes ``metadata.json`` next to them.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path
from typing import Any

import yaml

from models.data.transforms import resolve_recipe_version
from models.db.hashing import hash_local_file
from models.db.repositories.datasets import DatasetNotFoundError, get_dataset_by_id
from models.db.repositories.evaluations import get_latest_evaluation
from models.db.repositories.files import CatalogFileNotFoundError, get_file
from models.db.repositories.job_runs import list_job_runs
from models.db.repositories.models import (
    ModelNotFoundError,
    find_model_for_checkpoint,
    get_model_by_name_alias,
)
from models.db.repositories.training_runs import (
    TrainingRunNotFoundError,
    get_training_run_for_model,
)
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.datasets import Dataset
from models.db.tables.job_runs import JobRun
from models.db.tables.models import ModelRecord
from models.db.tables.training_runs import TrainingRun
from models.mlflow_tracking.lineage import ALIAS_PRODUCTION_READY
from models.optimization.formats import onnx_artifact_files, write_json

DEFAULT_OUTPUT_DIR = Path("serving/models")
FP32_EXPORT_NAME = "model.onnx"
INT8_EXPORT_NAME = "model_int8.onnx"
BUNDLE_FP32_NAME = "model_fp32.onnx"
BUNDLE_INT8_NAME = "model_int8.onnx"
METADATA_NAME = "metadata.json"
DEFAULT_FORMAT = "fp32"
YOLO_LETTERBOX_FILL = 114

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


class ServingBundleError(RuntimeError):
    """Raised when a serving bundle cannot be built from the catalog."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m models.serving_bundle``.

    Args:
        argv: Optional argument list. Defaults to ``sys.argv``.

    Returns:
        Parsed namespace with ``model``, ``version``, and ``output_dir``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Copy optimize ONNX exports for one catalog model version and write "
            "a serving bundle under serving/models/<name>/<version>/."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Catalog model name (MODEL= for make serving-bundle).",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Registry version. Defaults to the production_ready alias.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Bundle root directory. Defaults to serving/models.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build one serving bundle and print the destination path.

    Args:
        argv: Optional CLI arguments.

    Returns:
        Process exit code. ``0`` on success, ``1`` on a catalog or file error.
    """
    args = parse_args(argv)
    try:
        bundle_dir = export_serving_bundle(
            args.model,
            version=args.version,
            output_dir=args.output_dir,
        )
    except (ServingBundleError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Serving bundle failed: {exc}")
        return 1
    print(f"Wrote serving bundle to {bundle_dir}")
    return 0


def export_serving_bundle(
    model_name: str,
    *,
    version: str | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Copy optimize exports and write metadata for one catalog model.

    Args:
        model_name: Catalog ``model_records.name``.
        version: Optional registry version. When omitted, the
            ``production_ready`` alias is used.
        output_dir: Directory that will contain ``<name>/<version>/``.

    Returns:
        Path to the written bundle directory.

    Raises:
        ServingBundleError: Catalog, export, or metadata inputs are missing.
        RuntimeError: The catalog database is disabled.
    """
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "Serving bundle export requires database.enabled=true "
            "(Postgres catalog is the alias source of truth)."
        )

    with get_session(settings) as session:
        model = _resolve_model(session, model_name, version)
        dataset = _dataset_for_model(session, model)
        training_run = _training_run_for_model(session, model)
        optimize_run = _require_job_run(session, model, stage="optimize")
        validate_run = _find_job_run(session, model, stage="validate")
        validate_metrics = _validate_metrics(session, model, validate_run)
        class_labels = _class_labels(dataset, training_run, validate_run)
        preprocess = _eval_preprocess(
            session, model, training_run, validate_run, optimize_run
        )
        fp32_src, int8_src = _locate_optimize_exports(optimize_run)

        bundle_version = _bundle_version(model, version)
        bundle_dir = Path(output_dir) / model.name / bundle_version
        metadata = {
            "name": model.name,
            "version": bundle_version,
            "task": model.model_type,
            "class_labels": class_labels,
            "input_size": preprocess["input_size"],
            "resize": preprocess["resize"],
            "normalize": preprocess["normalize"],
            "default_format": DEFAULT_FORMAT,
            "formats": ["fp32", "int8"],
            "model_id": str(model.id),
            "training_run_id": str(training_run.id),
            "optimize_run_id": str(optimize_run.id),
            "validate_metrics": validate_metrics,
        }
        validate_metadata(metadata)
        _write_bundle_atomically(bundle_dir, fp32_src, int8_src, metadata)
    return bundle_dir.resolve()


def validate_metadata(payload: dict[str, Any]) -> None:
    """Check that ``payload`` matches the serving-bundle metadata schema.

    Args:
        payload: Parsed ``metadata.json`` mapping.

    Raises:
        ServingBundleError: A required field is missing or has the wrong type.
    """
    if not isinstance(payload, dict):
        raise ServingBundleError("metadata.json must be a JSON object")
    missing = [key for key in METADATA_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ServingBundleError(
            "metadata.json is missing required key(s): " + ", ".join(missing)
        )
    task = payload["task"]
    if task not in METADATA_TASKS:
        raise ServingBundleError(f"metadata.json task is unsupported: {task!r}")
    labels = payload["class_labels"]
    if not isinstance(labels, list) or not labels:
        raise ServingBundleError("metadata.json class_labels must be a non-empty list")
    if any(not isinstance(item, str) or not item for item in labels):
        raise ServingBundleError("metadata.json class_labels must be non-empty strings")
    input_size = payload["input_size"]
    if not isinstance(input_size, int) or input_size < 1:
        raise ServingBundleError("metadata.json input_size must be a positive integer")
    resize = payload["resize"]
    if not isinstance(resize, dict):
        raise ServingBundleError("metadata.json resize must be an object")
    for key in ("height", "width"):
        value = resize.get(key)
        if not isinstance(value, int) or value < 1:
            raise ServingBundleError(
                f"metadata.json resize.{key} must be a positive integer"
            )
    normalize = payload["normalize"]
    if not isinstance(normalize, dict):
        raise ServingBundleError("metadata.json normalize must be an object")
    for key in ("mean", "std"):
        values = normalize.get(key)
        if not isinstance(values, list) or len(values) != 3:
            raise ServingBundleError(
                f"metadata.json normalize.{key} must be a list of 3 numbers"
            )
        if any(not isinstance(item, (int, float)) for item in values):
            raise ServingBundleError(
                f"metadata.json normalize.{key} must contain numbers"
            )
    if payload["default_format"] not in METADATA_FORMATS:
        raise ServingBundleError(
            "metadata.json default_format is unsupported: "
            f"{payload['default_format']!r}"
        )
    for key in ("model_id", "training_run_id", "optimize_run_id"):
        value = payload[key]
        if not isinstance(value, str) or not value:
            raise ServingBundleError(f"metadata.json {key} must be a non-empty string")
    if not isinstance(payload["validate_metrics"], dict):
        raise ServingBundleError("metadata.json validate_metrics must be an object")


def _resolve_model(session, name: str, version: str | None) -> ModelRecord:
    """Load the catalog row for ``name`` and optional registry version."""
    cleaned = name.strip()
    if not cleaned:
        raise ServingBundleError("model name is required")
    try:
        if version is None or str(version).strip() == "":
            return get_model_by_name_alias(session, cleaned, ALIAS_PRODUCTION_READY)
        row = find_model_for_checkpoint(
            session, name=cleaned, registry_version=str(version).strip()
        )
        if row is None:
            raise ModelNotFoundError(
                f"Model not found: name={cleaned!r} version={version!r}"
            )
        return row
    except ModelNotFoundError as exc:
        raise ServingBundleError(str(exc)) from exc


def _bundle_version(model: ModelRecord, requested: str | None) -> str:
    """Return the directory version for a catalog model."""
    if requested is not None and str(requested).strip():
        return str(requested).strip()
    if model.registry_version:
        return str(model.registry_version)
    return "1"


def _dataset_for_model(session, model: ModelRecord) -> Dataset:
    """Return the catalog dataset linked to ``model``."""
    if model.dataset_id is None:
        raise ServingBundleError(
            f"Catalog model {model.name!r} has no dataset_id; cannot read class labels"
        )
    try:
        return get_dataset_by_id(session, model.dataset_id)
    except DatasetNotFoundError as exc:
        raise ServingBundleError(str(exc)) from exc


def _training_run_for_model(session, model: ModelRecord) -> TrainingRun:
    """Return the succeeded training run that produced ``model``."""
    try:
        return get_training_run_for_model(session, model.id)
    except TrainingRunNotFoundError as exc:
        raise ServingBundleError(str(exc)) from exc


def _find_job_run(session, model: ModelRecord, *, stage: str) -> JobRun | None:
    """Return the newest succeeded job run for ``model`` at ``stage``."""
    for run in list_job_runs(session, stage=stage, status="succeeded", limit=1000):
        if _job_matches_model(run, model):
            return run
    return None


def _require_job_run(session, model: ModelRecord, *, stage: str) -> JobRun:
    """Return a matching job run or raise ``ServingBundleError``."""
    run = _find_job_run(session, model, stage=stage)
    if run is None:
        raise ServingBundleError(
            f"No succeeded {stage} job run found for model {model.name!r} "
            f"(model_id={model.id})"
        )
    return run


def _job_matches_model(run: JobRun, model: ModelRecord) -> bool:
    """Return True when a later-job row belongs to ``model``."""
    if run.model_id is not None and str(run.model_id) == str(model.id):
        return True
    resolved = run.resolved_config or {}
    weights = resolved.get("weights_resolution")
    weight_model_id = ""
    if isinstance(weights, dict):
        weight_model_id = str(weights.get("model_id") or "")
    if weight_model_id == str(model.id):
        return True
    model_cfg = resolved.get("model") if isinstance(resolved.get("model"), dict) else {}
    weight_uri = ""
    if isinstance(weights, dict):
        weight_uri = str(weights.get("model_uri") or "")
    uri_candidates = {
        str(model_cfg.get("mlflow_model_uri") or ""),
        weight_uri,
    }
    concrete_uri = ""
    if model.name and model.registry_version:
        concrete_uri = f"models:/{model.name}/{model.registry_version}"
    if model.mlflow_model_uri and model.mlflow_model_uri in uri_candidates:
        return True
    if concrete_uri and concrete_uri in uri_candidates:
        return True
    cfg_name = str(model_cfg.get("mlflow_model_name") or "")
    cfg_version = str(model_cfg.get("mlflow_model_version") or "")
    if cfg_name and cfg_name == model.name:
        # Name-only optimize configs are common. Do not treat them as a match
        # for a versioned catalog row, or a newer run can overwrite this bundle.
        if cfg_version and model.registry_version:
            return cfg_version == str(model.registry_version)
        if not model.registry_version and not cfg_version:
            return True
        return False
    return False


def _validate_metrics(
    session,
    model: ModelRecord,
    validate_run: JobRun | None,
) -> dict[str, Any]:
    """Collect validate metrics from the evaluation catalog or job run."""
    evaluation = get_latest_evaluation(session, model.id)
    if evaluation is not None and evaluation.metrics_json:
        return _unwrap_validate_metrics(evaluation.metrics_json)
    if validate_run is not None and validate_run.metrics_json:
        return _unwrap_validate_metrics(validate_run.metrics_json)
    if model.metrics_json:
        return dict(model.metrics_json)
    return {}


def _unwrap_validate_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the nested validate ``metrics`` object when the catalog stored one."""
    nested = payload.get("metrics")
    if isinstance(nested, dict):
        return dict(nested)
    return dict(payload)


def _class_labels(
    dataset: Dataset,
    training_run: TrainingRun,
    validate_run: JobRun | None,
) -> list[str]:
    """Read class labels from the dataset root or a stored YOLO data YAML."""
    root = Path(dataset.root_uri)
    if dataset.format == "yolo":
        yaml_path = _yolo_data_yaml(dataset, training_run, validate_run)
        return _yolo_class_labels(yaml_path)
    if dataset.format == "image_folder":
        return _image_folder_labels(root)
    if dataset.format == "tiny_imagenet":
        return _tiny_imagenet_labels(root)
    if dataset.format == "cifar100":
        return _cifar100_labels(root)
    raise ServingBundleError(f"Unsupported dataset format {dataset.format!r}")


def _yolo_data_yaml(
    dataset: Dataset,
    training_run: TrainingRun,
    validate_run: JobRun | None,
) -> Path:
    """Resolve a YOLO ``data.yaml`` from the dataset root or job lineage."""
    root = Path(dataset.root_uri)
    yaml_name = root if root.suffix.lower() in {".yml", ".yaml"} else root / "data.yaml"
    candidates = [yaml_name]
    for run in (validate_run, training_run):
        if run is None:
            continue
        resolved = getattr(run, "resolved_config", None) or {}
        data = resolved.get("data") if isinstance(resolved.get("data"), dict) else {}
        eval_cfg = (
            resolved.get("eval") if isinstance(resolved.get("eval"), dict) else {}
        )
        for raw in (data.get("yolo_data_yaml"), eval_cfg.get("yolo_data_yaml")):
            if raw:
                candidates.append(Path(str(raw)))
    for path in candidates:
        if path.is_file():
            return path
    raise ServingBundleError(
        f"YOLO data YAML not found for dataset {dataset.slug!r} at {root}"
    )


def _yolo_class_labels(data_yaml: Path) -> list[str]:
    """Return class names from an Ultralytics ``data.yaml``."""
    raw = yaml.safe_load(data_yaml.read_text())
    if not isinstance(raw, dict):
        raise ServingBundleError(f"YOLO data YAML must be a mapping: {data_yaml}")
    names = raw.get("names")
    if isinstance(names, dict):
        try:
            ordered = [names[key] for key in sorted(names, key=lambda item: int(item))]
        except (TypeError, ValueError) as exc:
            raise ServingBundleError(
                f"YOLO data YAML names keys must be integers: {data_yaml}"
            ) from exc
        labels = [str(item) for item in ordered]
    elif isinstance(names, list):
        labels = [str(item) for item in names]
    else:
        raise ServingBundleError(f"YOLO data YAML is missing names: {data_yaml}")
    if not labels:
        raise ServingBundleError(f"YOLO data YAML has no class names: {data_yaml}")
    return labels


def _image_folder_labels(root: Path) -> list[str]:
    """Return sorted class directory names for an image-folder dataset."""
    if not root.is_dir():
        raise ServingBundleError(f"Image-folder dataset root not found: {root}")
    labels = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not labels:
        raise ServingBundleError(f"No class folders under image-folder root {root}")
    return labels


def _tiny_imagenet_labels(root: Path) -> list[str]:
    """Return Tiny ImageNet class ids in the same order as training."""
    train_dir = root / "train"
    if train_dir.is_dir():
        labels = sorted(
            path.name
            for path in train_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        if labels:
            return labels
    wnids_path = root / "wnids.txt"
    if not wnids_path.is_file():
        raise ServingBundleError(f"Tiny ImageNet labels not found under {root}")
    labels = sorted(
        line.strip() for line in wnids_path.read_text().splitlines() if line.strip()
    )
    if not labels:
        raise ServingBundleError(f"wnids.txt is empty: {wnids_path}")
    return labels


def _cifar100_labels(root: Path) -> list[str]:
    """Return CIFAR-100 fine labels from the extracted dataset meta file."""
    meta_path = root / "meta"
    nested = root / "cifar-100-python" / "meta"
    for candidate in (meta_path, nested):
        if candidate.is_file():
            with candidate.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            names = (
                payload.get("fine_label_names") if isinstance(payload, dict) else None
            )
            if isinstance(names, list) and names:
                return [str(item) for item in names]
    raise ServingBundleError(f"CIFAR-100 class labels not found under {root}")


def _eval_preprocess(
    session,
    model: ModelRecord,
    training_run: TrainingRun,
    validate_run: JobRun | None,
    optimize_run: JobRun,
) -> dict[str, Any]:
    """Build resize and normalisation values from the eval transform recipe."""
    image_size = _eval_image_size(training_run, validate_run, optimize_run)
    if model.model_type == "object_detection":
        return {
            "input_size": image_size,
            "resize": {
                "mode": "letterbox",
                "height": image_size,
                "width": image_size,
                "fill": YOLO_LETTERBOX_FILL,
            },
            "normalize": {
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "max_pixel_value": 255.0,
            },
        }

    recipe = _load_eval_recipe(session, training_run, validate_run)
    resize, normalize = _preprocess_from_recipe(recipe, image_size=image_size)
    return {
        "input_size": image_size,
        "resize": resize,
        "normalize": normalize,
    }


def _eval_image_size(
    training_run: TrainingRun,
    validate_run: JobRun | None,
    optimize_run: JobRun,
) -> int:
    """Pick the eval input size from validate, optimize, then train configs."""
    validate_resolved = (
        validate_run.resolved_config if validate_run is not None else None
    )
    for resolved in (
        validate_resolved,
        optimize_run.resolved_config,
        training_run.resolved_config,
    ):
        size = _image_size_from_resolved(resolved)
        if size is not None:
            return size
    raise ServingBundleError("Could not determine eval input size from catalog runs")


def _image_size_from_resolved(resolved: dict[str, Any] | None) -> int | None:
    """Read ``image_size`` from a resolved train, optimize, or validate config."""
    if not isinstance(resolved, dict):
        return None
    for key in ("eval", "export", "data"):
        block = resolved.get(key)
        if isinstance(block, dict) and block.get("image_size") is not None:
            try:
                size = int(block["image_size"])
            except (TypeError, ValueError):
                continue
            if size > 0:
                return size
    return None


def _load_eval_recipe(
    session,
    training_run: TrainingRun,
    validate_run: JobRun | None,
) -> dict[str, Any]:
    """Load the classification eval transform recipe YAML as a mapping."""
    paths: list[Path] = []
    if validate_run is not None:
        paths.extend(_recipe_paths_from_job(session, validate_run))
    if training_run.recipe_file_id is not None:
        try:
            stored = get_file(session, training_run.recipe_file_id)
        except CatalogFileNotFoundError:
            stored = None
        if stored is not None:
            paths.append(Path(stored.uri))
    resolved = training_run.resolved_config or {}
    data = resolved.get("data") if isinstance(resolved.get("data"), dict) else {}
    transforms = (
        data.get("transforms") if isinstance(data.get("transforms"), dict) else {}
    )
    recipe_path = transforms.get("recipe_path")
    if recipe_path:
        paths.append(Path(str(recipe_path)))
    name = str(transforms.get("name") or "")
    version = str(transforms.get("version") or "")
    if name and version:
        try:
            paths.append(resolve_recipe_version(name, version))
        except ValueError:
            pass
    for path in paths:
        if path.is_file():
            raw = yaml.safe_load(path.read_text())
            if isinstance(raw, dict):
                return raw
    raise ServingBundleError(
        "Could not load the classification eval transform recipe from catalog lineage"
    )


def _recipe_paths_from_job(session, run: JobRun) -> list[Path]:
    """Collect recipe file paths stored on a validate (or optimize) job run."""
    paths: list[Path] = []
    if run.recipe_file_id is not None:
        try:
            stored = get_file(session, run.recipe_file_id)
        except CatalogFileNotFoundError:
            stored = None
        if stored is not None:
            paths.append(Path(stored.uri))
    resolved = run.resolved_config or {}
    eval_cfg = resolved.get("eval") if isinstance(resolved.get("eval"), dict) else {}
    recipe = eval_cfg.get("transforms_recipe")
    if recipe:
        paths.append(Path(str(recipe)))
    name = str(eval_cfg.get("transforms_name") or "")
    version = str(eval_cfg.get("transforms_version") or "")
    if name and version:
        try:
            paths.append(resolve_recipe_version(name, version))
        except ValueError:
            pass
    return paths


def _preprocess_from_recipe(
    recipe: dict[str, Any],
    *,
    image_size: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract resize and Normalize values from a recipe ``val`` pipeline."""
    steps = recipe.get("val")
    if not isinstance(steps, list):
        raise ServingBundleError("Eval transform recipe is missing a val pipeline")
    resize: dict[str, Any] | None = None
    normalize: dict[str, Any] | None = None
    top_normalize = (
        recipe.get("normalize") if isinstance(recipe.get("normalize"), dict) else {}
    )
    for step in steps:
        if not isinstance(step, dict) or len(step) != 1:
            continue
        op_name, params = next(iter(step.items()))
        params = params if isinstance(params, dict) else {}
        if op_name == "Resize":
            height = _recipe_int(params.get("height"), image_size)
            width = _recipe_int(params.get("width"), image_size)
            resize = {"mode": "resize", "height": height, "width": width}
        elif op_name == "Normalize":
            mean = params.get("mean", top_normalize.get("mean"))
            std = params.get("std", top_normalize.get("std"))
            max_pixel = params.get("max_pixel_value", 255.0)
            normalize = {
                "mean": [float(item) for item in mean],
                "std": [float(item) for item in std],
                "max_pixel_value": float(max_pixel),
            }
    if resize is None:
        resize = {"mode": "resize", "height": image_size, "width": image_size}
    if normalize is None and top_normalize.get("mean") and top_normalize.get("std"):
        normalize = {
            "mean": [float(item) for item in top_normalize["mean"]],
            "std": [float(item) for item in top_normalize["std"]],
            "max_pixel_value": 255.0,
        }
    if normalize is None:
        raise ServingBundleError("Eval transform recipe is missing Normalize values")
    return resize, normalize


def _recipe_int(value: Any, image_size: int) -> int:
    """Resolve a recipe size that may be ``$IMAGE_SIZE``."""
    if value in (None, "$IMAGE_SIZE"):
        return image_size
    return int(value)


def _locate_optimize_exports(optimize_run: JobRun) -> tuple[Path, Path]:
    """Find FP32 and INT8 ONNX graphs for an optimize job run."""
    search_dirs = _optimize_search_dirs(optimize_run)
    fp32 = _resolve_export_with_sidecars(optimize_run, FP32_EXPORT_NAME, search_dirs)
    int8 = _resolve_export_with_sidecars(optimize_run, INT8_EXPORT_NAME, search_dirs)
    return fp32, int8


def _resolve_export_with_sidecars(
    optimize_run: JobRun,
    filename: str,
    search_dirs: list[Path],
) -> Path:
    """Return a hash-checked graph whose external-data files still match."""
    local = _resolve_export_file(optimize_run, filename, search_dirs)
    sidecar_error = _sidecar_mismatch(optimize_run, local)
    if sidecar_error is None:
        return local
    downloaded = _download_export_if_possible(optimize_run, filename)
    expected = _cataloged_export_hash(optimize_run, filename)
    if (
        downloaded is not None
        and downloaded.is_file()
        and _hash_matches(downloaded, expected)
        and _sidecar_mismatch(optimize_run, downloaded) is None
    ):
        return downloaded
    raise sidecar_error


def _resolve_export_file(
    optimize_run: JobRun,
    filename: str,
    search_dirs: list[Path],
) -> Path:
    """Return a hash-checked export path, downloading from MLflow if needed."""
    local = _find_export_file(optimize_run, filename, search_dirs)
    expected = _cataloged_export_hash(optimize_run, filename)
    if local is not None and _hash_matches(local, expected):
        return local
    downloaded = _download_export_if_possible(optimize_run, filename)
    if (
        downloaded is not None
        and downloaded.is_file()
        and _hash_matches(downloaded, expected)
    ):
        return downloaded
    cataloged_path = _cataloged_export_path(optimize_run, filename)
    if (
        expected
        and cataloged_path is not None
        and cataloged_path.is_file()
        and not _hash_matches(cataloged_path, expected)
    ):
        raise ServingBundleError(
            f"Optimize export {filename} at {cataloged_path} does not match "
            f"cataloged sha256 {expected} for run {optimize_run.id}"
        )
    raise ServingBundleError(f"Optimize run {optimize_run.id} is missing {filename}")


def _optimize_search_dirs(optimize_run: JobRun) -> list[Path]:
    """Return local directories that may hold optimize export files."""
    dirs: list[Path] = []
    resolved = optimize_run.resolved_config or {}
    experiment = (
        resolved.get("experiment")
        if isinstance(resolved.get("experiment"), dict)
        else {}
    )
    output_dir = experiment.get("output_dir")
    if output_dir:
        root = Path(str(output_dir))
        dirs.extend([root / "export", root])
    for record in optimize_run.artifact_hashes or []:
        uri = record.get("uri")
        if not uri:
            continue
        path = Path(uri)
        if path.is_file():
            dirs.append(path.parent)
    unique: list[Path] = []
    seen: set[Path] = set()
    for directory in dirs:
        resolved_dir = directory.resolve() if directory.exists() else directory
        if resolved_dir in seen:
            continue
        seen.add(resolved_dir)
        unique.append(directory)
    return unique


def _find_export_file(
    optimize_run: JobRun,
    filename: str,
    search_dirs: list[Path],
) -> Path | None:
    """Locate ``filename`` from cataloged artifact URIs or search directories.

    Prefer a cataloged URI that still matches its recorded SHA-256. When that
    path is missing or stale, still accept a copy under the run output
    directory when the cataloged hash matches. A cataloged hash keeps
    overwritten shared exports fail-closed.
    """
    expected = _cataloged_export_hash(optimize_run, filename)
    for record in optimize_run.artifact_hashes or []:
        uri = record.get("uri")
        if not uri or Path(uri).name != filename:
            continue
        path = Path(uri)
        record_hash = str(record.get("sha256") or "") or None
        if path.is_file() and _hash_matches(path, record_hash):
            return path
    for directory in search_dirs:
        candidate = directory / filename
        if not candidate.is_file():
            continue
        if expected is not None and not _hash_matches(candidate, expected):
            continue
        return candidate
    return None


def _cataloged_export_hash(optimize_run: JobRun, filename: str) -> str | None:
    """Return the cataloged SHA-256 for ``filename``, if the job recorded one."""
    for record in optimize_run.artifact_hashes or []:
        uri = record.get("uri")
        if uri and Path(uri).name == filename and record.get("sha256"):
            return str(record["sha256"])
    return None


def _cataloged_export_path(optimize_run: JobRun, filename: str) -> Path | None:
    """Return the cataloged URI for ``filename``, if the job recorded one."""
    for record in optimize_run.artifact_hashes or []:
        uri = record.get("uri")
        if uri and Path(uri).name == filename:
            return Path(uri)
    return None


def _hash_matches(path: Path, expected: str | None) -> bool:
    """Return True when ``path`` exists and matches ``expected`` when set."""
    if not path.is_file():
        return False
    if not expected:
        return True
    return hash_local_file(path).sha256 == expected


def _sidecar_mismatch(optimize_run: JobRun, graph: Path) -> ServingBundleError | None:
    """Return an error when a graph sidecar is missing or hash-mismatched."""
    for sidecar in onnx_artifact_files(graph)[1:]:
        if not sidecar.is_file():
            return ServingBundleError(
                f"ONNX external data file missing for {graph}: {sidecar}"
            )
        expected = _cataloged_export_hash(optimize_run, sidecar.name)
        if expected and not _hash_matches(sidecar, expected):
            return ServingBundleError(
                f"Optimize export {sidecar.name} at {sidecar} does not match "
                f"cataloged sha256 {expected} for run {optimize_run.id}"
            )
    return None


def _download_export_if_possible(optimize_run: JobRun, filename: str) -> Path | None:
    """Download an optimize export from MLflow when a run id is present."""
    if not optimize_run.mlflow_run_id:
        return None
    try:
        from models.validation.artifacts import download_export_artifact

        dest = Path("serving") / ".mlflow_exports" / str(optimize_run.mlflow_run_id)
        return download_export_artifact(
            optimize_run.mlflow_run_id,
            filename,
            dst_dir=dest,
        )
    except Exception:
        return None


def _copy_onnx_bundle_file(source: Path, destination: Path) -> None:
    """Copy an ONNX graph and any external-data sidecars into the bundle."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    for sidecar in onnx_artifact_files(source)[1:]:
        if not sidecar.is_file():
            raise ServingBundleError(
                f"ONNX external data file missing for {source}: {sidecar}"
            )
        shutil.copy2(sidecar, destination.parent / sidecar.name)


def _write_bundle_atomically(
    bundle_dir: Path,
    fp32_src: Path,
    int8_src: Path,
    metadata: dict[str, Any],
) -> None:
    """Write a complete bundle in a staging directory, then replace the target."""
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = bundle_dir.parent / f".{bundle_dir.name}.staging"
    backup = bundle_dir.parent / f".{bundle_dir.name}.bak"
    # A crash between the two renames leaves the previous bundle only in backup.
    if backup.exists() and not bundle_dir.exists():
        backup.rename(bundle_dir)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        _copy_onnx_bundle_file(fp32_src, staging / BUNDLE_FP32_NAME)
        _copy_onnx_bundle_file(int8_src, staging / BUNDLE_INT8_NAME)
        write_json(staging / METADATA_NAME, metadata)
        if bundle_dir.exists():
            if backup.exists():
                shutil.rmtree(backup)
            bundle_dir.rename(backup)
        staging.rename(bundle_dir)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup.exists() and not bundle_dir.exists():
            backup.rename(bundle_dir)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
