"""Generate Markdown model cards from catalog lineage and shipped configs.

Catalog-backed cards (train/validate/CLI ``--id``) write under
``outputs/model_cards/<name>.md`` so refreshes do not dirty the git tree.
Shipped starter cards stay in ``docs/model_cards/``. Missing evaluations are
called out explicitly under Limitations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from models.db.repositories.datasets import DatasetNotFoundError, get_dataset_by_id
from models.db.repositories.evaluations import get_latest_evaluation
from models.db.repositories.models import ModelNotFoundError, get_model_by_id
from models.db.repositories.training_runs import (
    TrainingRunNotFoundError,
    get_training_run_for_model,
)
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.datasets import Dataset
from models.db.tables.evaluations import Evaluation
from models.db.tables.models import ModelRecord
from models.db.tables.training_runs import TrainingRun

_REPO_ROOT = Path(__file__).resolve().parents[1]
# Committed starter cards for the three shipped experiments.
SHIPPED_MODEL_CARDS_DIR = _REPO_ROOT / "docs" / "model_cards"
# Catalog refreshes land here (covered by the repo ``outputs/`` gitignore).
GENERATED_MODEL_CARDS_DIR = _REPO_ROOT / "outputs" / "model_cards"
DEFAULT_MODEL_CARDS_DIR = GENERATED_MODEL_CARDS_DIR

# Experiment name → shipped train YAML (used for committed starter cards).
SHIPPED_TRAIN_CONFIGS: dict[str, Path] = {
    "resnet50_cifar100_head_only": _REPO_ROOT
    / "configs"
    / "train"
    / "resnet50_cifar100.yml",
    "efficientnet_b0_tiny_imagenet": _REPO_ROOT
    / "configs"
    / "train"
    / "efficientnet_b0_tiny_imagenet.yml",
    "yolov8n_detection": _REPO_ROOT / "configs" / "train" / "yolov8n_coco_sample.yml",
}
# Experiment name → shipped similarity YAML (F5 image similarity search).
SHIPPED_SIMILARITY_CONFIGS: dict[str, Path] = {
    "efficientnet_b0_tiny_imagenet_similarity": _REPO_ROOT
    / "configs"
    / "similarity"
    / "efficientnet_b0_tiny_imagenet.yml",
}

_COMMON_LIMITS = (
    "CPU INT8 quantization is typically slower than fp32/GPU inference paths.",
    "TensorRT engine export is skipped when CUDA or TensorRT/`trtexec` is unavailable.",
)


@dataclass(frozen=True)
class ModelCardPaths:
    """Where a model card was written."""

    path: Path
    name: str


def model_cards_dir(base: Path | None = None) -> Path:
    """Return the model-cards output directory."""
    return Path(base) if base is not None else DEFAULT_MODEL_CARDS_DIR


def card_filename(name: str) -> str:
    """Sanitize a model name into a Markdown filename."""
    cleaned = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_") or "model"
    return f"{cleaned}.md"


def write_model_card(
    model_id: str,
    *,
    output_dir: Path | None = None,
) -> ModelCardPaths:
    """Build a model card from catalog rows and write ``outputs/model_cards/<name>.md``.

    Args:
        model_id: Catalog ``model_records`` UUID.
        output_dir: Optional override for the cards directory.

    Returns:
        Paths metadata for the written card.

    Raises:
        RuntimeError: Catalog database is disabled.
        ModelNotFoundError: Unknown ``model_id``.
        FileNotFoundError: Wrapped when the model row is missing.
    """
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "model cards require database.enabled=true "
            "(or unset DATABASE_ENABLED / enable configs/database.yml)."
        )

    with get_session(settings) as session:
        try:
            model = get_model_by_id(session, model_id)
        except ModelNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        train_run: TrainingRun | None
        try:
            train_run = get_training_run_for_model(session, model.id)
        except TrainingRunNotFoundError:
            train_run = None
        evaluation = get_latest_evaluation(session, model.id)
        datasets = _datasets_for_card(session, model, train_run)
        markdown = render_model_card(
            model=model,
            train_run=train_run,
            evaluation=evaluation,
            datasets=datasets,
        )
        name = model.name

    path = _write_card(name, markdown, output_dir=output_dir)
    return ModelCardPaths(path=path, name=name)


def write_shipped_model_cards(
    *,
    output_dir: Path | None = None,
) -> list[ModelCardPaths]:
    """Write starter cards for the shipped train and similarity configs.

    Used to keep ``docs/model_cards/`` populated before a local train/validate
    run. Catalog-backed ``write_model_card`` writes separately under
    ``outputs/model_cards/`` so job refreshes do not dirty tracked docs.
    """
    written: list[ModelCardPaths] = []
    target = Path(output_dir) if output_dir is not None else SHIPPED_MODEL_CARDS_DIR
    for name, config_path in SHIPPED_TRAIN_CONFIGS.items():
        markdown = render_shipped_config_card(name=name, config_path=config_path)
        path = _write_card(name, markdown, output_dir=target)
        written.append(ModelCardPaths(path=path, name=name))
    for name, config_path in SHIPPED_SIMILARITY_CONFIGS.items():
        payload = similarity_card_payload_from_config(config_path)
        path = write_similarity_card(name, payload, output_dir=target)
        written.append(ModelCardPaths(path=path, name=name))
    return written


def similarity_card_payload_from_config(config_path: Path) -> dict[str, Any]:
    """Read a shipped similarity YAML (and its optimize YAML) without the catalog.

    Args:
        config_path: ``configs/similarity/<name>.yml``.

    Returns:
        A ``similarity_metrics.json``-shaped payload with no metrics.
    """
    raw = yaml.safe_load(config_path.read_text()) or {}
    optimize_rel = str(raw.get("optimize_config") or "")
    optimize_path = _REPO_ROOT / optimize_rel
    optimize = yaml.safe_load(optimize_path.read_text()) or {}
    model = optimize.get("model") or {}
    quantization = optimize.get("quantization") or {}

    def _split(block: str) -> dict[str, Any]:
        data = raw.get(block) or {}
        dataset = data.get("dataset") or {}
        transforms = data.get("transforms") or {}
        return {
            "dataset_id": dataset.get("dataset_id"),
            "split": dataset.get("split"),
            "count": None,
            "recipe": f"{transforms.get('name')}@{transforms.get('version')}",
            "image_size": data.get("image_size"),
        }

    index = _split("index")
    return {
        "experiment": (raw.get("experiment") or {}).get("name"),
        "config_path": str(config_path.relative_to(_REPO_ROOT)),
        "optimize_config": optimize_rel,
        "embedder": {
            "architecture": model.get("architecture"),
            "variant": model.get("variant"),
            "num_classes": model.get("num_classes"),
            "model_uri": model.get("mlflow_model_uri")
            or (
                f"models:/{model['mlflow_model_name']} (latest, or --model-uri)"
                if model.get("mlflow_model_name")
                else None
            ),
            "layer": "backbone.avgpool",
            "quantization": quantization,
        },
        "embedding_dim": None,
        "index": index,
        "query": _split("query"),
        "preprocessing": {
            "recipe": index["recipe"],
            "input_size": index["image_size"],
        },
        "recall_at": (raw.get("metrics") or {}).get("recall_at", [1, 5]),
        "map_at": (raw.get("metrics") or {}).get("map_at", 10),
        "metrics": None,
    }


_SIMILARITY_METRIC_ROWS = (
    ("fp32", "FP32 index, FP32 queries"),
    ("int8", "INT8 index, INT8 queries"),
    ("int8_query_fp32_index", "FP32 index, INT8 queries"),
)


def render_similarity_card(name: str, payload: dict[str, Any]) -> str:
    """Render the similarity-search model card.

    Args:
        name: Experiment name (card title and filename).
        payload: ``similarity_metrics.json`` from a build, or
            ``similarity_card_payload_from_config`` for the starter card.

    Returns:
        Markdown text.
    """
    embedder = payload.get("embedder") or {}
    index = payload.get("index") or {}
    query = payload.get("query") or {}
    preprocessing = payload.get("preprocessing") or {}
    metrics = payload.get("metrics")
    recall_at = [int(k) for k in payload.get("recall_at") or []]
    map_at = int(payload.get("map_at") or 10)
    dim = payload.get("embedding_dim")

    lines = [f"# Model Card: {name}", ""]
    if metrics is None:
        lines.extend(
            [
                f"_Starter card from `{payload.get('config_path')}`. Build the "
                "index with `make similarity` (Part 1 checklist step 7b) to "
                "fill in the metrics._",
                "",
            ]
        )
    lines.extend(
        [
            "## Overview",
            "",
            "- **task:** image similarity search (k nearest gallery images)",
            f"- **embedder:** `{embedder.get('architecture')}` / "
            f"`{embedder.get('variant')}` penultimate layer "
            f"(`{embedder.get('layer')}`, pooled features before the classifier"
            + (f", {dim}-d)" if dim else ")"),
            f"- **embedder checkpoint:** `{embedder.get('model_uri')}`"
            + (
                f" (catalog id `{embedder['model_id']}`)"
                if embedder.get("model_id")
                else ""
            ),
            "- **index:** scikit-learn `NearestNeighbors` (brute force, cosine) "
            "over L2-normalised `float32` embeddings",
            f"- **embedder export:** `{payload.get('optimize_config')}` "
            "(ONNX FP32 and static INT8 graphs that output embeddings)",
            "",
            "## Intended use",
            "",
            "Return the Tiny ImageNet training images most similar to a query "
            "image. The API serves the index at `POST /api/v1/similar` (Parts "
            "2-4 plan, G14). Similarity is learnt from class labels, so "
            "neighbours share semantics (the same class), not exact near-"
            "duplicate structure.",
            "",
            "## Data",
            "",
            f"- **index (gallery):** dataset_id `{index.get('dataset_id')}`, "
            f"split `{index.get('split')}`"
            + (f", {index['count']} images" if index.get("count") else ""),
            f"- **queries:** dataset_id `{query.get('dataset_id')}`, "
            f"split `{query.get('split')}`"
            + (f", {query['count']} images" if query.get("count") else ""),
            "",
            "## Preprocessing",
            "",
            f"- **recipe:** `{preprocessing.get('recipe')}` at "
            f"{preprocessing.get('input_size')} px (the eval transform; queries "
            "must use the same one)",
            "",
            "## Metrics",
            "",
            "Relevance is the class label: a gallery image is relevant when it "
            "has the query's class. recall@k is the fraction of queries with a "
            f"relevant image in the top k; mAP@{map_at} averages "
            f"AP@{map_at} = sum(P@i * rel_i) / min({map_at}, relevant images).",
            "",
        ]
    )
    columns = [f"recall@{k}" for k in recall_at] + [f"mAP@{map_at}"]
    keys = [f"recall_at_{k}" for k in recall_at] + [f"map_at_{map_at}"]
    if metrics is None:
        lines.append(
            "- **Not built yet.** No retrieval metrics are recorded for this "
            "starter card."
        )
    else:
        lines.append("| embeddings | " + " | ".join(columns) + " |")
        lines.append("|---|" + "---:|" * len(columns))
        for key, label in _SIMILARITY_METRIC_ROWS:
            values = metrics.get(key)
            if not values:
                continue
            cells = [f"{float(values[metric]):.4f}" for metric in keys]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        if index.get("max_batches") or query.get("max_batches"):
            lines.append("")
            lines.append(
                "_Capped run (`max_batches`): these numbers cover a subset of "
                "the splits._"
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- INT8 embeddings lose accuracy on x86 CPUs without VNNI (AVX2 "
            "only), where ONNX Runtime's u8s8 kernels can saturate. With the "
            "same INT8 settings the EfficientNet-B0 classifier fell from 0.494 "
            "to 0.281 top-1 in the B4 sweep "
            "(`benchmarks/quant_sweep_efficientnet_b0_tiny_imagenet.md`). The "
            "gap was accepted; the metrics table reports it for embeddings.",
            "- Class labels as relevance undercount visually similar images "
            "from other classes and overcount dissimilar images of the same "
            "class.",
            "- Brute-force search is linear in the gallery size; fine for the "
            "~90k-image `train_fit` split, not for millions of images.",
            "- Rebuild the index whenever the embedder checkpoint changes: "
            "embeddings from different checkpoints are not comparable.",
            "",
            "## Lineage",
            "",
            f"- **similarity config:** `{payload.get('config_path')}`",
            f"- **optimize config:** `{payload.get('optimize_config')}`",
        ]
    )
    if embedder.get("optimize_run_id"):
        lines.append(f"- **optimize MLflow run:** `{embedder['optimize_run_id']}`")
    if payload.get("index_dir"):
        lines.append(f"- **index artifact:** `{payload['index_dir']}`")
    lines.append("")
    return "\n".join(lines)


def write_similarity_card(
    name: str,
    payload: dict[str, Any],
    *,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> Path:
    """Render and write the similarity model card.

    Args:
        name: Experiment name.
        payload: See ``render_similarity_card``.
        output_dir: Cards directory (default ``outputs/model_cards``).
        filename: Optional filename; defaults to ``<name>.md``.

    Returns:
        Path of the written card.
    """
    markdown = render_similarity_card(name, payload)
    if filename is None:
        return _write_card(name, markdown, output_dir=output_dir)
    directory = model_cards_dir(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(markdown)
    return path


def render_model_card(
    *,
    model: ModelRecord,
    train_run: TrainingRun | None,
    evaluation: Evaluation | None,
    datasets: list[Dataset],
) -> str:
    """Render Markdown for a catalog model."""
    resolved = dict(train_run.resolved_config or {}) if train_run else {}
    lines: list[str] = [
        f"# Model Card: {model.name}",
        "",
        f"_Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} from the "
        "operational catalog._",
        "",
        "## Overview",
        "",
        f"- **model_id:** `{model.id}`",
        f"- **architecture / variant:** `{model.architecture}` / `{model.variant}`",
        f"- **model_type:** `{model.model_type}`",
        f"- **status / alias:** `{model.status}` / `{model.alias or 'none'}`",
        f"- **artifact_uri:** `{model.artifact_uri}`",
    ]
    if model.artifact_file_id:
        lines.append(f"- **artifact_file_id:** `{model.artifact_file_id}`")
    if model.mlflow_model_uri:
        lines.append(f"- **mlflow_model_uri:** `{model.mlflow_model_uri}`")
    lines.extend(["", "## Intended use", "", _intended_use(model, resolved), ""])

    lines.extend(["## Training data", ""])
    if datasets:
        for ds in datasets:
            lines.append(
                f"- **{ds.slug}@{ds.version}** (`{ds.format}`): "
                f"`dataset_id={ds.id}`"
                + (
                    f", content_hash=`{ds.content_hash}`"
                    if ds.content_hash
                    else ", content_hash=unknown"
                )
            )
    else:
        lines.append("- No dataset lineage recorded on the model or training run.")
    lines.append("")

    lines.extend(["## Transforms", ""])
    transform = _transform_pin(resolved)
    if transform:
        lines.append(f"- **recipe:** `{transform[0]}@{transform[1]}`")
    elif (model.architecture or "").lower() == "yolo":
        lines.append(
            "- Detection jobs use the YOLO `data.yaml` pipeline "
            "(no Albumentations recipe pin)."
        )
    else:
        lines.append("- No transform recipe pin found in `resolved_config`.")
    lines.append("")

    train_metrics = model.metrics_json or (
        train_run.metrics_json if train_run else None
    )
    lines.extend(["## Training", ""])
    lines.extend(_amp_card_lines(train_metrics, resolved))
    lines.append("")

    lines.extend(["## Metrics", ""])
    lines.append("### Train")
    lines.append("")
    lines.extend(_metrics_bullets(train_metrics))
    lines.append("")
    lines.append("### Evaluation")
    lines.append("")
    if evaluation is None:
        lines.append(
            "- **No evaluation recorded.** Do not treat this checkpoint as "
            "`production_ready` until `make validate` writes a passing evaluation."
        )
    else:
        lines.append(
            f"- **evaluation_id:** `{evaluation.id}` "
            f"(stage=`{evaluation.stage}`, passed=`{evaluation.passed}`)"
        )
        if evaluation.dataset_id:
            lines.append(f"- **eval dataset_id:** `{evaluation.dataset_id}`")
        lines.extend(_metrics_bullets(evaluation.metrics_json))
    lines.append("")

    lines.extend(["## Limitations", ""])
    for item in _limitations(model, train_run, evaluation, resolved):
        lines.append(f"- {item}")
    lines.append("")

    lines.extend(["## Lineage", ""])
    if train_run is not None:
        lines.append(f"- **training_run_id:** `{train_run.id}`")
        lines.append(f"- **git_sha:** `{train_run.git_sha or 'unknown'}`")
        lines.append(f"- **git_dirty:** `{train_run.git_dirty}`")
        lines.append(f"- **reproducible:** `{train_run.reproducible}`")
        if train_run.source_run_id:
            lines.append(f"- **source_run_id:** `{train_run.source_run_id}`")
    else:
        lines.append("- No succeeded `training_run` linked to this model.")
    lines.append("")
    return "\n".join(lines)


def render_shipped_config_card(*, name: str, config_path: Path) -> str:
    """Render a starter card from a shipped train YAML (no catalog required)."""
    raw = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Train config root must be a mapping: {config_path}")
    model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    architecture = str(model.get("architecture") or "unknown")
    variant = str(model.get("variant") or "unknown")
    freeze = model.get("freeze") if isinstance(model.get("freeze"), dict) else {}
    transforms = (
        data.get("transforms") if isinstance(data.get("transforms"), dict) else {}
    )

    lines = [
        f"# Model Card: {name}",
        "",
        f"_Starter card from `{config_path.relative_to(_REPO_ROOT)}`. "
        "Re-run `python -m models.model_cli card --id <uuid>` after train/validate "
        "to refresh from catalog lineage._",
        "",
        "## Overview",
        "",
        f"- **architecture / variant:** `{architecture}` / `{variant}`",
        f"- **train config:** `{config_path.relative_to(_REPO_ROOT)}`",
        "",
        "## Intended use",
        "",
    ]
    if architecture == "yolo":
        lines.append(
            "Object detection on the COCO sample catalog dataset "
            "(`make dataset-seed` → `coco_sample@2`)."
        )
    else:
        lines.append(
            "Image classification for the challenge dataset pinned in the "
            "shipped train YAML. Promote only after a passing validate evaluation."
        )
    lines.extend(["", "## Training data", ""])
    if architecture == "yolo":
        lines.append(
            f"- **dataset_id pin:** `{data.get('dataset_id')}` "
            "(resolve slug/version via `make dataset-list`)."
        )
    else:
        train_ds = (
            data.get("train_dataset")
            if isinstance(data.get("train_dataset"), dict)
            else {}
        )
        val_ds = (
            data.get("val_dataset") if isinstance(data.get("val_dataset"), dict) else {}
        )
        lines.append(f"- **train dataset_id:** `{train_ds.get('dataset_id')}`")
        lines.append(f"- **val dataset_id:** `{val_ds.get('dataset_id')}`")
    lines.extend(["", "## Transforms", ""])
    if transforms.get("name") and transforms.get("version"):
        lines.append(f"- **recipe:** `{transforms['name']}@{transforms['version']}`")
    else:
        lines.append(
            "- Detection jobs use the YOLO `data.yaml` pipeline "
            "(no Albumentations recipe pin)."
        )
    lines.extend(["", "## Training", ""])
    train = raw.get("train") if isinstance(raw.get("train"), dict) else {}
    mixed = (
        train.get("mixed_precision")
        if isinstance(train.get("mixed_precision"), dict)
        else {}
    )
    if mixed:
        enabled = bool(mixed.get("enabled", True))
        dtype = mixed.get("dtype")
        lines.append(f"- **mixed_precision.enabled:** {enabled}")
        if dtype:
            lines.append(f"- **mixed_precision.dtype:** `{dtype}`")
        lines.append(
            "- Effective AMP dtype is recorded after `make train` "
            "(`amp_effective`, `amp_dtype_effective`)."
        )
    elif architecture == "yolo":
        lines.append(
            "- Detection AMP is forwarded to Ultralytics "
            f"(`amp={bool(train.get('amp', True))}`)."
        )
    else:
        lines.append("- No mixed-precision block in the shipped train YAML.")
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "### Train",
            "",
            "- Not recorded in this starter card (run `make train`).",
            "",
            "### Evaluation",
            "",
            "- **No evaluation recorded.** Do not treat this checkpoint as "
            "`production_ready` until `make validate` writes a passing evaluation.",
            "",
            "## Limitations",
            "",
        ]
    )
    for item in _COMMON_LIMITS:
        lines.append(f"- {item}")
    if freeze.get("backbone"):
        lines.append(
            "- Head-only fine-tune (`model.freeze.backbone: true`): backbone "
            "features stay frozen unless unfrozen later."
        )
    lines.append(
        "- Starter card only: catalog `model_id`, `training_run`, and evaluation "
        "rows are absent until you follow the documented train/validate path."
    )
    lines.extend(
        [
            "",
            "## Lineage",
            "",
            f"- **source config:** `{config_path.relative_to(_REPO_ROOT)}`",
            "",
        ]
    )
    return "\n".join(lines)


def maybe_write_model_card(model_id: str | None) -> Path | None:
    """Best-effort card write after train/validate (never raises to callers)."""
    if not model_id:
        return None
    try:
        return write_model_card(str(model_id)).path
    except Exception:
        return None


def _write_card(name: str, markdown: str, *, output_dir: Path | None) -> Path:
    directory = model_cards_dir(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / card_filename(name)
    path.write_text(markdown if markdown.endswith("\n") else markdown + "\n")
    return path


def _intended_use(model: ModelRecord, resolved: dict[str, Any]) -> str:
    if (model.model_type or "").startswith("object") or (
        model.architecture or ""
    ).lower() == "yolo":
        return (
            "Object detection for the registered YOLO dataset version. "
            "Use `load_model` / the detect API with a promoted alias only after "
            "a passing evaluation."
        )
    return (
        "Image classification for the registered dataset version scored at "
        "validate time. Use `load_model` with `production_ready` only when a "
        "passing evaluation exists."
    )


def _amp_card_lines(
    metrics: dict[str, Any] | None, resolved: dict[str, Any]
) -> list[str]:
    """Render effective mixed-precision settings for a catalog model card.

    Args:
        metrics: Train metrics stored on the model or training run.
        resolved: Resolved train config from the training run.

    Returns:
        Markdown bullet lines describing AMP.
    """
    lines: list[str] = []
    if metrics and "amp_effective" in metrics:
        lines.append(f"- **amp_effective:** {metrics['amp_effective']}")
        dtype = metrics.get("amp_dtype_effective")
        if dtype:
            lines.append(f"- **amp_dtype_effective:** `{dtype}`")
        else:
            lines.append("- **amp_dtype_effective:** none")
        return lines
    train = resolved.get("train") if isinstance(resolved.get("train"), dict) else {}
    mixed = (
        train.get("mixed_precision")
        if isinstance(train.get("mixed_precision"), dict)
        else {}
    )
    if mixed:
        lines.append(
            f"- **mixed_precision.enabled:** {bool(mixed.get('enabled', True))}"
        )
        if mixed.get("dtype"):
            lines.append(f"- **mixed_precision.dtype:** `{mixed['dtype']}`")
        lines.append("- Effective AMP settings were not recorded on this run.")
        return lines
    lines.append("- No mixed-precision settings recorded.")
    return lines


def _transform_pin(resolved: dict[str, Any]) -> tuple[str, str] | None:
    data = resolved.get("data")
    if not isinstance(data, dict):
        return None
    transforms = data.get("transforms")
    if not isinstance(transforms, dict):
        return None
    name = str(transforms.get("name") or "").strip()
    version = str(transforms.get("version") or "").strip()
    if name and version:
        return name, version
    return None


def _metrics_bullets(metrics: dict[str, Any] | None) -> list[str]:
    if not metrics:
        return ["- None recorded."]
    lines: list[str] = []
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, (dict, list)):
            lines.append(f"- **{key}:** `{value}`")
        else:
            lines.append(f"- **{key}:** {value}")
    return lines or ["- None recorded."]


def _limitations(
    model: ModelRecord,
    train_run: TrainingRun | None,
    evaluation: Evaluation | None,
    resolved: dict[str, Any],
) -> list[str]:
    items = list(_COMMON_LIMITS)
    model_cfg = resolved.get("model") if isinstance(resolved.get("model"), dict) else {}
    freeze = (
        model_cfg.get("freeze") if isinstance(model_cfg.get("freeze"), dict) else {}
    )
    if freeze.get("backbone"):
        items.append(
            "Head-only fine-tune (`freeze.backbone`): the backbone was frozen "
            "during training; expect weaker transfer if the domain shifts."
        )
    if evaluation is None:
        items.append(
            "Missing evaluation: release gates have not recorded a validate/"
            "A-B result for this model_id."
        )
    elif not evaluation.passed:
        items.append(
            "Latest evaluation did **not** pass; `production_ready` must not "
            "be set from this checkpoint."
        )
    if train_run is not None and not train_run.reproducible:
        items.append(
            "Training run marked `reproducible=false` (dirty tree and/or "
            "missing git SHA)."
        )
    if train_run is None:
        items.append("No linked training_run; recipe/dataset pins may be incomplete.")
    if model.status != "active":
        items.append(f"Model status is `{model.status}` (not active).")
    return items


def _datasets_for_card(
    session,
    model: ModelRecord,
    train_run: TrainingRun | None,
) -> list[Dataset]:
    ids: list[str] = []
    if model.dataset_id:
        ids.append(str(model.dataset_id))
    if train_run is not None:
        if train_run.train_dataset_id:
            ids.append(str(train_run.train_dataset_id))
        if train_run.val_dataset_id:
            ids.append(str(train_run.val_dataset_id))
        resolved = train_run.resolved_config or {}
        data = resolved.get("data") if isinstance(resolved, dict) else None
        if isinstance(data, dict):
            if data.get("dataset_id"):
                ids.append(str(data["dataset_id"]))
            for key in ("train_dataset", "val_dataset"):
                block = data.get(key)
                if isinstance(block, dict) and block.get("dataset_id"):
                    ids.append(str(block["dataset_id"]))
    seen: set[str] = set()
    rows: list[Dataset] = []
    for dataset_id in ids:
        if dataset_id in seen:
            continue
        seen.add(dataset_id)
        try:
            rows.append(get_dataset_by_id(session, dataset_id))
        except (DatasetNotFoundError, ValueError):
            continue
    return rows
