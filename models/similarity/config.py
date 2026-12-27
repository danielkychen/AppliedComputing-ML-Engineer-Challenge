"""Load and validate similarity-index build YAMLs (``configs/similarity/``).

A similarity config names an optimize config that exports the embedder
(``export.output: embeddings`` with ``onnx`` and ``onnx_int8``). The model
identity, checkpoint resolution and INT8 settings live there, so the
``--model-uri`` override reaches the optimize step unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.job_config import optional_mapping, reject_eval_keys, reject_unknown_keys
from models.optimization.config import ClassifyOptimizeConfig, load_optimize_config
from models.optimization.formats import EXPORT_OUTPUT_EMBEDDINGS, ONNX, ONNX_INT8
from models.similarity.metrics import DEFAULT_MAP_K, DEFAULT_RECALL_KS
from models.training.config import _reject_disabled_mlflow
from models.validation.config import ValidateEvalConfig
from models.validation.drift_config import _parse_eval

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOP_LEVEL_KEYS = frozenset(
    {"experiment", "optimize_config", "index", "query", "metrics", "mlflow"}
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir"})
_METRICS_KEYS = frozenset({"recall_at", "map_at"})
_MLFLOW_KEYS = frozenset({"enabled"})
_REQUIRED_FORMATS = (ONNX, ONNX_INT8)


@dataclass
class SimilarityExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str


@dataclass
class SimilarityMetricsConfig:
    """Retrieval cut-offs."""

    recall_at: list[int] = field(default_factory=lambda: list(DEFAULT_RECALL_KS))
    map_at: int = DEFAULT_MAP_K


@dataclass
class SimilarityConfig:
    """Parsed similarity-index build configuration.

    Attributes:
        experiment: Run name and output directory.
        optimize_config: Path of the embedder optimize YAML.
        optimize: That YAML, loaded (with any ``--model-uri`` override).
        index: Gallery split that is embedded and indexed (``train_fit``).
        query: Split whose images query the index (official ``val``).
        metrics: recall@k / mAP@k cut-offs.
        source_path: This YAML.
    """

    experiment: SimilarityExperimentConfig
    optimize_config: Path
    optimize: ClassifyOptimizeConfig
    index: ValidateEvalConfig
    query: ValidateEvalConfig
    metrics: SimilarityMetricsConfig = field(default_factory=SimilarityMetricsConfig)
    source_path: Path | None = None


def _require_mapping(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return raw


def _reject_similarity_keys(raw: dict[str, Any]) -> None:
    """Reject unknown keys before any catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    for block in ("index", "query"):
        mapping = optional_mapping(raw, block, path="config")
        if mapping is not None:
            reject_eval_keys(mapping, detection=False, path=block)
    metrics = optional_mapping(raw, "metrics", path="config")
    if metrics is not None:
        reject_unknown_keys(metrics, _METRICS_KEYS, path="metrics")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


def _positive_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer, got {value!r}")
    return value


def _parse_metrics(raw: Any) -> SimilarityMetricsConfig:
    if raw is None:
        return SimilarityMetricsConfig()
    data = _require_mapping(raw, "metrics")
    recall_raw = data.get("recall_at", list(DEFAULT_RECALL_KS))
    if not isinstance(recall_raw, list) or not recall_raw:
        raise ValueError("metrics.recall_at must be a non-empty list")
    recall_at = sorted(
        {_positive_int(item, field="metrics.recall_at[]") for item in recall_raw}
    )
    map_at = _positive_int(data.get("map_at", DEFAULT_MAP_K), field="metrics.map_at")
    return SimilarityMetricsConfig(recall_at=recall_at, map_at=map_at)


def repo_relative(path: Path) -> str:
    """Return ``path`` relative to the repo root, or unchanged if outside it.

    Args:
        path: Config path to show in the metrics JSON and model card.

    Returns:
        A POSIX path that doesn't reveal where the repo is checked out.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(_REPO_ROOT):
        return resolved.relative_to(_REPO_ROOT).as_posix()
    return str(path)


def _resolve_optimize_path(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("optimize_config must be a path to an optimize YAML")
    path = Path(value.strip())
    if not path.is_absolute() and not path.exists():
        path = _REPO_ROOT / path
    return path.resolve()


def _check_embedder_export(optimize: Any, path: Path) -> ClassifyOptimizeConfig:
    if not isinstance(optimize, ClassifyOptimizeConfig):
        raise ValueError(f"optimize_config {path} must export a classifier")
    if optimize.export.output != EXPORT_OUTPUT_EMBEDDINGS:
        raise ValueError(f"optimize_config {path} must set export.output: embeddings")
    missing = [fmt for fmt in _REQUIRED_FORMATS if fmt not in optimize.export.formats]
    if missing:
        raise ValueError(
            f"optimize_config {path} export.formats must include {missing}"
        )
    return optimize


def _same_split(first: ValidateEvalConfig, second: ValidateEvalConfig) -> bool:
    a, b = first.dataset, second.dataset
    same_data = (a.dataset_id or a.root) == (b.dataset_id or b.root)
    return same_data and a.split == b.split


def load_similarity_config(
    path: str | Path, *, model_uri: str | None = None
) -> SimilarityConfig:
    """Load a similarity YAML and the embedder optimize YAML it names.

    Args:
        path: Path to a YAML under ``configs/similarity/``.
        model_uri: Optional ``models:/name/version`` override for the
            embedder checkpoint (CLI ``--model-uri``).

    Returns:
        ``SimilarityConfig``.

    Raises:
        ValueError: Unknown keys, an optimize config that does not export
            embeddings, or index and query blocks that disagree.
    """
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text())
    data = _require_mapping(raw, "similarity config")
    _reject_disabled_mlflow(data)
    _reject_similarity_keys(data)

    exp_raw = _require_mapping(data.get("experiment"), "experiment")
    experiment = SimilarityExperimentConfig(
        name=str(exp_raw.get("name") or config_path.stem),
        output_dir=str(
            exp_raw.get("output_dir") or f"models/artifacts/{config_path.stem}"
        ),
    )
    optimize_path = _resolve_optimize_path(data.get("optimize_config"))
    optimize = _check_embedder_export(
        load_optimize_config(optimize_path, model_uri=model_uri), optimize_path
    )
    index = _parse_eval(data.get("index"), "index")
    query = _parse_eval(data.get("query"), "query")
    if (index.transforms_recipe, index.image_size) != (
        query.transforms_recipe,
        query.image_size,
    ):
        raise ValueError("index and query must use the same transforms and image_size")
    if index.image_size != optimize.export.image_size:
        raise ValueError(
            f"index.image_size {index.image_size} must match the embedder "
            f"export.image_size {optimize.export.image_size}"
        )
    if _same_split(index, query):
        raise ValueError("index and query must be different splits")

    return SimilarityConfig(
        experiment=experiment,
        optimize_config=optimize_path,
        optimize=optimize,
        index=index,
        query=query,
        metrics=_parse_metrics(data.get("metrics")),
        source_path=config_path,
    )
