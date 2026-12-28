"""Build the similarity index: export embedder → embed splits → index → metrics.

One run of ``run_similarity``:

1. runs the embedder optimize config (ONNX FP32 + INT8 graphs that output
   penultimate-layer embeddings; logged as an ``optimize`` run, so the
   benchmarks report lists the embedder's size and latency);
2. embeds the gallery (``index``) and query splits with both graphs;
3. builds a cosine index per precision and scores recall@k / mAP@k;
4. saves the FP32 index with both graphs as one serving artifact
   (``<output_dir>/index/``), the metrics JSON and a model card;
5. logs a ``similarity`` MLflow run and the catalog job row.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from models.data.datasets import classification_sample_paths, resolve_dataset_root
from models.data.transforms import resolve_recipe_path
from models.job_lineage import persist_job_end, persist_job_resolved, persist_job_start
from models.mlflow_tracking.stage_runs import SimilarityRunSpec, log_similarity_run
from models.model_cards import write_similarity_card
from models.optimization.formats import (
    ONNX_FP32,
    ONNX_INT8,
    replace_directory,
    write_json,
)
from models.optimization.pipeline import run_optimize
from models.provenance import repo_relative
from models.serving_bundle import copy_onnx_bundle_file, preprocess_from_recipe
from models.serving_metadata import BUNDLE_FP32_NAME, BUNDLE_INT8_NAME
from models.similarity.config import SimilarityConfig
from models.similarity.embedder import EMBEDDING_OUTPUT_NAME, PENULTIMATE_NODE
from models.similarity.index import SimilarityIndex
from models.similarity.metrics import evaluate_retrieval
from models.training.git_state import GitState
from models.validation.classify_eval import build_eval_loader, collect_onnx_logits
from models.validation.config import ValidateEvalConfig

STAGE = "similarity"
METRICS_NAME = "similarity_metrics.json"
INDEX_DIRNAME = "index"
CARD_NAME = "model_card.md"
FP32 = "fp32"
INT8 = "int8"
# INT8 queries against the FP32 index: the serving case where only the query
# embedder is swapped for the faster graph.
INT8_QUERY_FP32_INDEX = "int8_query_fp32_index"
_GRAPH_NAMES = {FP32: BUNDLE_FP32_NAME, INT8: BUNDLE_INT8_NAME}


@dataclass(frozen=True)
class EmbeddedSplit:
    """Embeddings of one split from each embedder graph, in loader order."""

    labels: np.ndarray
    image_ids: list[str]
    class_names: list[str] | None
    embeddings: dict[str, np.ndarray]


def embed_split(
    eval_cfg: ValidateEvalConfig, graphs: Mapping[str, Path]
) -> EmbeddedSplit:
    """Embed every image of ``eval_cfg``'s split with each ONNX graph.

    Args:
        eval_cfg: Dataset, transforms and loader settings for the split.
        graphs: Precision name → embedder ONNX path.

    Returns:
        Labels, image ids, class names and one ``float32`` matrix per graph.
    """
    if not graphs:
        raise ValueError("embed_split needs at least one embedder graph")
    loader = build_eval_loader(eval_cfg)
    labels: np.ndarray | None = None
    embeddings: dict[str, np.ndarray] = {}
    for name, graph in graphs.items():
        # The embedder graph's only output is the embedding matrix.
        y_true, outputs = collect_onnx_logits(
            graph, loader, max_batches=eval_cfg.max_batches
        )
        if labels is not None and not np.array_equal(labels, y_true):
            raise RuntimeError("Eval loader order changed between embedder passes")
        labels = np.asarray(y_true, dtype=np.int64)
        embeddings[name] = np.asarray(outputs, dtype=np.float32)
    dataset = loader.dataset
    classes = getattr(dataset, "classes", None)
    count = len(next(iter(embeddings.values())))
    return EmbeddedSplit(
        labels=np.asarray(labels, dtype=np.int64),
        image_ids=_image_ids(eval_cfg, dataset, count),
        class_names=[str(name) for name in classes] if classes is not None else None,
        embeddings=embeddings,
    )


def _image_ids(eval_cfg: ValidateEvalConfig, dataset: Any, count: int) -> list[str]:
    """Stable ids: image paths relative to the dataset root, else split/index."""
    paths = classification_sample_paths(dataset)
    if paths is None:
        return [f"{eval_cfg.dataset.split}/{index}" for index in range(count)]
    spec = eval_cfg.dataset
    root = resolve_dataset_root(str(spec.name), spec.root).resolve()
    ids: list[str] = []
    for path in paths[:count]:
        resolved = path.resolve()
        ids.append(
            resolved.relative_to(root).as_posix()
            if resolved.is_relative_to(root)
            else resolved.as_posix()
        )
    return ids


def eval_preprocessing(eval_cfg: ValidateEvalConfig) -> dict[str, Any]:
    """Describe the eval transform in the serving-bundle ``metadata.json`` terms.

    Args:
        eval_cfg: Split settings whose transform recipe the embedder saw.

    Returns:
        Recipe pin, input size, resize, normalisation and tensor layout.
    """
    recipe_path = resolve_recipe_path(eval_cfg.transforms_recipe)
    recipe = yaml.safe_load(recipe_path.read_text()) or {}
    resize, normalize = preprocess_from_recipe(recipe, image_size=eval_cfg.image_size)
    name = eval_cfg.transforms_name or recipe.get("name")
    version = eval_cfg.transforms_version or recipe.get("version")
    return {
        "recipe": f"{name}@{version}",
        "input_size": int(eval_cfg.image_size),
        "resize": resize,
        "normalize": normalize,
        "color": "RGB",
        "layout": "NCHW",
        "dtype": "float32",
    }


def _embedder_identity(
    config: SimilarityConfig, optimize_summary: Mapping[str, Any]
) -> dict[str, Any]:
    model = config.optimize.model
    return {
        "architecture": model.architecture,
        "variant": model.variant,
        "num_classes": model.num_classes,
        "model_uri": optimize_summary.get("mlflow_model_uri"),
        "model_id": optimize_summary.get("source_model_id"),
        "weights_source": optimize_summary.get("weights_source"),
        "optimize_run_id": optimize_summary.get("mlflow_run_id"),
        "layer": f"backbone.{PENULTIMATE_NODE}",
        "input_name": "input",
        "output_name": EMBEDDING_OUTPUT_NAME,
        "graphs": dict(_GRAPH_NAMES),
        "quantization": config.optimize.quantization.to_manifest(),
    }


def _split_summary(eval_cfg: ValidateEvalConfig, split: EmbeddedSplit) -> dict:
    return {
        "dataset_id": eval_cfg.dataset.dataset_id,
        "dataset_name": eval_cfg.dataset.name,
        "split": eval_cfg.dataset.split,
        "count": int(split.labels.shape[0]),
        "max_batches": eval_cfg.max_batches,
    }


def score_precisions(
    gallery: EmbeddedSplit,
    queries: EmbeddedSplit,
    *,
    recall_ks: list[int],
    map_k: int,
    embedder: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
) -> tuple[SimilarityIndex, dict[str, dict[str, float]]]:
    """Build an index per precision and score the query split against it.

    Args:
        gallery: Embedded index split (``fp32`` and ``int8``).
        queries: Embedded query split (``fp32`` and ``int8``).
        recall_ks: recall@k cut-offs.
        map_k: mAP cut-off.
        embedder: Embedder identity stored in the index.
        preprocessing: Query preprocessing stored in the index.

    Returns:
        ``(fp32_index, metrics)`` where ``metrics`` maps ``fp32``, ``int8`` and
        ``int8_query_fp32_index`` to recall@k / mAP@k.
    """
    indexes = {
        name: SimilarityIndex.build(
            gallery.embeddings[name],
            gallery.labels,
            gallery.image_ids,
            class_names=gallery.class_names,
            embedder={**embedder, "precision": name},
            preprocessing=preprocessing,
        )
        for name in (FP32, INT8)
    }
    pairs = {
        FP32: (FP32, FP32),
        INT8: (INT8, INT8),
        INT8_QUERY_FP32_INDEX: (FP32, INT8),
    }
    metrics = {
        label: evaluate_retrieval(
            indexes[index_name],
            queries.embeddings[query_name],
            queries.labels,
            recall_ks=recall_ks,
            map_k=map_k,
        )
        for label, (index_name, query_name) in pairs.items()
    }
    return indexes[FP32], metrics


def flatten_similarity_metrics(
    metrics: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Flatten nested metrics to MLflow keys, plus the INT8 drop per metric.

    Args:
        metrics: Output of ``score_precisions``.

    Returns:
        e.g. ``fp32_recall_at_1``, ``int8_map_at_10``, ``int8_recall_at_1_drop``.
    """
    flat = {
        f"{precision}_{name}": float(value)
        for precision, values in metrics.items()
        for name, value in values.items()
    }
    for name, value in metrics[FP32].items():
        flat[f"int8_{name}_drop"] = float(value) - float(metrics[INT8][name])
    return flat


def save_index_artifact(
    index: SimilarityIndex, graphs: Mapping[str, Path], directory: Path
) -> Path:
    """Write the index files and both embedder graphs into one directory.

    Args:
        index: FP32 index.
        graphs: Precision name → source ONNX path.
        directory: Destination. An existing index is replaced only once the
            new one is complete, so a failed rebuild keeps the previous one.

    Returns:
        ``directory``.
    """

    def populate(staging: Path) -> None:
        index.save(staging)
        for name, source in graphs.items():
            copy_onnx_bundle_file(Path(source), staging / _GRAPH_NAMES[name])

    replace_directory(directory, populate)
    return directory


def run_similarity(
    config: SimilarityConfig,
    *,
    git: GitState | None = None,
    reproducible: bool | None = None,
    card_dir: Path | None = None,
) -> dict[str, Any]:
    """Build, score, save and log a similarity index.

    Args:
        config: Loaded similarity config.
        git: Git identity captured by the CLI gate.
        reproducible: Reproducibility flag from the CLI gate.
        card_dir: Optional extra directory for the model card (for example
            ``docs/model_cards``). The card is always written to the output
            directory.

    Returns:
        Summary with metrics, artifact paths and MLflow run ids.
    """
    output_dir = Path(config.experiment.output_dir)
    handle = persist_job_start(config, stage=STAGE, git=git, reproducible=reproducible)
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        optimize_summary = run_optimize(
            config.optimize, git=git, reproducible=reproducible
        )
        artifacts = optimize_summary["artifacts"]
        graphs = {FP32: Path(artifacts[ONNX_FP32]), INT8: Path(artifacts[ONNX_INT8])}
        embedder = _embedder_identity(config, optimize_summary)
        persist_job_resolved(handle, config, extra={"embedder": embedder})

        gallery = embed_split(config.index, graphs)
        queries = embed_split(config.query, graphs)
        preprocessing = eval_preprocessing(config.index)
        fp32_index, metrics = score_precisions(
            gallery,
            queries,
            recall_ks=config.metrics.recall_at,
            map_k=config.metrics.map_at,
            embedder=embedder,
            preprocessing=preprocessing,
        )
        index_dir = save_index_artifact(fp32_index, graphs, output_dir / INDEX_DIRNAME)
        payload = {
            "experiment": config.experiment.name,
            "config_path": (
                repo_relative(config.source_path) if config.source_path else None
            ),
            "optimize_config": repo_relative(config.optimize_config),
            "embedder": embedder,
            "embedding_dim": fp32_index.embedding_dim,
            "index": _split_summary(config.index, gallery),
            "query": _split_summary(config.query, queries),
            "preprocessing": preprocessing,
            "recall_at": list(config.metrics.recall_at),
            "map_at": config.metrics.map_at,
            "metrics": metrics,
            "index_dir": str(index_dir),
        }
        metrics_path = output_dir / METRICS_NAME
        write_json(metrics_path, payload)
        card_path = write_similarity_card(
            config.experiment.name, payload, output_dir=output_dir, filename=CARD_NAME
        )
        if card_dir is not None:
            write_similarity_card(config.experiment.name, payload, output_dir=card_dir)

        tracking = log_similarity_run(
            SimilarityRunSpec(
                experiment_name=config.experiment.name,
                architecture=embedder["architecture"],
                variant=embedder["variant"],
                params=_mlflow_params(config, payload),
                metrics={
                    **flatten_similarity_metrics(metrics),
                    "index_count": payload["index"]["count"],
                    "query_count": payload["query"]["count"],
                    "embedding_dim": fp32_index.embedding_dim,
                },
                artifacts=[
                    (metrics_path, "metrics"),
                    (card_path, "metrics"),
                    (index_dir, INDEX_DIRNAME),
                ],
                config_path=config.source_path,
                embedding_model_uri=embedder["model_uri"],
                source_run_id=embedder["optimize_run_id"],
                dataset_name=config.index.dataset.name,
                dataset_root=config.index.dataset.root,
                dataset_split=config.index.dataset.split,
            )
        )
        summary = {
            "output_dir": str(output_dir),
            "index_dir": str(index_dir),
            "metrics_path": str(metrics_path),
            "model_card": str(card_path),
            "metrics": metrics,
            "embedder": embedder,
            "optimize_mlflow_run_id": optimize_summary.get("mlflow_run_id"),
            "mlflow_run_id": tracking.run_id,
        }
        return summary
    except BaseException as exc:
        error = exc
        raise
    finally:
        persist_job_end(
            output_dir,
            handle=handle,
            summary=summary,
            error=error,
            artifact_roots=[output_dir],
        )


def _mlflow_params(config: SimilarityConfig, payload: Mapping[str, Any]) -> dict:
    return {
        "experiment": config.experiment.name,
        "optimize_config": str(config.optimize_config),
        "index_split": config.index.dataset.split,
        "index_dataset_id": config.index.dataset.dataset_id or "",
        "query_split": config.query.dataset.split,
        "query_dataset_id": config.query.dataset.dataset_id or "",
        "index_max_batches": config.index.max_batches or "",
        "query_max_batches": config.query.max_batches or "",
        "recall_at": ",".join(str(k) for k in config.metrics.recall_at),
        "map_at": config.metrics.map_at,
        "metric": "cosine",
        "transforms": payload["preprocessing"]["recipe"],
        "image_size": config.index.image_size,
    }
