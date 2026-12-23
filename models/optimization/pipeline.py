"""Orchestrate model optimization / export runs."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from models.job_lineage import persist_job_end, persist_job_resolved, persist_job_start
from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.resolve import (
    ResolvedCheckpoint,
    resolve_optimize_checkpoint,
)
from models.mlflow_tracking.stage_runs import (
    OptimizeRunSpec,
    flatten_export_file_latency_errors,
    flatten_export_file_metrics,
    log_optimize_run,
)
from models.optimization.benchmark import (
    collect_benchmark_environment,
    environment_mlflow_params,
)
from models.optimization.classify_export import export_classifier
from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    OptimizeConfig,
    load_optimize_config,
    quantization_mlflow_params,
)
from models.optimization.formats import ExportResult, onnx_artifact_files, write_json
from models.optimization.yolo_export import export_yolo
from models.training.git_state import GitState


def _calibration_manifest(config: OptimizeConfig) -> dict[str, Any]:
    if isinstance(config, ClassifyOptimizeConfig):
        dataset = config.calibration.dataset
        return {
            "dataset": (
                {
                    "name": dataset.name,
                    "root": dataset.root,
                    "split": dataset.split,
                }
                if dataset is not None
                else None
            ),
            "split": dataset.split if dataset is not None else None,
            "num_samples": config.calibration.num_samples,
            "seed": config.calibration.seed,
            "transforms_recipe": (
                f"{config.calibration.transforms_name}@"
                f"{config.calibration.transforms_version}"
                if config.calibration.transforms_name
                else config.calibration.transforms_recipe
            ),
        }
    dataset = config.calibration.dataset
    return {
        "yolo_data_yaml": config.calibration.yolo_data_yaml,
        "split": dataset.split if dataset is not None else None,
        "num_samples": config.calibration.num_samples,
        "seed": config.calibration.seed,
    }


def _write_manifest(
    export_dir: Path,
    config: OptimizeConfig,
    result: ExportResult,
    *,
    resolved: ResolvedCheckpoint | None = None,
    environment: dict[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` describing produced / skipped artifacts."""
    manifest = {
        "experiment": config.experiment.name,
        "source_checkpoint": result.source_checkpoint,
        "source_config": str(config.source_path) if config.source_path else None,
        "model_type": result.model_type,
        "variant": config.model.variant,
        "image_size": result.image_size,
        "batch_size": result.batch_size,
        "output": config.export.output,
        "requested_formats": list(config.export.formats),
        "artifacts": result.to_manifest_artifacts(),
        "skipped": result.skipped,
        "tensorrt": result.tensorrt,
        "calibration": _calibration_manifest(config),
        "quantization": config.quantization.to_manifest(),
        "benchmark": {
            "warmup": config.benchmark.warmup,
            "runs": config.benchmark.runs,
            "intra_op_threads": config.benchmark.intra_op_threads,
            "batch_sizes": list(config.benchmark.batch_sizes),
        },
        "environment": environment,
        "weights_resolution": (
            {
                "source": resolved.source,
                "weights_path": resolved.weights_path,
                "model_uri": resolved.model_uri,
                "source_run_id": resolved.source_run_id,
            }
            if resolved is not None
            else None
        ),
    }
    path = export_dir / "manifest.json"
    write_json(path, manifest)
    return path


def _apply_resolved_weights(
    config: OptimizeConfig, resolved: ResolvedCheckpoint
) -> OptimizeConfig:
    """Return config with ``model.weights_path`` set from resolution."""
    model = replace(config.model, weights_path=resolved.weights_path)
    return replace(config, model=model)


def _optimize_params(
    config: OptimizeConfig,
    resolved: ResolvedCheckpoint,
    *,
    export_dir: Path,
) -> dict:
    return {
        "experiment": config.experiment.name,
        "architecture": config.model.architecture,
        "variant": config.model.variant,
        "image_size": config.export.image_size,
        "batch_size": config.export.batch_size,
        "batch_sizes": ",".join(str(size) for size in config.benchmark.batch_sizes),
        "opset": config.export.opset,
        "formats": ",".join(config.export.formats),
        # logits or embeddings; the benchmarks report keeps embedder rows out
        # of the classifier accuracy join.
        "export_output": config.export.output,
        "weights_source": resolved.source,
        "mlflow_model_uri": resolved.model_uri or "",
        # Lets the benchmarks report key rows to a concrete export directory.
        "export_dir": str(export_dir.resolve()),
    }


def _dataset_tags(config: OptimizeConfig) -> dict[str, str | None]:
    if isinstance(config, ClassifyOptimizeConfig) and config.calibration.dataset:
        ds = config.calibration.dataset
        return {
            "dataset_name": ds.name,
            "dataset_root": ds.root,
            "dataset_split": ds.split,
        }
    if isinstance(config, DetectOptimizeConfig):
        return {
            "dataset_name": "yolo_data_yaml",
            "dataset_root": config.calibration.yolo_data_yaml,
            "dataset_split": "ultralytics",
        }
    return {
        "dataset_name": None,
        "dataset_root": None,
        "dataset_split": None,
    }


def _log_optimize_to_mlflow(
    config: OptimizeConfig,
    *,
    resolved: ResolvedCheckpoint,
    export_dir: Path,
    result: ExportResult,
    metrics_path: Path,
    manifest_path: Path,
    environment: dict[str, Any],
) -> dict[str, str] | None:
    model_type = (
        MODEL_TYPE_DETECTION
        if isinstance(config, DetectOptimizeConfig)
        else MODEL_TYPE_CLASSIFICATION
    )
    artifacts: list[tuple[Path, str | None]] = [
        (metrics_path, "metrics"),
        (manifest_path, "configs"),
    ]
    uploaded: set[Path] = set()
    for path in export_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix == ".engine":
            artifacts.append((path, "export"))
            uploaded.add(path.resolve())
            continue
        if path.suffix != ".onnx":
            continue
        for artifact in onnx_artifact_files(path):
            artifact_path = artifact.resolve()
            if artifact_path in uploaded or not artifact.is_file():
                continue
            uploaded.add(artifact_path)
            artifacts.append((artifact, "export"))
    opt_cfg = export_dir / "optimize_config.yml"
    if opt_cfg.is_file():
        artifacts.append((opt_cfg, "configs"))

    ds = _dataset_tags(config)
    params = {
        **_optimize_params(config, resolved, export_dir=export_dir),
        **quantization_mlflow_params(config.quantization),
        **environment_mlflow_params(environment),
        **flatten_export_file_latency_errors(result.metrics),
    }
    tracking = log_optimize_run(
        OptimizeRunSpec(
            experiment_name=config.experiment.name,
            model_type=model_type,
            architecture=config.model.architecture,
            variant=config.model.variant,
            params=params,
            metrics=flatten_export_file_metrics(result.metrics),
            artifacts=artifacts,
            source_run_id=resolved.source_run_id,
            config_path=config.source_path,
            candidate_model_uri=resolved.model_uri,
            dataset_name=ds["dataset_name"],
            dataset_root=ds["dataset_root"],
            dataset_split=ds["dataset_split"],
        ),
    )
    return {"mlflow_run_id": tracking.run_id}


def run_optimize(
    config: OptimizeConfig,
    *,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Execute an optimize config and write export artifacts.

    Args:
        config: Validated classify or detect optimize configuration.
        git: Optional git identity captured by the CLI gate.
        reproducible: Optional reproducibility flag from the CLI gate.

    Returns:
        Summary dict including artifact paths and skipped formats.
    """
    output_dir = Path(config.experiment.output_dir)
    export_dir = output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    handle = persist_job_start(
        config, stage="optimize", git=git, reproducible=reproducible
    )
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    resolved_weights: str | None = None

    try:
        if config.source_path is not None and config.source_path.exists():
            shutil.copy2(config.source_path, export_dir / "optimize_config.yml")

        resolved = resolve_optimize_checkpoint(
            weights_path=config.model.weights_path,
            download_dir=export_dir / "mlflow_ckpt",
            model_id=config.model.model_id,
            mlflow_model_uri=config.model.mlflow_model_uri,
            mlflow_model_name=config.model.mlflow_model_name,
            mlflow_model_version=config.model.mlflow_model_version,
            mlflow_model_alias=config.model.mlflow_model_alias,
        )
        config = _apply_resolved_weights(config, resolved)
        resolved_weights = resolved.weights_path
        persist_job_resolved(
            handle,
            config,
            extra={
                "weights_resolution": {
                    "source": resolved.source,
                    "weights_path": resolved.weights_path,
                    "model_uri": resolved.model_uri,
                    "source_run_id": resolved.source_run_id,
                    "model_id": resolved.model_id,
                }
            },
        )

        if isinstance(config, DetectOptimizeConfig):
            result = export_yolo(config)
        else:
            result = export_classifier(config)

        environment = collect_benchmark_environment()
        manifest_path = _write_manifest(
            export_dir,
            config,
            result,
            resolved=resolved,
            environment=environment,
        )
        metrics_path = export_dir / "export_metrics.json"
        write_json(metrics_path, result.metrics)

        summary = {
            "output_dir": str(output_dir),
            "export_dir": str(export_dir),
            "manifest": str(manifest_path),
            "export_metrics": str(metrics_path),
            "metrics": result.metrics,
            "artifacts": result.artifacts,
            "skipped": result.skipped,
            "weights_source": resolved.source,
            "resolved_weights_path": resolved.weights_path,
            "mlflow_model_uri": resolved.model_uri,
            "source_model_id": resolved.model_id,
        }

        mlflow_info = _log_optimize_to_mlflow(
            config,
            resolved=resolved,
            export_dir=export_dir,
            result=result,
            metrics_path=metrics_path,
            manifest_path=manifest_path,
            environment=environment,
        )
        if mlflow_info:
            summary.update(mlflow_info)
            print(f"MLflow optimize run logged: run_id={mlflow_info['mlflow_run_id']}")
        return summary
    except BaseException as exc:
        error = exc
        raise
    finally:
        extra = [resolved_weights] if resolved_weights else []
        persist_job_end(
            output_dir,
            handle=handle,
            summary=summary,
            error=error,
            artifact_roots=[export_dir],
            extra_files=extra,
        )


def optimize_from_path(
    config_path: str | Path,
    *,
    model_uri: str | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Load ``config_path`` and run optimization.

    Args:
        config_path: Optimize YAML path.
        model_uri: Optional ``models:/name/version`` override (CLI ``--model-uri``).
            Passed into config loading so a missing YAML ``weights_path`` cannot
            block the override.
        git: Optional git identity captured by the CLI gate.
        reproducible: Optional reproducibility flag from the CLI gate.
    """
    return run_optimize(
        load_optimize_config(config_path, model_uri=model_uri),
        git=git,
        reproducible=reproducible,
    )
