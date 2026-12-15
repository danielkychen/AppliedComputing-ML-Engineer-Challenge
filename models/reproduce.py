"""Reproduce a catalog training run from ``resolved_config``.

Example:
    uv run python -m models.reproduce --run-id <uuid>
    make reproduce RUN_ID=<uuid>
"""

from __future__ import annotations

import argparse
import json
import math
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from models.db.catalog_models import (
    attach_mlflow_mirror,
    register_trained_model,
    store_train_files,
)
from models.db.repositories.training_runs import (
    TrainingRunNotFoundError,
    get_training_run,
)
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.training_runs import TrainingRun
from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.stage_runs import log_and_register_train
from models.training.classifier_trainer import train_classifier
from models.training.config import DetectTrainConfig, TrainConfig, load_train_config
from models.training.git_state import GitState, inspect_git
from models.training.reproduce_config import train_yaml_from_resolved
from models.training.run_lineage import (
    fail_training_run,
    start_training_run,
    succeed_training_run,
)
from models.training.tracking import _final_classify_metrics, build_train_run_spec
from models.training.yolo_trainer import train_yolo

# CPU metric tolerance: bit-exact GPU tensors are not required.
DEFAULT_METRIC_ATOL = 1e-3
DEFAULT_METRIC_RTOL = 1e-3
REPORT_NAME = "reproduce_report.json"


@dataclass(frozen=True)
class MetricDiff:
    """One numeric metric that moved outside the reproduce tolerance."""

    key: str
    source: float
    reproduce: float
    delta: float
    atol: float
    rtol: float


@dataclass(frozen=True)
class ReproduceResult:
    """Outcome of a reproduce attempt."""

    source_run_id: str
    reproduce_run_id: str | None
    matched: bool
    git_sha_source: str | None
    git_sha_current: str | None
    allow_mismatch: bool
    metric_atol: float
    metric_rtol: float
    metrics_source: dict[str, Any]
    metrics_reproduce: dict[str, Any]
    diffs: list[MetricDiff]
    output_dir: str
    report_path: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable report payload."""
        return {
            "source_run_id": self.source_run_id,
            "reproduce_run_id": self.reproduce_run_id,
            "matched": self.matched,
            "git_sha_source": self.git_sha_source,
            "git_sha_current": self.git_sha_current,
            "allow_mismatch": self.allow_mismatch,
            "metric_tolerance": {"atol": self.metric_atol, "rtol": self.metric_rtol},
            "metrics_source": self.metrics_source,
            "metrics_reproduce": self.metrics_reproduce,
            "diffs": [asdict(diff) for diff in self.diffs],
            "output_dir": self.output_dir,
            "report_path": self.report_path,
        }


class GitShaMismatchError(RuntimeError):
    """Raised when the working tree SHA does not match the source run."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse reproduce CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Retrain from a catalog training_run.resolved_config and compare "
            f"metrics within CPU tolerance (atol={DEFAULT_METRIC_ATOL}, "
            f"rtol={DEFAULT_METRIC_RTOL})."
        )
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Source training_runs UUID to reproduce.",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Allow a different (or missing) git SHA than the source run.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow reproduce on a dirty git tree (stored as reproducible=false).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override reproduce output directory (default: <source>/reproduce_<id>).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_METRIC_ATOL,
        help=f"Absolute metric tolerance (default {DEFAULT_METRIC_ATOL}).",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_METRIC_RTOL,
        help=f"Relative metric tolerance (default {DEFAULT_METRIC_RTOL}).",
    )
    parser.add_argument(
        "--skip-mlflow",
        action="store_true",
        help="Skip MLflow logging for the reproduce train (catalog still updates).",
    )
    return parser.parse_args(argv)


def _require_catalog() -> None:
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "reproduce requires database.enabled=true "
            "(or unset DATABASE_ENABLED / enable configs/database.yml)."
        )


def _load_source_run(run_id: str) -> TrainingRun:
    with get_session() as session:
        try:
            run = get_training_run(session, run_id)
        except TrainingRunNotFoundError as exc:
            raise FileNotFoundError(str(exc)) from exc
        if run.status != "succeeded":
            raise ValueError(
                f"Source training run {run.id} status is {run.status!r}; "
                "only succeeded runs can be reproduced"
            )
        if not run.resolved_config:
            raise ValueError(f"Source training run {run.id} is missing resolved_config")
        # Detach fields used after the session closes.
        run.resolved_config = dict(run.resolved_config)
        run.metrics_json = dict(run.metrics_json or {})
        return run


def assert_git_matches_source(
    source: TrainingRun,
    git: GitState,
    *,
    allow_mismatch: bool,
) -> None:
    """Refuse when HEAD does not match the source run's recorded SHA.

    Args:
        source: Catalog training run being reproduced.
        git: Current working-tree identity.
        allow_mismatch: When True, skip the SHA gate.

    Raises:
        GitShaMismatchError: SHA missing or different and mismatch not allowed.
    """
    if allow_mismatch:
        return
    source_sha = source.git_sha
    if not source_sha:
        raise GitShaMismatchError(
            f"Source training run {source.id} has no git_sha; "
            "pass --allow-mismatch to reproduce anyway"
        )
    if not git.sha:
        raise GitShaMismatchError(
            f"Current tree has no git SHA (source={source_sha}); "
            "pass --allow-mismatch to reproduce anyway"
        )
    if git.sha != source_sha:
        raise GitShaMismatchError(
            f"Git SHA mismatch: source={source_sha} current={git.sha}. "
            "Checkout that commit or pass --allow-mismatch."
        )


def _flatten_numeric_metrics(
    metrics: dict[str, Any] | None, *, prefix: str = ""
) -> dict[str, float]:
    """Collect comparable numeric leaves from a metrics mapping."""
    out: dict[str, float] = {}
    if not metrics:
        return out
    for key, value in metrics.items():
        path = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                out[path] = number
            continue
        if isinstance(value, dict):
            out.update(_flatten_numeric_metrics(value, prefix=path))
    return out


def compare_metrics(
    source: dict[str, Any] | None,
    reproduce: dict[str, Any] | None,
    *,
    atol: float = DEFAULT_METRIC_ATOL,
    rtol: float = DEFAULT_METRIC_RTOL,
) -> list[MetricDiff]:
    """Compare numeric metrics; return diffs outside ``atol`` / ``rtol``.

    Keys present only on one side are reported as diffs (absent value is
    ``nan``). Shared keys use the absolute/relative tolerance band.
    """
    left = _flatten_numeric_metrics(source)
    right = _flatten_numeric_metrics(reproduce)
    diffs: list[MetricDiff] = []
    for key in sorted(set(left) - set(right)):
        diffs.append(
            MetricDiff(
                key=key,
                source=left[key],
                reproduce=float("nan"),
                delta=float("nan"),
                atol=atol,
                rtol=rtol,
            )
        )
    for key in sorted(set(right) - set(left)):
        diffs.append(
            MetricDiff(
                key=key,
                source=float("nan"),
                reproduce=right[key],
                delta=float("nan"),
                atol=atol,
                rtol=rtol,
            )
        )
    for key in sorted(set(left) & set(right)):
        src = left[key]
        got = right[key]
        delta = abs(got - src)
        tol = atol + rtol * abs(src)
        if delta > tol:
            diffs.append(
                MetricDiff(
                    key=key,
                    source=src,
                    reproduce=got,
                    delta=delta,
                    atol=atol,
                    rtol=rtol,
                )
            )
    return diffs


def _default_output_dir(source: TrainingRun) -> Path:
    resolved = source.resolved_config or {}
    experiment = resolved.get("experiment") if isinstance(resolved, dict) else None
    base = Path("models/artifacts/reproduce")
    if isinstance(experiment, dict) and experiment.get("output_dir"):
        base = Path(str(experiment["output_dir"])).parent / "reproduce"
    return base / f"{source.id}"


def _write_train_yaml(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _register_catalog_model(config: TrainConfig, summary: dict) -> dict:
    checkpoint = summary.get("best_checkpoint")
    if not checkpoint:
        return summary
    if isinstance(config, DetectTrainConfig):
        model_type = MODEL_TYPE_DETECTION
        dataset_id = config.data.dataset_id or None
        metrics = None
    else:
        model_type = MODEL_TYPE_CLASSIFICATION
        val = config.data.val_dataset
        dataset_id = val.dataset_id if val else None
        metrics = _final_classify_metrics(summary) or None
    row = register_trained_model(
        name=f"{config.experiment.name}_reproduce",
        model_type=model_type,
        artifact_uri=checkpoint,
        architecture=config.model.architecture,
        variant=config.model.variant,
        dataset_id=dataset_id,
        metrics=metrics,
        stage="train",
    )
    store_train_files(
        source_config=getattr(config, "source_path", None),
        output_dir=summary.get("output_dir"),
        checkpoint=checkpoint,
    )
    if row is None:
        return summary
    return {
        **summary,
        "model_id": str(row.id),
        "artifact_uri": row.artifact_uri,
    }


def _log_mlflow(config: TrainConfig, summary: dict) -> dict:
    tracking = log_and_register_train(build_train_run_spec(config, summary))
    enriched = {
        **summary,
        "mlflow_run_id": tracking.run_id,
        "mlflow_model_uri": tracking.model_uri,
        "mlflow_registered_name": tracking.registered_name,
        "mlflow_model_version": tracking.version,
    }
    model_id = summary.get("model_id")
    if model_id:
        attach_mlflow_mirror(
            model_id,
            mlflow_run_id=tracking.run_id,
            mlflow_model_uri=tracking.model_uri,
            registry_version=tracking.version,
        )
    return enriched


def _metrics_from_summary(
    config: TrainConfig, summary: dict[str, Any]
) -> dict[str, Any]:
    if isinstance(config, DetectTrainConfig):
        metrics = summary.get("metrics")
        return dict(metrics) if isinstance(metrics, dict) else {}
    return _final_classify_metrics(summary) or {}


def reproduce_training_run(
    run_id: str,
    *,
    allow_mismatch: bool = False,
    allow_dirty: bool = False,
    output_dir: str | Path | None = None,
    atol: float = DEFAULT_METRIC_ATOL,
    rtol: float = DEFAULT_METRIC_RTOL,
    skip_mlflow: bool = False,
    git: GitState | None = None,
) -> ReproduceResult:
    """Retrain from a source ``training_run`` and compare metrics.

    Args:
        run_id: Source training-run UUID.
        allow_mismatch: Permit a different git SHA than the source.
        allow_dirty: Permit a dirty working tree.
        output_dir: Optional reproduce artifact directory.
        atol: Absolute metric tolerance.
        rtol: Relative metric tolerance.
        skip_mlflow: Skip MLflow register for the reproduce train.
        git: Optional precomputed git state (tests).

    Returns:
        ``ReproduceResult`` including report path and metric diffs.

    Raises:
        GitShaMismatchError: SHA gate failed.
        FileNotFoundError: Source run missing.
        ValueError: Source run is not reproducible from catalog state.
        RuntimeError: Catalog disabled or dirty tree refused.
    """
    _require_catalog()
    source = _load_source_run(run_id)
    git_state = git if git is not None else inspect_git()
    assert_git_matches_source(source, git_state, allow_mismatch=allow_mismatch)
    if git_state.dirty and not allow_dirty:
        raise RuntimeError(
            "Refusing to reproduce on a dirty git tree. "
            "Commit changes or pass --allow-dirty."
        )

    out_dir = Path(output_dir) if output_dir else _default_output_dir(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = train_yaml_from_resolved(
        source.resolved_config or {},
        output_dir=str(out_dir),
    )
    config_path = _write_train_yaml(payload, out_dir / "reproduce_config.yml")
    config = load_train_config(config_path)

    reproducible = (not git_state.dirty) and git_state.sha is not None
    run = None
    summary: dict[str, Any] = {}
    try:
        run = start_training_run(
            config,
            git=git_state,
            reproducible=reproducible,
            source_run_id=source.id,
        )
        if isinstance(config, DetectTrainConfig):
            summary = train_yolo(config)
        else:
            summary = train_classifier(config)
        summary = _register_catalog_model(config, summary)
        if not skip_mlflow:
            try:
                summary = _log_mlflow(config, summary)
            except Exception as exc:  # noqa: BLE001 - telemetry must not hide train
                print(f"MLflow reproduce logging failed (continuing): {exc}")
        succeed_training_run(run, config, summary)
    except Exception as exc:
        fail_training_run(run, exc)
        raise

    metrics_source = dict(source.metrics_json or {})
    metrics_reproduce = _metrics_from_summary(config, summary)
    diffs = compare_metrics(metrics_source, metrics_reproduce, atol=atol, rtol=rtol)
    report = ReproduceResult(
        source_run_id=str(source.id),
        reproduce_run_id=str(run.id) if run is not None else None,
        matched=not diffs,
        git_sha_source=source.git_sha,
        git_sha_current=git_state.sha,
        allow_mismatch=allow_mismatch,
        metric_atol=atol,
        metric_rtol=rtol,
        metrics_source=metrics_source,
        metrics_reproduce=metrics_reproduce,
        diffs=diffs,
        output_dir=str(out_dir),
        report_path=str(out_dir / REPORT_NAME),
    )
    Path(report.report_path).write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry: reproduce a training run and print the comparison report."""
    args = parse_args(argv)
    try:
        result = reproduce_training_run(
            args.run_id,
            allow_mismatch=args.allow_mismatch,
            allow_dirty=args.allow_dirty,
            output_dir=args.output_dir,
            atol=args.atol,
            rtol=args.rtol,
            skip_mlflow=args.skip_mlflow,
        )
    except GitShaMismatchError as exc:
        print(f"ERROR: {exc}")
        return 1
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - surface traceback for train failures
        print(f"ERROR: reproduce failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

    print(f"Reproduce report: {result.report_path}")
    print(f"source_run_id={result.source_run_id}")
    print(f"reproduce_run_id={result.reproduce_run_id}")
    print(f"git source={result.git_sha_source} current={result.git_sha_current}")
    if result.matched:
        print(
            f"Metrics MATCH within atol={result.metric_atol} rtol={result.metric_rtol}"
        )
    else:
        print(
            f"Metrics DIFF ({len(result.diffs)}) outside "
            f"atol={result.metric_atol} rtol={result.metric_rtol}:"
        )
        for diff in result.diffs:
            print(
                f"  {diff.key}: source={diff.source} "
                f"reproduce={diff.reproduce} delta={diff.delta}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
