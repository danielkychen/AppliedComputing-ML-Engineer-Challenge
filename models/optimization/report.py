"""Aggregate MLflow optimize metrics into a cross-model benchmarks report.

Also lists the retrieval metrics of the newest similarity-index build per
experiment (``stage=similarity``).
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.mlflow_tracking.lineage import (
    ALIAS_PRODUCTION_READY,
    MODEL_TYPE_DETECTION,
    STAGE_OPTIMIZE,
    STAGE_SIMILARITY,
    STAGE_TRAIN,
    STAGE_VALIDATE,
)
from models.mlflow_tracking.search import RunSummary, search_runs_by_stage
from models.mlflow_tracking.settings import MlflowSettings
from models.optimization.benchmark import environment_from_mlflow_params
from models.optimization.formats import EXPORT_OUTPUT_LOGITS, write_json
from models.provenance import (
    Provenance,
    format_duration,
    load_provenance,
    repo_relative,
    short_sha,
)

_SCALAR_METRIC_KEYS = ("size_mb", "latency_ms_cpu", "latency_ms_gpu", "batch_size")
_CPU_STAT_KEYS = (
    "cpu_p50",
    "cpu_p90",
    "cpu_p99",
    "cpu_mean",
    "cpu_std",
    "cpu_throughput_ips",
)
_GPU_STAT_KEYS = (
    "gpu_p50",
    "gpu_p90",
    "gpu_p99",
    "gpu_mean",
    "gpu_std",
    "gpu_throughput_ips",
)
_METRIC_KEYS = _SCALAR_METRIC_KEYS + _CPU_STAT_KEYS + _GPU_STAT_KEYS
_METRIC_SUFFIXES = tuple(
    sorted((f"__{key}" for key in _METRIC_KEYS), key=len, reverse=True)
)
_BATCH_STEM_RE = re.compile(r"^(?P<stem>.+)__b(?P<batch>[1-9]\d*)$")
_OPTIMIZE_TO_VALIDATE_ARTIFACT = {
    "pytorch": "pytorch",
    "model.onnx": "onnx",
    "model_int8.onnx": "onnx_int8",
}
_TOP1_ACCURACY_BUDGET = 0.01
_MAP50_95_ACCURACY_BUDGET = 0.02
_FP32_ONNX = "model.onnx"
_INT8_ONNX = "model_int8.onnx"
# Similarity runs log ``<precision>_<metric>``; rows in report order.
_SIMILARITY_PRECISIONS = (
    ("fp32", "FP32"),
    ("int8", "INT8"),
    ("int8_query_fp32_index", "INT8 query, FP32 index"),
)


@dataclass(frozen=True)
class BenchmarkRow:
    """One artifact row in the aggregated report."""

    experiment: str
    model_type: str
    variant: str
    artifact: str
    export_dir: str
    image_size: int | None
    batch_size: int | None
    size_mb: float | None
    latency_ms_cpu: float | None
    latency_ms_gpu: float | None
    p50: float | None = None
    p90: float | None = None
    p99: float | None = None
    mean: float | None = None
    std: float | None = None
    throughput_ips: float | None = None
    latency_error: str | None = None
    run_id: str | None = None
    model_uri: str | None = None
    source: str = "mlflow"
    top1: float | None = None
    map50_95: float | None = None
    delta_vs_pytorch: float | None = None
    output: str = EXPORT_OUTPUT_LOGITS
    model_id: str | None = None
    validate_run_id: str | None = None


@dataclass(frozen=True)
class SimilarityRow:
    """Retrieval metrics of one similarity-index build (newest per experiment)."""

    experiment: str
    variant: str
    embedding_model_uri: str | None
    index_split: str | None
    index_count: int | None
    query_split: str | None
    query_count: int | None
    embedding_dim: int | None
    recall_at: list[int]
    map_at: int
    metrics: dict[str, float]
    run_id: str


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def metric_stem_to_artifact(stem: str) -> str:
    """Invert ``filename.replace('.', '_')`` used when logging export metrics."""
    if stem.endswith("_onnx"):
        return f"{stem[: -len('_onnx')]}.onnx"
    if stem.endswith("_engine"):
        return f"{stem[: -len('_engine')]}.engine"
    return stem


def _primary_benchmark_batch(params: dict[str, Any]) -> int | None:
    """Return the batch size that was actually timed for unbatched rows.

    Prefers ``batch_sizes`` (the A3 benchmark sweep) over ``batch_size``
    (``export.batch_size``), which may differ from the timed batch.
    """
    raw_sizes = params.get("batch_sizes")
    if raw_sizes not in (None, ""):
        first = str(raw_sizes).split(",")[0].strip()
        parsed = _optional_int(first)
        if parsed is not None:
            return parsed
    return _optional_int(params.get("batch_size"))


def _split_batch_stem(stem: str) -> tuple[str, int | None]:
    """Split ``model_onnx__b8`` into ``(model_onnx, 8)`` when present."""
    match = _BATCH_STEM_RE.match(stem)
    if match is None:
        return stem, None
    return match.group("stem"), int(match.group("batch"))


def _artifacts_from_flat_metrics(
    metrics: dict[str, float],
) -> tuple[dict[str, dict[str, float]], dict[tuple[str, int], dict[str, float]]]:
    """Group flat metrics into primary artifacts and per-batch entries.

    Returns:
        ``(legacy_files, batched_files)`` where ``legacy_files`` uses
        unprefixed stems and ``batched_files`` is keyed by
        ``(artifact, batch_size)``.
    """
    files: dict[str, dict[str, float]] = {}
    batched: dict[tuple[str, int], dict[str, float]] = {}
    for key, value in metrics.items():
        matched_suffix = next(
            (suffix for suffix in _METRIC_SUFFIXES if key.endswith(suffix)),
            None,
        )
        if matched_suffix is None:
            continue
        stem = key[: -len(matched_suffix)]
        metric_name = matched_suffix[2:]  # strip leading __
        base_stem, batch_size = _split_batch_stem(stem)
        artifact = metric_stem_to_artifact(base_stem)
        if batch_size is None:
            files.setdefault(artifact, {})[metric_name] = float(value)
        else:
            batched.setdefault((artifact, batch_size), {})[metric_name] = float(value)
    return files, batched


def rows_from_optimize_run(run: RunSummary) -> list[BenchmarkRow]:
    """Build benchmark rows from one MLflow optimize ``RunSummary``."""
    files, batched = _artifacts_from_flat_metrics(run.metrics)
    if not files and not batched:
        return []

    params = run.params
    tags = run.tags
    experiment = (
        params.get("experiment")
        or (run.run_name or "").removesuffix("_optimize")
        or run.run_id
    )
    export_dir = params.get("export_dir") or ""
    if export_dir:
        try:
            export_dir = repo_relative(Path(export_dir).resolve())
        except OSError:
            pass

    # Prefer architecture (efficientnet/resnet/yolo) over lineage model_type
    # (classification/object_detection) for the comparison "model" column.
    model_type = tags.get("architecture") or params.get("architecture") or ""
    variant = tags.get("variant") or params.get("variant") or ""
    model_uri = (
        tags.get("candidate_model_uri") or params.get("mlflow_model_uri") or None
    )
    if model_uri == "":
        model_uri = None

    batched_artifacts = {artifact for artifact, _batch in batched}

    def _make_row(
        artifact: str,
        entry: dict[str, float],
        *,
        batch_size: int | None,
        latency_error: str | None,
    ) -> BenchmarkRow:
        p50 = _optional_float(entry.get("cpu_p50"))
        latency_ms_cpu = _optional_float(entry.get("latency_ms_cpu"))
        if p50 is None:
            p50 = latency_ms_cpu
        if latency_ms_cpu is None:
            latency_ms_cpu = p50
        return BenchmarkRow(
            experiment=str(experiment),
            model_type=str(model_type),
            variant=str(variant),
            artifact=artifact,
            export_dir=export_dir,
            image_size=_optional_int(params.get("image_size")),
            batch_size=batch_size,
            size_mb=_optional_float(entry.get("size_mb")),
            latency_ms_cpu=latency_ms_cpu,
            latency_ms_gpu=_optional_float(entry.get("latency_ms_gpu")),
            p50=p50,
            p90=_optional_float(entry.get("cpu_p90")),
            p99=_optional_float(entry.get("cpu_p99")),
            mean=_optional_float(entry.get("cpu_mean")),
            std=_optional_float(entry.get("cpu_std")),
            throughput_ips=_optional_float(entry.get("cpu_throughput_ips")),
            latency_error=latency_error,
            run_id=run.run_id,
            model_uri=model_uri,
            source="mlflow",
            output=params.get("export_output") or EXPORT_OUTPUT_LOGITS,
        )

    rows: list[BenchmarkRow] = []
    for artifact, batch_size in sorted(batched, key=lambda item: (item[0], item[1])):
        entry = batched[(artifact, batch_size)]
        stem = artifact.replace(".", "_")
        latency_error = (
            params.get(f"{stem}__b{batch_size}__latency_error")
            or params.get(f"{stem}__latency_error")
            or None
        )
        rows.append(
            _make_row(
                artifact,
                entry,
                batch_size=batch_size,
                latency_error=latency_error,
            )
        )
    for artifact, entry in sorted(files.items(), key=lambda item: item[0]):
        if artifact in batched_artifacts:
            continue
        stem = artifact.replace(".", "_")
        latency_error = params.get(f"{stem}__latency_error") or None
        batch_size = _optional_int(entry.get("batch_size"))
        if batch_size is None:
            batch_size = _primary_benchmark_batch(params)
        rows.append(
            _make_row(
                artifact,
                entry,
                batch_size=batch_size,
                latency_error=latency_error,
            )
        )
    return rows


def _run_group_keys(row: BenchmarkRow) -> set[str]:
    """Identify the optimize export and model version a report row belongs to."""
    keys = {
        f"export:{row.export_dir}" if row.export_dir else f"experiment:{row.experiment}"
    }
    if row.model_uri:
        # An embedder export shares its classifier's URI but is another graph.
        keys.add(f"model:{row.model_uri}:{row.output}")
    return keys


def _normalize_model_uri(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _validate_model_uri(run: RunSummary) -> str | None:
    return _normalize_model_uri(
        run.tags.get("candidate_model_uri") or run.params.get("model_uri")
    )


def _accuracy_metric_name(run: RunSummary, row: BenchmarkRow) -> str:
    architecture = (
        (run.tags.get("architecture") or row.model_type or "").strip().lower()
    )
    model_type = (run.tags.get("model_type") or "").strip()
    if architecture == "yolo" or model_type == MODEL_TYPE_DETECTION:
        return "map50_95"
    if "map50_95" in run.metrics and "top1" not in run.metrics:
        return "map50_95"
    return "top1"


def _artifact_accuracy(
    run: RunSummary,
    *,
    validate_artifact: str,
    metric_name: str,
) -> float | None:
    pytorch_accuracy = _optional_float(run.metrics.get(metric_name))
    if validate_artifact == "pytorch":
        return pytorch_accuracy
    drop_key = f"{validate_artifact}_{metric_name}_drop"
    drop = _optional_float(run.metrics.get(drop_key))
    if pytorch_accuracy is None or drop is None:
        return None
    return pytorch_accuracy - drop


def _validate_runs_by_uri(
    *,
    settings: MlflowSettings | None = None,
) -> dict[str, list[RunSummary]]:
    grouped: dict[str, list[RunSummary]] = {}
    for run in search_runs_by_stage(STAGE_VALIDATE, settings=settings):
        uri = _validate_model_uri(run)
        if uri is None:
            continue
        grouped.setdefault(uri, []).append(run)
    return grouped


def _validate_config_path(run: RunSummary) -> str:
    return str(run.tags.get("config_path") or run.params.get("config_path") or "")


def _validate_config_name(run: RunSummary) -> str:
    return Path(_validate_config_path(run).replace("\\", "/")).name.lower()


def _is_partial_validate_run(run: RunSummary) -> bool:
    """True for smoke or capped validate runs that should not replace a full gate.

    Uses the run's logged ``config_path`` name and ``max_batches`` param, not
    the current contents of that path, so later YAML edits cannot relabel a
    historical run.
    """
    if "smoke" in _validate_config_name(run):
        return True
    max_batches = run.params.get("max_batches")
    return max_batches not in (None, "")


def _run_scored_export_artifacts(run: RunSummary) -> bool:
    artifacts = [
        item.strip()
        for item in (run.params.get("artifacts") or "").split(",")
        if item.strip()
    ]
    if any(name != "pytorch" for name in artifacts):
        return True
    export_drop_keys = (
        "onnx_top1_drop",
        "onnx_int8_top1_drop",
        "onnx_map50_95_drop",
        "onnx_int8_map50_95_drop",
    )
    return any(key in run.metrics for key in export_drop_keys)


def _canonical_validate_run(runs: list[RunSummary]) -> RunSummary | None:
    """Pick one validate run so every artifact shares the same PyTorch baseline.

    Full release-gate runs win over later smoke or ``max_batches`` runs. Among
    those, prefer a run that scored ONNX exports so a later pytorch-only
    validate cannot split the table across two evals.
    """
    if not runs:
        return None
    full_runs = [run for run in runs if not _is_partial_validate_run(run)]
    pool = full_runs or list(runs)
    export_runs = [run for run in pool if _run_scored_export_artifacts(run)]
    chosen = export_runs or pool
    return chosen[0]


def join_validate_accuracy(
    rows: list[BenchmarkRow],
    *,
    settings: MlflowSettings | None = None,
) -> list[BenchmarkRow]:
    """Attach validate accuracy to optimize rows for the same model version.

    Accuracy is independent of batch size, so every batch row for a matched
    artifact receives the same ``top1`` / ``map50_95`` and ``delta_vs_pytorch``.
    All artifacts for one model URI are read from a single canonical validate
    run, so the displayed PyTorch score, export scores, and deltas agree.
    A missing validate run, unmatched model version, or unscored artifact
    leaves those cells empty.
    """
    if not rows:
        return rows
    validate_by_uri = _validate_runs_by_uri(settings=settings)

    joined: list[BenchmarkRow] = []
    for row in rows:
        model_uri = _normalize_model_uri(row.model_uri)
        validate_artifact = _OPTIMIZE_TO_VALIDATE_ARTIFACT.get(row.artifact)
        validate_runs = validate_by_uri.get(model_uri) if model_uri else None
        validate_run = _canonical_validate_run(validate_runs) if validate_runs else None
        # An embedder export shares the classifier's model URI but not its top-1.
        is_embedder = row.output != EXPORT_OUTPUT_LOGITS
        if validate_run is None or validate_artifact is None or is_embedder:
            joined.append(row)
            continue
        metric_name = _accuracy_metric_name(validate_run, row)
        accuracy = _artifact_accuracy(
            validate_run,
            validate_artifact=validate_artifact,
            metric_name=metric_name,
        )
        pytorch_accuracy = _artifact_accuracy(
            validate_run,
            validate_artifact="pytorch",
            metric_name=metric_name,
        )
        delta = None
        if accuracy is not None and pytorch_accuracy is not None:
            delta = accuracy - pytorch_accuracy
        if metric_name == "map50_95":
            joined.append(
                replace(
                    row,
                    map50_95=accuracy,
                    delta_vs_pytorch=delta,
                    validate_run_id=validate_run.run_id,
                )
            )
        else:
            joined.append(
                replace(
                    row,
                    top1=accuracy,
                    delta_vs_pytorch=delta,
                    validate_run_id=validate_run.run_id,
                )
            )
    return joined


def collect_mlflow_optimize_rows(
    *,
    settings: MlflowSettings | None = None,
    provenance: Provenance | None = None,
) -> list[BenchmarkRow]:
    """Load optimize-stage runs from MLflow; newest run wins per export.

    A later run of the same ``export_dir`` replaces every artifact and batch
    row from the previous run, including batches the new sweep omitted. So
    does a later run of the same model version from another directory, which
    is how a promoted challenger gets re-timed. Versions that the catalog has
    replaced with another ``production_ready`` one are left out.
    """
    origins = provenance if provenance is not None else Provenance()
    # search_runs_by_stage returns newest-first; first group write keeps latest.
    seen_groups: set[str] = set()
    rows: list[BenchmarkRow] = []
    for run in search_runs_by_stage(STAGE_OPTIMIZE, settings=settings):
        run_rows = rows_from_optimize_run(run)
        if not run_rows:
            continue
        if origins.is_superseded(run_rows[0].model_uri):
            continue
        keys = _run_group_keys(run_rows[0])
        if keys & seen_groups:
            continue
        seen_groups |= keys
        model_id = origins.model_id(run_rows[0].model_uri)
        rows.extend(replace(row, model_id=model_id) for row in run_rows)
    rows.sort(
        key=lambda row: (
            row.experiment,
            row.artifact,
            row.batch_size if row.batch_size is not None else -1,
            row.export_dir,
        )
    )
    return rows


def collect_rows(
    *,
    settings: MlflowSettings | None = None,
    provenance: Provenance | None = None,
) -> list[BenchmarkRow]:
    """Collect optimize rows and join matching validate accuracy."""
    try:
        rows = collect_mlflow_optimize_rows(settings=settings, provenance=provenance)
    except Exception:  # noqa: BLE001 — empty report is better than a crash
        return []
    return join_validate_accuracy(rows, settings=settings)


def _int_list(value: str | None) -> list[int]:
    return [int(item) for item in (value or "").split(",") if item.strip().isdigit()]


def similarity_row_from_run(run: RunSummary) -> SimilarityRow:
    """Build a report row from one MLflow ``similarity`` run."""
    params = run.params
    return SimilarityRow(
        experiment=params.get("experiment")
        or (run.run_name or "").removesuffix("_similarity")
        or run.run_id,
        variant=run.tags.get("variant") or "",
        embedding_model_uri=run.tags.get("embedding_model_uri") or None,
        index_split=params.get("index_split") or None,
        index_count=_optional_int(run.metrics.get("index_count")),
        query_split=params.get("query_split") or None,
        query_count=_optional_int(run.metrics.get("query_count")),
        embedding_dim=_optional_int(run.metrics.get("embedding_dim")),
        recall_at=_int_list(params.get("recall_at")),
        map_at=_optional_int(params.get("map_at")) or 10,
        metrics=dict(run.metrics),
        run_id=run.run_id,
    )


def collect_similarity_rows(
    *,
    settings: MlflowSettings | None = None,
) -> list[SimilarityRow]:
    """Load similarity runs from MLflow; the newest run wins per experiment."""
    try:
        runs = search_runs_by_stage(STAGE_SIMILARITY, settings=settings)
    except Exception:  # noqa: BLE001 — the section is optional
        return []
    rows: dict[str, SimilarityRow] = {}
    for run in runs:
        row = similarity_row_from_run(run)
        rows.setdefault(row.experiment, row)
    return [rows[name] for name in sorted(rows)]


def collect_report_environment(
    *,
    settings: MlflowSettings | None = None,
) -> dict[str, Any] | None:
    """Return environment metadata from the newest optimize run that logged it."""
    try:
        runs = search_runs_by_stage(STAGE_OPTIMIZE, settings=settings)
    except Exception:  # noqa: BLE001 — header is optional
        return None
    for run in runs:
        environment = environment_from_mlflow_params(run.params)
        if environment is not None:
            return environment
    return None


def _fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_accuracy(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return f"{round(value, digits) + 0.0:.{digits}f}"


def _yes_no(value: Any) -> str:
    return "yes" if bool(value) else "no"


def environment_header_lines(environment: dict[str, Any] | None) -> list[str]:
    """Render the machine a report was measured on as a Markdown list."""
    if not environment:
        return []
    cores = environment.get("cpu_physical_cores")
    cores_txt = f"{cores} physical cores" if cores is not None else "unknown cores"
    providers = environment.get("ort_providers") or []
    if isinstance(providers, (list, tuple)):
        providers_txt = ", ".join(str(item) for item in providers) or "n/a"
    else:
        providers_txt = str(providers) or "n/a"
    return [
        f"- CPU: {environment.get('cpu_model') or 'unknown'} ({cores_txt})",
        (
            f"- AVX2: {_yes_no(environment.get('avx2'))}; "
            f"AVX-512: {_yes_no(environment.get('avx512'))}; "
            f"VNNI: {_yes_no(environment.get('vnni'))}"
        ),
        (
            f"- ONNX Runtime: {environment.get('ort_version') or 'n/a'} "
            f"({providers_txt})"
        ),
        "",
    ]


def _row_accuracy(row: BenchmarkRow) -> float | None:
    if row.map50_95 is not None:
        return row.map50_95
    return row.top1


def _row_latency(row: BenchmarkRow) -> float | None:
    if row.p50 is not None:
        return row.p50
    return row.latency_ms_cpu


def _accuracy_budget(row: BenchmarkRow) -> float:
    if row.model_type.strip().lower() == "yolo" or row.map50_95 is not None:
        return _MAP50_95_ACCURACY_BUDGET
    return _TOP1_ACCURACY_BUDGET


def _model_group_key(row: BenchmarkRow) -> tuple[str, str, str, str, str]:
    return (
        row.experiment,
        row.model_type,
        row.variant,
        row.model_uri or "",
        row.export_dir or "",
    )


def _highlight_batch_rows(rows: list[BenchmarkRow]) -> list[BenchmarkRow]:
    batch_one = [row for row in rows if row.batch_size == 1]
    if batch_one:
        return batch_one
    batches = [row.batch_size for row in rows if row.batch_size is not None]
    if not batches:
        return rows
    chosen = min(batches)
    return [row for row in rows if row.batch_size == chosen]


def _artifact_row(
    rows: list[BenchmarkRow],
    artifact: str,
) -> BenchmarkRow | None:
    matches = [row for row in rows if row.artifact == artifact]
    if not matches:
        return None
    return matches[0]


def _model_highlight_lines(
    key: tuple[str, str, str, str, str],
    rows: list[BenchmarkRow],
) -> list[str]:
    experiment, model_type, variant, model_uri, _export_dir = key
    label = experiment
    if model_type or variant:
        label = f"{experiment} / {model_type or 'n/a'} {variant}".rstrip()
    if model_uri:
        label = f"{label} ({model_uri})"
    lines = [f"### {label}", ""]
    highlight_rows = _highlight_batch_rows(rows)
    pytorch = _artifact_row(highlight_rows, "pytorch")
    int8 = _artifact_row(highlight_rows, _INT8_ONNX)
    fp32 = _artifact_row(highlight_rows, _FP32_ONNX)
    pytorch_accuracy = _row_accuracy(pytorch) if pytorch is not None else None
    budget = _accuracy_budget(highlight_rows[0]) if highlight_rows else 0.0

    if pytorch_accuracy is not None:
        eligible: list[BenchmarkRow] = []
        for row in highlight_rows:
            accuracy = _row_accuracy(row)
            latency = _row_latency(row)
            if accuracy is None or latency is None:
                continue
            if accuracy - pytorch_accuracy < -budget:
                continue
            eligible.append(row)
        if eligible:
            best = min(
                eligible,
                key=lambda row: _row_latency(row) or float("inf"),
            )
            metric = "map50_95" if best.map50_95 is not None else "top1"
            lines.append(
                f"- Fastest within accuracy budget: `{best.artifact}` "
                f"({_fmt_num(_row_latency(best))} ms p50, "
                f"{metric} {_fmt_accuracy(_row_accuracy(best))})"
            )

    if (
        fp32 is not None
        and int8 is not None
        and fp32.size_mb is not None
        and int8.size_mb is not None
        and fp32.size_mb > 0
    ):
        reduction = (fp32.size_mb - int8.size_mb) / fp32.size_mb * 100.0
        lines.append(
            f"- INT8 size vs FP32: `{_INT8_ONNX}` {_fmt_num(int8.size_mb)} MB "
            f"vs `{_FP32_ONNX}` {_fmt_num(fp32.size_mb)} MB "
            f"({reduction:.1f}% smaller)"
        )

    speed_row = int8 if int8 is not None else None
    if speed_row is None and pytorch_accuracy is not None:
        budget_rows = [
            row
            for row in highlight_rows
            if _row_accuracy(row) is not None
            and _row_latency(row) is not None
            and (_row_accuracy(row) or 0.0) - pytorch_accuracy >= -budget
        ]
        if budget_rows:
            speed_row = min(
                budget_rows,
                key=lambda row: _row_latency(row) or float("inf"),
            )
    pytorch_latency = _row_latency(pytorch) if pytorch is not None else None
    speed_latency = _row_latency(speed_row) if speed_row is not None else None
    same_batch = (
        pytorch is not None
        and speed_row is not None
        and pytorch.batch_size == speed_row.batch_size
    )
    if (
        pytorch is not None
        and speed_row is not None
        and same_batch
        and pytorch_latency is not None
        and speed_latency is not None
        and speed_latency > 0
    ):
        speedup = pytorch_latency / speed_latency
        batch = pytorch.batch_size
        batch_txt = f" at batch {batch}" if batch is not None else ""
        lines.append(
            f"- Speed-up vs PyTorch: {speedup:.2f}× "
            f"(`{speed_row.artifact}` vs `pytorch`{batch_txt})"
        )

    if len(lines) == 2:
        lines.append("- No per-model highlight metrics available yet.")
    lines.append("")
    return lines


def similarity_markdown_lines(rows: list[SimilarityRow]) -> list[str]:
    """Render the retrieval-metrics section for similarity builds."""
    lines = ["## Similarity search", ""]
    if not rows:
        lines.extend(
            [
                "No similarity index builds were found in MLflow. Run "
                "`make similarity CONFIG=configs/similarity/<model>.yml` first.",
                "",
            ]
        )
        return lines
    lines.extend(
        [
            "Class labels as relevance. The embedder's size and latency are its "
            "optimize rows above (`export_output=embeddings`).",
            "",
        ]
    )
    for row in rows:
        keys = [f"recall_at_{k}" for k in row.recall_at] + [f"map_at_{row.map_at}"]
        headers = [f"recall@{k}" for k in row.recall_at] + [f"mAP@{row.map_at}"]
        lines.extend(
            [
                f"### {row.experiment}",
                "",
                f"- embedder: `{row.embedding_model_uri or 'n/a'}` "
                f"(`{row.variant or 'n/a'}`, {row.embedding_dim or 'n/a'}-d)",
                f"- index: `{row.index_split or 'n/a'}` "
                f"({row.index_count if row.index_count is not None else 'n/a'} "
                f"images); queries: `{row.query_split or 'n/a'}` "
                f"({row.query_count if row.query_count is not None else 'n/a'})",
                f"- run_id: `{row.run_id}`",
                "",
                "| embeddings | " + " | ".join(headers) + " |",
                "|---|" + "---:|" * len(headers),
            ]
        )
        for precision, label in _SIMILARITY_PRECISIONS:
            values = [row.metrics.get(f"{precision}_{key}") for key in keys]
            if all(value is None for value in values):
                continue
            cells = [_fmt_accuracy(value) for value in values]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def collect_sources(
    rows: list[BenchmarkRow],
    similarity: list[SimilarityRow],
    provenance: Provenance,
) -> list[dict[str, Any]]:
    """List every MLflow run behind the report, with its model and commit.

    Args:
        rows: Benchmark rows (an optimize run and maybe a validate run each).
        similarity: Similarity-index builds.
        provenance: Catalog lookups.

    Returns:
        One entry per run, in report order.
    """
    used: dict[str, tuple[str, str | None]] = {}
    for row in rows:
        if row.run_id:
            used.setdefault(row.run_id, (STAGE_OPTIMIZE, row.model_uri))
        if row.validate_run_id:
            used.setdefault(row.validate_run_id, (STAGE_VALIDATE, row.model_uri))
    for build in similarity:
        used.setdefault(build.run_id, (STAGE_SIMILARITY, build.embedding_model_uri))
    sources = []
    for run_id, (stage, model_uri) in used.items():
        origin = provenance.runs.get(run_id)
        sources.append(
            {
                "stage": stage,
                "run_id": run_id,
                "model_uri": model_uri,
                "model_id": provenance.model_id(model_uri),
                "git_sha": origin.git_sha if origin else None,
                "wall_time_seconds": origin.seconds if origin else None,
            }
        )
    return sources


def source_markdown_lines(sources: list[dict[str, Any]]) -> list[str]:
    """Render ``collect_sources`` as a Markdown table."""
    if not sources:
        return []
    lines = [
        "## Sources",
        "",
        "The jobs behind the numbers above. `optimize` measures size and latency, "
        "`validate` accuracy, and `similarity` retrieval.",
        "",
        "| stage | run_id | model_uri | model_id | git commit | wall time |",
        "|---|---|---|---|---|---:|",
    ]
    for source in sources:
        lines.append(
            f"| {source['stage']} | {source['run_id']} "
            f"| {source['model_uri'] or 'n/a'} | {source['model_id'] or 'n/a'} "
            f"| {short_sha(source['git_sha'])} "
            f"| {format_duration(source['wall_time_seconds'])} |"
        )
    lines.append("")
    return lines


def render_markdown(
    rows: list[BenchmarkRow],
    *,
    environment: dict[str, Any] | None = None,
    similarity: list[SimilarityRow] | None = None,
    sources: list[dict[str, Any]] | None = None,
) -> str:
    """Render a Markdown comparison table from aggregated rows."""
    lines = [
        "# Optimization benchmark comparison",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]
    lines.extend(environment_header_lines(environment))
    if not rows:
        lines.extend(
            [
                "No export metrics were found in MLflow optimize runs.",
                "",
                "Run `make optimize CONFIG=configs/optimize/<model>.yml` first.",
                "",
            ]
        )
        lines.extend(similarity_markdown_lines(similarity or []))
        return "\n".join(lines)

    header = (
        "| experiment | model | variant | artifact | image_size | batch | "
        "size_mb | p50 | p90 | p99 | mean | std | throughput_ips | "
        "latency_ms_cpu | latency_ms_gpu | top1 | map50_95 | delta_vs_pytorch | "
        "run_id | model_uri |"
    )
    lines.extend(
        [
            header,
            (
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
                "---:|---:|---:|---:|---:|---:|---|---|"
            ),
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.experiment,
                    row.model_type or "n/a",
                    row.variant or "n/a",
                    row.artifact,
                    str(row.image_size) if row.image_size is not None else "n/a",
                    str(row.batch_size) if row.batch_size is not None else "n/a",
                    _fmt_num(row.size_mb),
                    _fmt_num(row.p50),
                    _fmt_num(row.p90),
                    _fmt_num(row.p99),
                    _fmt_num(row.mean),
                    _fmt_num(row.std),
                    _fmt_num(row.throughput_ips, digits=2),
                    _fmt_num(row.latency_ms_cpu),
                    _fmt_num(row.latency_ms_gpu),
                    _fmt_accuracy(row.top1),
                    _fmt_accuracy(row.map50_95),
                    _fmt_accuracy(row.delta_vs_pytorch),
                    row.run_id or "n/a",
                    row.model_uri or "n/a",
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Highlights")
    lines.append("")
    grouped: dict[tuple[str, str, str, str, str], list[BenchmarkRow]] = {}
    for row in rows:
        grouped.setdefault(_model_group_key(row), []).append(row)
    if not grouped:
        lines.append("- No numeric metrics available yet.")
        lines.append("")
    for key in sorted(grouped):
        lines.extend(_model_highlight_lines(key, grouped[key]))
    lines.extend(similarity_markdown_lines(similarity or []))
    lines.extend(source_markdown_lines(sources or []))
    return "\n".join(lines)


def write_csv(path: Path, rows: list[BenchmarkRow]) -> None:
    """Write rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment",
        "model_type",
        "variant",
        "artifact",
        "export_dir",
        "image_size",
        "batch_size",
        "size_mb",
        "p50",
        "p90",
        "p99",
        "mean",
        "std",
        "throughput_ips",
        "latency_ms_cpu",
        "latency_ms_gpu",
        "latency_error",
        "run_id",
        "model_uri",
        "source",
        "top1",
        "map50_95",
        "delta_vs_pytorch",
        "output",
        "model_id",
        "validate_run_id",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def build_summary(
    rows: list[BenchmarkRow],
    *,
    mlflow_runs: int,
    environment: dict[str, Any] | None = None,
    similarity: list[SimilarityRow] | None = None,
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the machine-readable summary payload."""
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mlflow_optimize_runs": mlflow_runs,
        "environment": environment,
        "rows": [asdict(row) for row in rows],
        "metric_keys": list(_METRIC_KEYS),
        "similarity": [asdict(row) for row in similarity or []],
        "sources": sources or [],
    }


class BenchmarkReportError(RuntimeError):
    """The report was not written, to protect the results already there."""


def _is_smoke_run(run: RunSummary) -> bool:
    """True for ``*_smoke.yml`` jobs and the challenger configs made from them.

    Challenger configs live in ``models/artifacts/part1/<model>_smoke/configs``.
    """
    path = Path(str(run.tags.get("config_path") or "").replace("\\", "/"))
    return path.stem.endswith("_smoke") or path.parent.parent.name.endswith("_smoke")


def _require_full_production_models(
    provenance: Provenance, *, settings: MlflowSettings | None = None
) -> None:
    """Refuse to report a smoke model as production when a full one exists.

    ``make demo`` promotes its smoke models under the same names as the full
    ones, so without this check the next report would swap the full results
    for smoke ones. The training config decides what a version is, because
    any config can export or validate it later. A catalog that only holds
    smoke models passes.

    Raises:
        BenchmarkReportError: A smoke version replaced a full one, or the
            training runs that would show it can't be read.
    """
    if not provenance.models:
        return
    try:
        train_runs = search_runs_by_stage(STAGE_TRAIN, settings=settings)
    except Exception as exc:
        raise BenchmarkReportError(
            "Could not read the training runs from MLflow to check for smoke "
            f"models ({type(exc).__name__}: {exc}). The report was not written."
        ) from exc
    models_by_id = {model.model_id: model for model in provenance.models.values()}
    smoke_production: set[str] = set()
    full_names: set[str] = set()
    for run in train_runs:
        origin = provenance.runs.get(run.run_id)
        model = models_by_id.get(origin.model_id or "") if origin else None
        if model is None:
            continue
        if not _is_smoke_run(run):
            full_names.add(model.name)
        elif model.alias == ALIAS_PRODUCTION_READY:
            smoke_production.add(model.name)
    replaced = sorted(smoke_production & full_names)
    if replaced:
        raise BenchmarkReportError(
            f"A smoke run holds production_ready for: {', '.join(replaced)}. "
            "The report was not written, so the full-run results are kept. Find "
            "the full version with `python -m models.model_cli list --name "
            "<name>`, then restore it with `python -m models.model_cli promote "
            "--id <model_id>`."
        )


def write_benchmark_report(
    *,
    output_dir: Path | str = "benchmarks",
    settings: MlflowSettings | None = None,
) -> dict[str, Any]:
    """Load MLflow optimize and validate runs and write ``benchmarks/`` reports.

    Outputs:
        - ``summary.json``
        - ``comparison.md``
        - ``comparison.csv``

    Raises:
        BenchmarkReportError: A smoke model replaced a full production model,
            or that can't be checked; nothing is written.
    """
    try:
        optimize_runs = search_runs_by_stage(STAGE_OPTIMIZE, settings=settings)
    except Exception:  # noqa: BLE001 — report still writes empty outputs
        optimize_runs = []

    provenance = load_provenance()
    _require_full_production_models(provenance, settings=settings)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(settings=settings, provenance=provenance)
    environment = collect_report_environment(settings=settings)
    similarity = collect_similarity_rows(settings=settings)
    sources = collect_sources(rows, similarity, provenance)
    summary = build_summary(
        rows,
        mlflow_runs=len(optimize_runs),
        environment=environment,
        similarity=similarity,
        sources=sources,
    )

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "comparison.md"
    csv_path = output_dir / "comparison.csv"

    write_json(summary_path, summary)
    markdown_path.write_text(
        render_markdown(
            rows, environment=environment, similarity=similarity, sources=sources
        )
    )
    write_csv(csv_path, rows)

    return {
        "output_dir": str(output_dir),
        "mlflow_optimize_runs": len(optimize_runs),
        "rows": len(rows),
        "similarity_runs": len(similarity),
        "summary": str(summary_path),
        "comparison_md": str(markdown_path),
        "comparison_csv": str(csv_path),
    }
