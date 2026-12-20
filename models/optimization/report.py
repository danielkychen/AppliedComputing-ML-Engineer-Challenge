"""Aggregate MLflow optimize metrics into a cross-model benchmarks report."""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.mlflow_tracking.lineage import STAGE_OPTIMIZE
from models.mlflow_tracking.search import RunSummary, search_runs_by_stage
from models.mlflow_tracking.settings import MlflowSettings
from models.optimization.benchmark import environment_from_mlflow_params
from models.optimization.formats import write_json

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
            export_dir = str(Path(export_dir).resolve())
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


def _run_group_key(row: BenchmarkRow) -> str:
    """Identify the optimize export a report row belongs to."""
    if row.export_dir:
        return f"export:{row.export_dir}"
    return f"experiment:{row.experiment}"


def collect_mlflow_optimize_rows(
    *,
    settings: MlflowSettings | None = None,
) -> list[BenchmarkRow]:
    """Load optimize-stage runs from MLflow; newest run wins per export.

    A later run of the same ``export_dir`` replaces every artifact and batch
    row from the previous run, including batches the new sweep omitted.
    """
    # search_runs_by_stage returns newest-first; first group write keeps latest.
    seen_groups: set[str] = set()
    rows: list[BenchmarkRow] = []
    for run in search_runs_by_stage(STAGE_OPTIMIZE, settings=settings):
        run_rows = rows_from_optimize_run(run)
        if not run_rows:
            continue
        key = _run_group_key(run_rows[0])
        if key in seen_groups:
            continue
        seen_groups.add(key)
        rows.extend(run_rows)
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
) -> list[BenchmarkRow]:
    """Collect benchmark rows from MLflow optimize runs only."""
    try:
        return collect_mlflow_optimize_rows(settings=settings)
    except Exception:  # noqa: BLE001 — empty report is better than a crash
        return []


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


def _yes_no(value: Any) -> str:
    return "yes" if bool(value) else "no"


def _environment_header_lines(environment: dict[str, Any] | None) -> list[str]:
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
        f"CPU: {environment.get('cpu_model') or 'unknown'} ({cores_txt})",
        (
            f"AVX2: {_yes_no(environment.get('avx2'))}; "
            f"AVX-512: {_yes_no(environment.get('avx512'))}; "
            f"VNNI: {_yes_no(environment.get('vnni'))}"
        ),
        (f"ONNX Runtime: {environment.get('ort_version') or 'n/a'} ({providers_txt})"),
        "",
    ]


def render_markdown(
    rows: list[BenchmarkRow],
    *,
    environment: dict[str, Any] | None = None,
) -> str:
    """Render a Markdown comparison table from aggregated rows."""
    lines = [
        "# Optimization benchmark comparison",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]
    lines.extend(_environment_header_lines(environment))
    if not rows:
        lines.extend(
            [
                "No export metrics were found in MLflow optimize runs.",
                "",
                "Run `make optimize CONFIG=configs/optimize/<model>.yml` first.",
                "",
            ]
        )
        return "\n".join(lines)

    header = (
        "| experiment | model | variant | artifact | image_size | batch | "
        "size_mb | p50 | p90 | p99 | mean | std | throughput_ips | "
        "latency_ms_cpu | latency_ms_gpu | run_id | model_uri |"
    )
    lines.extend(
        [
            header,
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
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
                    row.run_id or "n/a",
                    row.model_uri or "n/a",
                ]
            )
            + " |"
        )
    lines.append("")

    with_gpu = [row for row in rows if row.latency_ms_gpu is not None]
    with_cpu = [
        row for row in rows if row.p50 is not None or row.latency_ms_cpu is not None
    ]
    with_size = [row for row in rows if row.size_mb is not None]
    lines.append("## Highlights")
    lines.append("")
    if with_gpu:
        best = min(with_gpu, key=lambda row: row.latency_ms_gpu or float("inf"))
        lines.append(
            f"- Fastest GPU: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(best.latency_ms_gpu)} ms)"
        )
    if with_cpu:
        best = min(
            with_cpu,
            key=lambda row: (
                row.p50 if row.p50 is not None else (row.latency_ms_cpu or float("inf"))
            ),
        )
        fastest = best.p50 if best.p50 is not None else best.latency_ms_cpu
        lines.append(
            f"- Fastest CPU: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(fastest)} ms p50)"
        )
    if with_size:
        best = min(with_size, key=lambda row: row.size_mb or float("inf"))
        lines.append(
            f"- Smallest artifact: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(best.size_mb)} MB)"
        )
    if not (with_gpu or with_cpu or with_size):
        lines.append("- No numeric metrics available yet.")
    lines.append("")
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
) -> dict[str, Any]:
    """Build the machine-readable summary payload."""
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mlflow_optimize_runs": mlflow_runs,
        "environment": environment,
        "rows": [asdict(row) for row in rows],
        "metric_keys": list(_METRIC_KEYS),
    }


def write_benchmark_report(
    *,
    output_dir: Path | str = "benchmarks",
    settings: MlflowSettings | None = None,
) -> dict[str, Any]:
    """Load MLflow optimize runs and write ``benchmarks/`` reports.

    Outputs:
        - ``summary.json``
        - ``comparison.md``
        - ``comparison.csv``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow_run_count = 0
    try:
        mlflow_run_count = len(search_runs_by_stage(STAGE_OPTIMIZE, settings=settings))
    except Exception:  # noqa: BLE001 — report still writes empty outputs
        mlflow_run_count = 0

    rows = collect_rows(settings=settings)
    environment = collect_report_environment(settings=settings)
    summary = build_summary(rows, mlflow_runs=mlflow_run_count, environment=environment)

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "comparison.md"
    csv_path = output_dir / "comparison.csv"

    write_json(summary_path, summary)
    markdown_path.write_text(render_markdown(rows, environment=environment))
    write_csv(csv_path, rows)

    return {
        "output_dir": str(output_dir),
        "mlflow_optimize_runs": mlflow_run_count,
        "rows": len(rows),
        "summary": str(summary_path),
        "comparison_md": str(markdown_path),
        "comparison_csv": str(csv_path),
    }
