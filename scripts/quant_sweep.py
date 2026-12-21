"""Sweep ORT static INT8 settings for one optimize config.

For each ``format × integer scheme × per_channel × calibrate_method`` variant
the script records CPU p50 latency and accuracy on up to 1,000 eval images,
then writes ``benchmarks/quant_sweep_<model>.md``. An integer scheme sets the
activation type, weight type and ``reduce_range`` together (see
``SWEEP_SCHEMES``).

Example::

    uv run python scripts/quant_sweep.py \\
        --config configs/optimize/efficientnet_b0_tiny_imagenet.yml
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.job_lineage import inspect_job_git  # noqa: E402
from models.mlflow_tracking.resolve import resolve_optimize_checkpoint  # noqa: E402
from models.optimization.benchmark import (  # noqa: E402
    benchmark_onnx_cpu,
    collect_benchmark_environment,
)
from models.optimization.classify_export import load_classifier  # noqa: E402
from models.optimization.config import (  # noqa: E402
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    OptimizeConfig,
    QuantizationConfig,
    load_optimize_config,
)
from models.optimization.onnx_export import export_classifier_onnx  # noqa: E402
from models.optimization.ort_quantize import (  # noqa: E402
    DEFAULT_CALIBRATION_MEMORY_MB,
    build_calibration_loader,
    build_yolo_calibration_loader,
    quantize_onnx_static,
    yolo_nodes_to_exclude,
)
from models.optimization.yolo_export import export_yolo  # noqa: E402
from models.validation.classify_eval import (  # noqa: E402
    build_eval_loader,
    collect_onnx_logits,
)
from models.validation.config import (  # noqa: E402
    ClassifyValidateConfig,
    DetectValidateConfig,
    load_validate_config,
)
from models.validation.detect_eval import (  # noqa: E402
    evaluate_onnx_detector,
    list_yolo_val_pairs,
    yolo_eval_max_images,
)
from models.validation.metrics import (  # noqa: E402
    MAP50_95,
    TOP1,
    compute_classification_metrics,
)

DEFAULT_EVAL_LIMIT = 1000
SWEEP_FORMATS = ("qdq", "qoperator")
# (activation_type, weight_type, reduce_range). On x86 CPUs without VNNI,
# ONNX Runtime multiplies unsigned activations by signed weights with the
# AVX2 instruction vpmaddubsw, whose 16-bit sums can saturate and wreck
# accuracy. 7-bit weights (reduce_range) or unsigned weights avoid that.
# Plain u8s8 stays in the grid as the reference that shows the loss.
SWEEP_SCHEMES = (
    ("quint8", "qint8", False),
    ("quint8", "qint8", True),
    ("quint8", "quint8", False),
    ("qint8", "qint8", False),
)
SWEEP_PER_CHANNEL = (False, True)
# Entropy never beat percentile in the first EfficientNet-B0 and ResNet-50
# sweeps and calibrates as slowly, so the grid keeps MinMax as the cheap
# reference and percentile, which clips activation outliers.
SWEEP_CALIBRATE_METHODS = ("minmax", "percentile")


@dataclass(frozen=True)
class SweepRow:
    """One measured FP32 baseline or INT8 grid variant."""

    name: str
    format: str
    activation_type: str
    weight_type: str
    reduce_range: str
    per_channel: str
    calibrate_method: str
    p50_ms: float | None
    accuracy: float | None
    delta_vs_fp32: float | None
    error: str = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the quantization sweep."""
    parser = argparse.ArgumentParser(
        description=(
            "Sweep ORT static INT8 settings for one optimize config and write "
            "a markdown table of p50 latency and eval accuracy."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to an optimize config YAML under configs/optimize/.",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help=(
            "MLflow model URI (models:/<name>/<version|alias>). "
            "Overrides model.weights_path / model.mlflow_* in the YAML."
        ),
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=DEFAULT_EVAL_LIMIT,
        help="Maximum eval images used for accuracy. Default: 1000.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=("Markdown report path. Default: benchmarks/quant_sweep_<config-stem>.md"),
    )
    parser.add_argument(
        "--calib-memory-mb",
        type=int,
        default=DEFAULT_CALIBRATION_MEMORY_MB,
        help=(
            "Memory one INT8 calibration chunk may use, in MiB. Calibration "
            "runs in chunks of images that fit. Default: 1024."
        ),
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree.",
    )
    return parser.parse_args(argv)


def default_output_path(config_path: Path) -> Path:
    """Return ``benchmarks/quant_sweep_<stem>.md`` for ``config_path``."""
    return _REPO_ROOT / "benchmarks" / f"quant_sweep_{config_path.stem}.md"


def sibling_validate_config_path(config_path: Path) -> Path:
    """Return the validate YAML that shares ``config_path``'s stem."""
    return _REPO_ROOT / "configs" / "validate" / f"{config_path.stem}.yml"


def sweep_quantization_base(
    config: OptimizeConfig,
    fp32_onnx: Path,
) -> QuantizationConfig:
    """Return the sweep base settings, filling YOLO float-head exclusions.

    Classifier configs keep the shipped ``quantization:`` block. YOLO configs
    reuse those defaults unless ``nodes_to_exclude`` is already set; otherwise
    the sweep excludes the same non-weighted decode nodes as Ultralytics INT8.

    Args:
        config: Loaded optimize config.
        fp32_onnx: FP32 graph used to name YOLO nodes.

    Returns:
        Quantization settings for :func:`iter_sweep_variants`.
    """
    base = config.quantization
    if isinstance(config, DetectOptimizeConfig) and base.nodes_to_exclude is None:
        return replace(base, nodes_to_exclude=yolo_nodes_to_exclude(fp32_onnx))
    return base


def is_mislabelled_variant(fmt: str, weight_type: str, per_channel: bool) -> bool:
    """Return whether ONNX Runtime would store other weights than requested.

    The QOperator quantizer stores per-channel ``quint8`` convolution
    weights as int8, so such a variant would measure the u8s8 overflow case
    under a u8u8 label. QDQ keeps them as uint8.
    """
    return fmt == "qoperator" and weight_type == "quint8" and per_channel


def iter_sweep_variants(base: QuantizationConfig) -> list[QuantizationConfig]:
    """Return the B4 grid, keeping node and op-type lists from ``base``.

    Variants that :func:`is_mislabelled_variant` flags are left out.
    """
    variants: list[QuantizationConfig] = []
    for fmt, (activation, weight, reduce_range), per_channel, method in product(
        SWEEP_FORMATS,
        SWEEP_SCHEMES,
        SWEEP_PER_CHANNEL,
        SWEEP_CALIBRATE_METHODS,
    ):
        if is_mislabelled_variant(fmt, weight, per_channel):
            continue
        variants.append(
            replace(
                base,
                format=fmt,
                activation_type=activation,
                weight_type=weight,
                reduce_range=reduce_range,
                per_channel=per_channel,
                calibrate_method=method,
            )
        )
    return variants


def scheme_label(settings: QuantizationConfig) -> str:
    """Return a short integer-scheme label such as ``u8s8`` or ``u8s8rr``.

    The first pair names the activation type and the second the weight type
    (``u`` unsigned, ``s`` signed). ``rr`` marks 7-bit weights
    (``reduce_range``).
    """

    def _letter(dtype: str) -> str:
        return "u" if dtype == "quint8" else "s"

    label = f"{_letter(settings.activation_type)}8{_letter(settings.weight_type)}8"
    return label + ("rr" if settings.reduce_range else "")


def variant_name(settings: QuantizationConfig) -> str:
    """Return a stable filename stem for one grid variant."""
    per_channel = "pc1" if settings.per_channel else "pc0"
    return (
        f"{settings.format}_{scheme_label(settings)}_"
        f"{per_channel}_{settings.calibrate_method}"
    )


def cap_eval_loader(loader: DataLoader, eval_limit: int) -> DataLoader:
    """Return a loader over at most ``eval_limit`` samples."""
    dataset = loader.dataset
    limit = min(int(eval_limit), len(dataset))
    if limit <= 0:
        raise ValueError("eval_limit must be > 0")
    if limit == len(dataset):
        return loader
    return DataLoader(
        Subset(dataset, list(range(limit))),
        batch_size=loader.batch_size or 1,
        shuffle=False,
        num_workers=0,
    )


def _resolve_weights(
    config: OptimizeConfig,
    *,
    download_dir: Path,
) -> OptimizeConfig:
    weights_path = config.model.weights_path
    if weights_path and Path(weights_path).is_file():
        return config
    resolved = resolve_optimize_checkpoint(
        weights_path=config.model.weights_path,
        download_dir=download_dir,
        model_id=config.model.model_id,
        mlflow_model_uri=config.model.mlflow_model_uri,
        mlflow_model_name=config.model.mlflow_model_name,
        mlflow_model_version=config.model.mlflow_model_version,
        mlflow_model_alias=config.model.mlflow_model_alias,
    )
    return replace(
        config,
        model=replace(config.model, weights_path=resolved.weights_path),
    )


def export_fp32_onnx(config: OptimizeConfig, work_dir: Path) -> Path:
    """Export the FP32 ONNX graph used as the sweep source."""
    if isinstance(config, ClassifyOptimizeConfig):
        device = torch.device("cpu")
        model = load_classifier(config, device)
        onnx_path = work_dir / "model.onnx"
        export_classifier_onnx(
            model,
            onnx_path,
            image_size=config.export.image_size,
            batch_size=config.export.batch_size,
            opset=config.export.opset,
            device=device,
        )
        return onnx_path

    # Export at the one batch size the sweep times. A benchmark batch other
    # than 1 makes Ultralytics export a dynamic batch, height and width, and
    # ONNX Runtime's shape inference cannot finish on that graph, so every
    # INT8 variant would fail before calibration.
    yolo_cfg = replace(
        config,
        experiment=replace(config.experiment, output_dir=str(work_dir)),
        export=replace(config.export, formats=["onnx"]),
        benchmark=replace(
            config.benchmark,
            batch_sizes=[int(config.export.batch_size)],
        ),
    )
    result = export_yolo(yolo_cfg)
    fp32 = result.artifacts.get("onnx_fp32")
    if not fp32:
        raise RuntimeError("YOLO FP32 ONNX export did not produce model.onnx")
    return Path(fp32)


def _build_calib_loader(
    config: OptimizeConfig,
    *,
    onnx_path: Path,
    calib_loader: DataLoader | None,
) -> DataLoader:
    if calib_loader is not None:
        return calib_loader
    if isinstance(config, ClassifyOptimizeConfig):
        return build_calibration_loader(config, onnx_path=onnx_path)
    return build_yolo_calibration_loader(config, onnx_path=onnx_path)


def _load_eval_assets(
    config: OptimizeConfig,
    *,
    config_path: Path,
    eval_limit: int,
    eval_loader: DataLoader | None,
    validate_config_path: Path | None,
) -> tuple[DataLoader | None, ClassifyValidateConfig | DetectValidateConfig | None]:
    if eval_loader is not None:
        return cap_eval_loader(eval_loader, eval_limit), None

    validate_path = validate_config_path or sibling_validate_config_path(config_path)
    if not validate_path.is_file():
        raise FileNotFoundError(
            f"Sweep eval requires sibling validate config: {validate_path}"
        )
    validate_cfg = load_validate_config(validate_path)
    if isinstance(config, ClassifyOptimizeConfig):
        if not isinstance(validate_cfg, ClassifyValidateConfig):
            raise ValueError(f"{validate_path} is not a classifier validate config")
        loader = cap_eval_loader(build_eval_loader(validate_cfg.eval), eval_limit)
        return loader, validate_cfg

    if not isinstance(validate_cfg, DetectValidateConfig):
        raise ValueError(f"{validate_path} is not a detection validate config")
    batch_size = max(1, int(validate_cfg.eval.batch_size))
    max_batches = max(1, (int(eval_limit) + batch_size - 1) // batch_size)
    capped = replace(
        validate_cfg,
        eval=replace(validate_cfg.eval, max_batches=max_batches),
    )
    return None, capped


def score_onnx_accuracy(
    config: OptimizeConfig,
    onnx_path: Path,
    *,
    eval_loader: DataLoader | None,
    validate_cfg: ClassifyValidateConfig | DetectValidateConfig | None,
) -> float:
    """Score one ONNX graph on the locked eval subset."""
    if isinstance(config, ClassifyOptimizeConfig):
        if eval_loader is None:
            raise ValueError("classifier sweep requires an eval loader")
        y_true, logits = collect_onnx_logits(onnx_path, eval_loader)
        metrics = compute_classification_metrics(y_true, logits)
        return float(metrics[TOP1])
    if not isinstance(validate_cfg, DetectValidateConfig):
        raise ValueError("YOLO sweep requires a detection validate config")
    metrics = evaluate_onnx_detector(validate_cfg, onnx_path)
    return float(metrics[MAP50_95])


def _benchmark_p50(config: OptimizeConfig, onnx_path: Path) -> float:
    stats = benchmark_onnx_cpu(
        onnx_path,
        image_size=config.export.image_size,
        batch_size=config.export.batch_size,
        warmup=config.benchmark.warmup,
        runs=config.benchmark.runs,
        intra_op_threads=config.benchmark.intra_op_threads,
    )
    return float(stats["p50"])


def _measure_row(
    config: OptimizeConfig,
    onnx_path: Path,
    *,
    name: str,
    settings: QuantizationConfig | None,
    fp32_accuracy: float | None,
    eval_loader: DataLoader | None,
    validate_cfg: ClassifyValidateConfig | DetectValidateConfig | None,
) -> SweepRow:
    try:
        p50_ms = _benchmark_p50(config, onnx_path)
        accuracy = score_onnx_accuracy(
            config,
            onnx_path,
            eval_loader=eval_loader,
            validate_cfg=validate_cfg,
        )
        delta = (
            None if fp32_accuracy is None else float(fp32_accuracy) - float(accuracy)
        )
        return SweepRow(
            name=name,
            format="" if settings is None else settings.format,
            activation_type="" if settings is None else settings.activation_type,
            weight_type="" if settings is None else settings.weight_type,
            reduce_range=(
                "" if settings is None else str(settings.reduce_range).lower()
            ),
            per_channel="" if settings is None else str(settings.per_channel).lower(),
            calibrate_method="" if settings is None else settings.calibrate_method,
            p50_ms=p50_ms,
            accuracy=accuracy,
            delta_vs_fp32=0.0 if settings is None else delta,
        )
    except Exception as exc:  # noqa: BLE001 — keep the rest of the grid
        return SweepRow(
            name=name,
            format="" if settings is None else settings.format,
            activation_type="" if settings is None else settings.activation_type,
            weight_type="" if settings is None else settings.weight_type,
            reduce_range=(
                "" if settings is None else str(settings.reduce_range).lower()
            ),
            per_channel="" if settings is None else str(settings.per_channel).lower(),
            calibrate_method="" if settings is None else settings.calibrate_method,
            p50_ms=None,
            accuracy=None,
            delta_vs_fp32=None,
            error=str(exc),
        )


def markdown_table_cell(value: str) -> str:
    """Return ``value`` as one markdown table cell.

    Exception text may contain newlines or ``|``. Collapse whitespace so a
    failed variant stays on a single row, then escape pipes. Apply this once
    when writing the report so stored errors stay unescaped.
    """
    return " ".join(value.split()).replace("|", "\\|")


def accuracy_metric_name(config: OptimizeConfig) -> str:
    """Return the accuracy column name for ``config``."""
    if isinstance(config, DetectOptimizeConfig):
        return MAP50_95
    return TOP1


def count_eval_images(
    eval_loader: DataLoader | None,
    validate_cfg: ClassifyValidateConfig | DetectValidateConfig | None,
) -> int:
    """Return how many eval images the sweep scores.

    Args:
        eval_loader: Capped classifier eval loader, or ``None`` for YOLO.
        validate_cfg: Capped detection validate config for YOLO.

    Returns:
        Images in the classifier loader, or YOLO val images under the cap.
    """
    if eval_loader is not None:
        return len(eval_loader.dataset)
    if not isinstance(validate_cfg, DetectValidateConfig):
        raise ValueError("YOLO sweep requires a detection validate config")
    if not validate_cfg.eval.yolo_data_yaml:
        raise ValueError("eval.yolo_data_yaml is required for detection eval")
    pairs = list_yolo_val_pairs(
        validate_cfg.eval.yolo_data_yaml,
        max_images=yolo_eval_max_images(validate_cfg),
    )
    return len(pairs)


def write_sweep_markdown(
    path: Path,
    *,
    config_path: Path,
    config: OptimizeConfig,
    rows: list[SweepRow],
    eval_images: int,
    environment: dict,
) -> Path:
    """Write the sweep table and CPU environment header."""
    metric = accuracy_metric_name(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Quantization sweep: {config_path.stem}",
        "",
        f"- config: `{config_path}`",
        f"- architecture: `{config.model.architecture}` `{config.model.variant}`",
        f"- eval images: {int(eval_images)}",
        f"- accuracy metric: `{metric}`",
        f"- calibration samples: {int(config.calibration.num_samples)}",
        f"- CPU: {environment.get('cpu_model') or 'unknown'}",
        (
            f"- AVX2: {bool(environment.get('avx2'))}; "
            f"AVX-512: {bool(environment.get('avx512'))}; "
            f"VNNI: {bool(environment.get('vnni'))}"
        ),
        f"- ORT: {environment.get('ort_version') or 'unknown'}",
        "",
        (
            f"| variant | format | activation_type | weight_type | reduce_range | "
            f"per_channel | calibrate_method | p50_ms | {metric} | "
            f"delta_vs_fp32 | error |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        p50 = "" if row.p50_ms is None else f"{row.p50_ms:.3f}"
        accuracy = "" if row.accuracy is None else f"{row.accuracy:.4f}"
        delta = "" if row.delta_vs_fp32 is None else f"{row.delta_vs_fp32:.4f}"
        error = markdown_table_cell(row.error)
        lines.append(
            f"| {row.name} | {row.format} | {row.activation_type} | "
            f"{row.weight_type} | {row.reduce_range} | {row.per_channel} | "
            f"{row.calibrate_method} | {p50} | "
            f"{accuracy} | {delta} | {error} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_quant_sweep(
    config: OptimizeConfig,
    *,
    config_path: Path,
    output: Path,
    eval_limit: int = DEFAULT_EVAL_LIMIT,
    calib_loader: DataLoader | None = None,
    eval_loader: DataLoader | None = None,
    validate_config_path: Path | None = None,
    calib_memory_mb: int = DEFAULT_CALIBRATION_MEMORY_MB,
) -> Path:
    """Run the INT8 grid for ``config`` and write the markdown report.

    Args:
        config: Loaded classify or detect optimize config.
        config_path: Path used for report naming and sibling validate lookup.
        output: Markdown report path.
        eval_limit: Maximum eval images for accuracy.
        calib_loader: Optional calibration loader (tests).
        eval_loader: Optional classifier eval loader (tests).
        validate_config_path: Optional validate YAML override.
        calib_memory_mb: Memory one calibration chunk may use, in MiB.

    Returns:
        ``output`` after the report is written.
    """
    if eval_limit <= 0:
        raise ValueError("eval_limit must be > 0")

    work_dir = Path(config.experiment.output_dir) / "quant_sweep"
    work_dir.mkdir(parents=True, exist_ok=True)
    config = _resolve_weights(config, download_dir=work_dir / "mlflow_ckpt")
    fp32_onnx = export_fp32_onnx(config, work_dir)
    loader = _build_calib_loader(config, onnx_path=fp32_onnx, calib_loader=calib_loader)
    scored_loader, validate_cfg = _load_eval_assets(
        config,
        config_path=config_path,
        eval_limit=eval_limit,
        eval_loader=eval_loader,
        validate_config_path=validate_config_path,
    )

    rows = [
        _measure_row(
            config,
            fp32_onnx,
            name="fp32",
            settings=None,
            fp32_accuracy=None,
            eval_loader=scored_loader,
            validate_cfg=validate_cfg,
        )
    ]
    fp32_accuracy = rows[0].accuracy
    num_samples = int(config.calibration.num_samples)
    if calib_loader is not None:
        num_samples = min(num_samples, max(1, len(calib_loader.dataset)))

    for settings in iter_sweep_variants(sweep_quantization_base(config, fp32_onnx)):
        name = variant_name(settings)
        int8_path = work_dir / f"{name}.onnx"
        try:
            quantize_onnx_static(
                fp32_onnx,
                int8_path,
                loader,
                num_samples=num_samples,
                quantization=settings,
                memory_mb=calib_memory_mb,
            )
        except Exception as exc:  # noqa: BLE001 — keep the rest of the grid
            rows.append(
                SweepRow(
                    name=name,
                    format=settings.format,
                    activation_type=settings.activation_type,
                    weight_type=settings.weight_type,
                    reduce_range=str(settings.reduce_range).lower(),
                    per_channel=str(settings.per_channel).lower(),
                    calibrate_method=settings.calibrate_method,
                    p50_ms=None,
                    accuracy=None,
                    delta_vs_fp32=None,
                    error=str(exc),
                )
            )
            continue
        rows.append(
            _measure_row(
                config,
                int8_path,
                name=name,
                settings=settings,
                fp32_accuracy=fp32_accuracy,
                eval_loader=scored_loader,
                validate_cfg=validate_cfg,
            )
        )

    environment = collect_benchmark_environment()
    return write_sweep_markdown(
        output,
        config_path=config_path,
        config=config,
        rows=rows,
        eval_images=count_eval_images(scored_loader, validate_cfg),
        environment=environment,
    )


def main(argv: list[str] | None = None) -> int:
    """Load an optimize config, run the sweep, and write the report."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1

    config_path = Path(args.config)
    config = load_optimize_config(config_path, model_uri=args.model_uri)
    output = Path(args.output) if args.output else default_output_path(config_path)
    written = run_quant_sweep(
        config,
        config_path=config_path,
        output=output,
        eval_limit=int(args.eval_limit),
        calib_memory_mb=int(args.calib_memory_mb),
    )
    print(f"Wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
