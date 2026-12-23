"""Load and validate YAML optimization / export configs.

Mirrors training: architecture selects ``ClassifyOptimizeConfig`` or
``DetectOptimizeConfig``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.architectures.yolo import _YOLO_VARIANTS
from models.data.specs import DatasetSpec
from models.data.transforms import resolve_config_recipe_pin
from models.job_config import (
    JOB_DATASET_KEYS,
    MLFLOW_MODEL_KEYS,
    materialize_job_dataset,
    optional_mapping,
    reject_unknown_keys,
    require_job_dataset,
    resolve_yolo_dataset,
)
from models.optimization.formats import (
    DEFAULT_FORMATS,
    DETECT_FORMATS,
    INT8_FORMATS,
    SUPPORTED_FORMATS,
)
from models.training.config import _reject_disabled_mlflow

_CLASSIFY_ARCHITECTURES = frozenset({"resnet", "efficientnet"})
_DETECT_ARCHITECTURES = frozenset({"yolo"})
_SUPPORTED_ARCHITECTURES = _CLASSIFY_ARCHITECTURES | _DETECT_ARCHITECTURES
_TOP_LEVEL_KEYS = frozenset(
    {
        "experiment",
        "model",
        "export",
        "calibration",
        "quantization",
        "benchmark",
        "tensorrt",
        "mlflow",
    }
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir"})
_EXPORT_KEYS = frozenset({"formats", "image_size", "batch_size", "opset", "output"})
# What a classifier graph outputs: class logits, or the penultimate-layer
# embeddings (F5 similarity search).
EXPORT_OUTPUT_LOGITS = "logits"
EXPORT_OUTPUT_EMBEDDINGS = "embeddings"
_EXPORT_OUTPUTS = frozenset({EXPORT_OUTPUT_LOGITS, EXPORT_OUTPUT_EMBEDDINGS})
_CLASSIFY_CALIB_KEYS = frozenset(
    {"dataset", "transforms", "num_samples", "seed", "num_workers"}
)
_DETECT_CALIB_KEYS = frozenset({"dataset", "num_samples", "seed"})
_BENCHMARK_KEYS = frozenset({"warmup", "runs", "intra_op_threads", "batch_sizes"})
_QUANTIZATION_KEYS = frozenset(
    {
        "format",
        "activation_type",
        "weight_type",
        "per_channel",
        "reduce_range",
        "calibrate_method",
        "nodes_to_exclude",
        "op_types_to_quantize",
    }
)
_QUANT_FORMATS = frozenset({"qdq", "qoperator"})
_QUANT_TYPES = frozenset({"quint8", "qint8"})
_CALIBRATE_METHODS = frozenset({"minmax", "entropy", "percentile"})
_TENSORRT_KEYS = frozenset({"workspace_gb"})
_MLFLOW_KEYS = frozenset({"enabled"})
_DEFAULT_BENCHMARK_WARMUP = 10
_DEFAULT_BENCHMARK_RUNS = 100
_DEFAULT_INTRA_OP_THREADS = 0
_DEFAULT_BATCH_SIZES = (1,)
_DEFAULT_QUANT_FORMAT = "qdq"
_DEFAULT_ACTIVATION_TYPE = "qint8"
_DEFAULT_WEIGHT_TYPE = "qint8"
_DEFAULT_PER_CHANNEL = False
_DEFAULT_REDUCE_RANGE = False
_DEFAULT_CALIBRATE_METHOD = "minmax"
_DEFAULT_CALIB_NUM_SAMPLES = 512
_DEFAULT_CALIB_SEED = 42


@dataclass
class OptimizeExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str


@dataclass
class OptimizeModelConfig:
    """Model to export.

    Requires a catalog/MLflow identity (``model_id``, ``mlflow_model_uri``,
    ``mlflow_model_name``, or CLI ``--model-uri``). Aliases resolve via
    Postgres. Optional ``weights_path`` overrides the checkpoint file.
    """

    architecture: str
    variant: str
    weights_path: str | None = None
    num_classes: int | None = None
    model_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
    mlflow_model_alias: str | None = None


@dataclass
class ExportConfig:
    """Requested export formats and tensor shapes."""

    formats: list[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))
    image_size: int = 224
    batch_size: int = 1
    opset: int = 18
    output: str = EXPORT_OUTPUT_LOGITS


@dataclass
class ClassifyCalibrationConfig:
    """Calibration data for classifier static int8.

    ``num_samples`` images are drawn from ``dataset.split`` with a
    class-stratified sampler seeded by ``seed``. Loader batch size is chosen
    from the exported ONNX graph, independently of ``export.batch_size`` when
    the batch axis is dynamic.
    """

    dataset: DatasetSpec | None = None
    transforms_recipe: str = ""
    transforms_name: str = ""
    transforms_version: str = ""
    num_samples: int = _DEFAULT_CALIB_NUM_SAMPLES
    seed: int = _DEFAULT_CALIB_SEED
    num_workers: int = 4


@dataclass
class DetectCalibrationConfig:
    """Calibration data for YOLO int8 exports, resolved from ``dataset_id``."""

    dataset: DatasetSpec | None = None
    dataset_id: str | None = None
    yolo_data_yaml: str | None = None
    num_samples: int = _DEFAULT_CALIB_NUM_SAMPLES
    seed: int = _DEFAULT_CALIB_SEED


@dataclass
class BenchmarkConfig:
    """ORT and PyTorch latency measurement knobs."""

    warmup: int = _DEFAULT_BENCHMARK_WARMUP
    runs: int = _DEFAULT_BENCHMARK_RUNS
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS
    batch_sizes: list[int] = field(default_factory=lambda: list(_DEFAULT_BATCH_SIZES))


@dataclass
class QuantizationConfig:
    """ORT static INT8 quantization knobs.

    Defaults match the classifier settings that were previously hard-coded
    in ``ort_quantize.quantize_onnx_static``: QDQ, signed INT8 activations
    and weights, MinMax calibration, per-tensor weights, and no range
    reduction.
    """

    format: str = _DEFAULT_QUANT_FORMAT
    activation_type: str = _DEFAULT_ACTIVATION_TYPE
    weight_type: str = _DEFAULT_WEIGHT_TYPE
    per_channel: bool = _DEFAULT_PER_CHANNEL
    reduce_range: bool = _DEFAULT_REDUCE_RANGE
    calibrate_method: str = _DEFAULT_CALIBRATE_METHOD
    nodes_to_exclude: list[str] | None = None
    op_types_to_quantize: list[str] | None = None

    def to_manifest(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of the resolved settings.

        Returns:
            Mapping with every ``quantization:`` key, using ``None`` for
            omitted node / op-type lists.
        """
        return {
            "format": self.format,
            "activation_type": self.activation_type,
            "weight_type": self.weight_type,
            "per_channel": self.per_channel,
            "reduce_range": self.reduce_range,
            "calibrate_method": self.calibrate_method,
            "nodes_to_exclude": (
                list(self.nodes_to_exclude)
                if self.nodes_to_exclude is not None
                else None
            ),
            "op_types_to_quantize": (
                list(self.op_types_to_quantize)
                if self.op_types_to_quantize is not None
                else None
            ),
        }


def quantization_mlflow_params(settings: QuantizationConfig) -> dict[str, str]:
    """Flatten resolved quantization settings into MLflow params.

    Args:
        settings: Parsed ``quantization:`` block.

    Returns:
        ``quant_*`` string params suitable for ``log_optimize_run``.
    """

    def _list_txt(values: list[str] | None) -> str:
        if not values:
            return ""
        return ",".join(values)

    return {
        "quant_format": settings.format,
        "quant_activation_type": settings.activation_type,
        "quant_weight_type": settings.weight_type,
        "quant_per_channel": str(settings.per_channel).lower(),
        "quant_reduce_range": str(settings.reduce_range).lower(),
        "quant_calibrate_method": settings.calibrate_method,
        "quant_nodes_to_exclude": _list_txt(settings.nodes_to_exclude),
        "quant_op_types_to_quantize": _list_txt(settings.op_types_to_quantize),
    }


@dataclass
class TensorRTConfig:
    """TensorRT builder knobs (used when engines are requested)."""

    workspace_gb: float = 4.0


@dataclass
class ClassifyOptimizeConfig:
    """Optimize config for ResNet / EfficientNet."""

    experiment: OptimizeExperimentConfig
    model: OptimizeModelConfig
    export: ExportConfig
    calibration: ClassifyCalibrationConfig
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    tensorrt: TensorRTConfig = field(default_factory=TensorRTConfig)
    source_path: Path | None = None


@dataclass
class DetectOptimizeConfig:
    """Optimize config for YOLO."""

    experiment: OptimizeExperimentConfig
    model: OptimizeModelConfig
    export: ExportConfig
    calibration: DetectCalibrationConfig
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    tensorrt: TensorRTConfig = field(default_factory=TensorRTConfig)
    source_path: Path | None = None


OptimizeConfig = ClassifyOptimizeConfig | DetectOptimizeConfig


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if value is None:
        raise ValueError(f"Missing required config section: {key}")
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return value


def _parse_experiment(
    exp_raw: dict[str, Any], config_path: Path
) -> OptimizeExperimentConfig:
    name = str(exp_raw.get("name") or config_path.stem)
    output_dir = str(exp_raw.get("output_dir") or f"models/artifacts/{name}")
    return OptimizeExperimentConfig(name=name, output_dir=output_dir)


def _parse_export(export_raw: dict[str, Any], *, detect: bool = False) -> ExportConfig:
    formats_raw = export_raw.get("formats", list(DEFAULT_FORMATS))
    if not isinstance(formats_raw, list) or not formats_raw:
        raise ValueError("export.formats must be a non-empty list")
    formats = [str(item).lower() for item in formats_raw]
    allowed = DETECT_FORMATS if detect else SUPPORTED_FORMATS
    unknown = set(formats) - allowed
    if unknown:
        raise ValueError(
            f"Unsupported export formats {sorted(unknown)}. "
            f"Choose from {sorted(allowed)}"
        )

    image_size = int(export_raw.get("image_size", 224))
    batch_size = int(export_raw.get("batch_size", 1))
    opset = int(export_raw.get("opset", 18))
    if image_size <= 0:
        raise ValueError("export.image_size must be > 0")
    if batch_size <= 0:
        raise ValueError("export.batch_size must be > 0")
    if opset <= 0:
        raise ValueError("export.opset must be > 0")
    output = _parse_choice(
        export_raw.get("output"),
        field="export.output",
        allowed=_EXPORT_OUTPUTS,
        default=EXPORT_OUTPUT_LOGITS,
    )
    if detect and output != EXPORT_OUTPUT_LOGITS:
        raise ValueError("export.output: embeddings is only supported for classifiers")
    return ExportConfig(
        formats=formats,
        image_size=image_size,
        batch_size=batch_size,
        opset=opset,
        output=output,
    )


def _parse_batch_sizes(value: Any) -> list[int]:
    """Return a non-empty list of unique positive batch sizes.

    Args:
        value: Raw ``benchmark.batch_sizes`` value, or ``None`` for the default.

    Returns:
        Parsed batch sizes, preserving request order.
    """
    if value is None:
        return list(_DEFAULT_BATCH_SIZES)
    if not isinstance(value, list) or not value:
        raise ValueError("benchmark.batch_sizes must be a non-empty list of integers")
    sizes: list[int] = []
    seen: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("benchmark.batch_sizes entries must be integers")
        if item <= 0:
            raise ValueError("benchmark.batch_sizes entries must be > 0")
        if item in seen:
            raise ValueError("benchmark.batch_sizes entries must be unique")
        seen.add(item)
        sizes.append(item)
    return sizes


def _parse_benchmark(bench_raw: dict[str, Any]) -> BenchmarkConfig:
    warmup = int(bench_raw.get("warmup", _DEFAULT_BENCHMARK_WARMUP))
    runs = int(bench_raw.get("runs", _DEFAULT_BENCHMARK_RUNS))
    intra_op_threads = int(bench_raw.get("intra_op_threads", _DEFAULT_INTRA_OP_THREADS))
    if warmup < 0:
        raise ValueError("benchmark.warmup must be >= 0")
    if runs <= 0:
        raise ValueError("benchmark.runs must be > 0")
    if intra_op_threads < 0:
        raise ValueError("benchmark.intra_op_threads must be >= 0")
    return BenchmarkConfig(
        warmup=warmup,
        runs=runs,
        intra_op_threads=intra_op_threads,
        batch_sizes=_parse_batch_sizes(bench_raw.get("batch_sizes")),
    )


def _parse_choice(
    value: Any, *, field: str, allowed: frozenset[str], default: str
) -> str:
    if value is None:
        return default
    choice = str(value).strip().lower()
    if choice not in allowed:
        raise ValueError(f"{field} must be one of {sorted(allowed)}, got {value!r}")
    return choice


def _parse_bool(value: Any, *, field: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _parse_int(value: Any, *, field: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _parse_calibration_sample_settings(
    calib_raw: dict[str, Any],
) -> tuple[int, int]:
    """Return ``(num_samples, seed)`` from a calibration mapping."""
    num_samples = _parse_int(
        calib_raw.get("num_samples"),
        field="calibration.num_samples",
        default=_DEFAULT_CALIB_NUM_SAMPLES,
    )
    seed = _parse_int(
        calib_raw.get("seed"),
        field="calibration.seed",
        default=_DEFAULT_CALIB_SEED,
    )
    if num_samples <= 0:
        raise ValueError("calibration.num_samples must be > 0")
    return num_samples, seed


def _parse_optional_name_list(value: Any, *, field: str) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of strings or null")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} entries must be non-empty strings")
        names.append(item)
    return names


def _parse_quantization(quant_raw: dict[str, Any]) -> QuantizationConfig:
    return QuantizationConfig(
        format=_parse_choice(
            quant_raw.get("format"),
            field="quantization.format",
            allowed=_QUANT_FORMATS,
            default=_DEFAULT_QUANT_FORMAT,
        ),
        activation_type=_parse_choice(
            quant_raw.get("activation_type"),
            field="quantization.activation_type",
            allowed=_QUANT_TYPES,
            default=_DEFAULT_ACTIVATION_TYPE,
        ),
        weight_type=_parse_choice(
            quant_raw.get("weight_type"),
            field="quantization.weight_type",
            allowed=_QUANT_TYPES,
            default=_DEFAULT_WEIGHT_TYPE,
        ),
        per_channel=_parse_bool(
            quant_raw.get("per_channel"),
            field="quantization.per_channel",
            default=_DEFAULT_PER_CHANNEL,
        ),
        reduce_range=_parse_bool(
            quant_raw.get("reduce_range"),
            field="quantization.reduce_range",
            default=_DEFAULT_REDUCE_RANGE,
        ),
        calibrate_method=_parse_choice(
            quant_raw.get("calibrate_method"),
            field="quantization.calibrate_method",
            allowed=_CALIBRATE_METHODS,
            default=_DEFAULT_CALIBRATE_METHOD,
        ),
        nodes_to_exclude=_parse_optional_name_list(
            quant_raw.get("nodes_to_exclude"),
            field="quantization.nodes_to_exclude",
        ),
        op_types_to_quantize=_parse_optional_name_list(
            quant_raw.get("op_types_to_quantize"),
            field="quantization.op_types_to_quantize",
        ),
    )


def _parse_tensorrt(trt_raw: dict[str, Any]) -> TensorRTConfig:
    return TensorRTConfig(workspace_gb=float(trt_raw.get("workspace_gb", 4.0)))


def _parse_weights(model_raw: dict[str, Any]) -> str | None:
    """Return an explicit checkpoint path, or ``None`` if omitted.

    Auto ``<output_dir>/best.pt`` and MLflow downloads are resolved at
    optimize runtime (see ``resolve_optimize_checkpoint``).
    """
    weights_path = model_raw.get("weights_path")
    if weights_path is None or weights_path == "":
        return None
    weights = Path(str(weights_path))
    if not weights.exists():
        raise FileNotFoundError(f"model.weights_path not found: {weights}")
    return str(weights.resolve())


def _parse_mlflow_model_fields(model_raw: dict[str, Any]) -> dict[str, str | None]:
    """Parse catalog / MLflow identity fields from ``model:``."""
    model_id = model_raw.get("model_id")
    uri = model_raw.get("mlflow_model_uri")
    name = model_raw.get("mlflow_model_name")
    version = model_raw.get("mlflow_model_version")
    alias = model_raw.get("mlflow_model_alias")
    model_id_s = str(model_id).strip() if model_id not in (None, "") else None
    uri_s = str(uri).strip() if uri not in (None, "") else None
    name_s = str(name).strip() if name not in (None, "") else None
    version_s = str(version).strip() if version not in (None, "") else None
    alias_s = str(alias).strip() if alias not in (None, "") else None
    if uri_s and name_s:
        raise ValueError(
            "Provide only one of model.mlflow_model_uri or model.mlflow_model_name"
        )
    if version_s and alias_s:
        raise ValueError(
            "Provide only one of model.mlflow_model_version or model.mlflow_model_alias"
        )
    if (version_s or alias_s) and not name_s and not uri_s and not model_id_s:
        raise ValueError(
            "model.mlflow_model_version/alias require model.mlflow_model_name, "
            "model.mlflow_model_uri, or model.model_id"
        )
    if not uri_s and not name_s and not model_id_s:
        raise ValueError(
            "Optimize requires model.model_id, model.mlflow_model_uri, or "
            "model.mlflow_model_name (or CLI --model-uri)"
        )
    return {
        "model_id": model_id_s,
        "mlflow_model_uri": uri_s,
        "mlflow_model_name": name_s,
        "mlflow_model_version": version_s,
        "mlflow_model_alias": alias_s,
    }


def _reject_optimize_keys(raw: dict[str, Any], *, detect: bool) -> None:
    """Reject unknown optimize YAML keys before catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    model = optional_mapping(raw, "model", path="config") or {}
    reject_unknown_keys(model, MLFLOW_MODEL_KEYS, path="model")
    export = optional_mapping(raw, "export", path="config")
    if export is not None:
        reject_unknown_keys(export, _EXPORT_KEYS, path="export")
    calib = optional_mapping(raw, "calibration", path="config") or {}
    reject_unknown_keys(
        calib,
        _DETECT_CALIB_KEYS if detect else _CLASSIFY_CALIB_KEYS,
        path="calibration",
    )
    dataset = calib.get("dataset")
    if isinstance(dataset, dict):
        reject_unknown_keys(dataset, JOB_DATASET_KEYS, path="calibration.dataset")
    transforms = calib.get("transforms")
    if isinstance(transforms, dict):
        reject_unknown_keys(
            transforms, frozenset({"name", "version"}), path="calibration.transforms"
        )
    bench = optional_mapping(raw, "benchmark", path="config")
    if bench is not None:
        reject_unknown_keys(bench, _BENCHMARK_KEYS, path="benchmark")
    quant = optional_mapping(raw, "quantization", path="config")
    if quant is not None:
        reject_unknown_keys(quant, _QUANTIZATION_KEYS, path="quantization")
    trt = optional_mapping(raw, "tensorrt", path="config")
    if trt is not None:
        reject_unknown_keys(trt, _TENSORRT_KEYS, path="tensorrt")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


def _parse_classify_calibration(
    calib_raw: dict[str, Any], formats: list[str]
) -> ClassifyCalibrationConfig:
    needs_calib = bool(set(formats) & INT8_FORMATS)
    dataset_spec: DatasetSpec | None = None
    transforms_name = ""
    transforms_version = ""
    transforms_recipe = ""

    if needs_calib:
        ds_raw = calib_raw.get("dataset")
        spec = require_job_dataset(ds_raw, role="calibration.dataset")
        dataset_spec = materialize_job_dataset(spec, require_exists=True)
        transforms_name, transforms_version, transforms_recipe = (
            resolve_config_recipe_pin(calib_raw, field="calibration")
        )

    num_samples, seed = _parse_calibration_sample_settings(calib_raw)
    return ClassifyCalibrationConfig(
        dataset=dataset_spec,
        transforms_recipe=transforms_recipe,
        transforms_name=transforms_name,
        transforms_version=transforms_version,
        num_samples=num_samples,
        seed=seed,
        num_workers=int(calib_raw.get("num_workers", 4)),
    )


def _parse_detect_calibration(
    calib_raw: dict[str, Any], formats: list[str]
) -> DetectCalibrationConfig:
    needs_calib = bool(set(formats) & INT8_FORMATS)
    yolo_data_yaml: str | None = None

    dataset_spec: DatasetSpec | None = None
    dataset_id: str | None = None
    if needs_calib:
        spec = require_job_dataset(calib_raw.get("dataset"), role="calibration.dataset")
        dataset_spec, yolo_data_yaml = resolve_yolo_dataset(
            spec, role="calibration.dataset"
        )
        dataset_id = dataset_spec.dataset_id

    num_samples, seed = _parse_calibration_sample_settings(calib_raw)
    return DetectCalibrationConfig(
        dataset=dataset_spec,
        dataset_id=dataset_id,
        yolo_data_yaml=yolo_data_yaml,
        num_samples=num_samples,
        seed=seed,
    )


def load_optimize_config(
    path: str | Path,
    *,
    model_uri: str | None = None,
) -> OptimizeConfig:
    """Load an optimize YAML into a classify or detect config.

    Args:
        path: Path to a YAML file under ``configs/optimize/``.
        model_uri: Optional ``models:/name/version`` override (CLI ``--model-uri``).
            Applied before ``weights_path`` existence checks so a stale local
            checkpoint cannot block the override.

    Returns:
        ``ClassifyOptimizeConfig`` or ``DetectOptimizeConfig``.
    """
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Optimize config not found: {config_path}")

    with config_path.open() as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Optimize config root must be a mapping")

    _reject_disabled_mlflow(raw)

    exp_raw = _require_mapping(raw, "experiment")
    model_raw = _require_mapping(raw, "model")
    export_raw = raw.get("export") or {}
    if export_raw is not None and not isinstance(export_raw, dict):
        raise ValueError("export must be a mapping")
    calib_raw = raw.get("calibration") or {}
    if not isinstance(calib_raw, dict):
        raise ValueError("calibration must be a mapping")
    bench_raw = raw.get("benchmark") or {}
    if not isinstance(bench_raw, dict):
        raise ValueError("benchmark must be a mapping")
    quant_raw = raw.get("quantization") or {}
    if not isinstance(quant_raw, dict):
        raise ValueError("quantization must be a mapping")
    trt_raw = raw.get("tensorrt") or {}
    if not isinstance(trt_raw, dict):
        raise ValueError("tensorrt must be a mapping")

    if model_uri:
        # CLI override wins over YAML weights / catalog identity fields.
        model_raw = {
            **model_raw,
            "weights_path": None,
            "model_id": None,
            "mlflow_model_uri": model_uri,
            "mlflow_model_name": None,
            "mlflow_model_version": None,
            "mlflow_model_alias": None,
        }

    architecture = str(model_raw.get("architecture", "")).lower()
    _reject_optimize_keys(raw, detect=architecture in _DETECT_ARCHITECTURES)
    if architecture not in _SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Choose from {sorted(_SUPPORTED_ARCHITECTURES)}"
        )

    variant = str(model_raw.get("variant", ""))
    if architecture == "resnet" and variant not in _RESNET_BUILDERS:
        raise ValueError(f"Unknown ResNet variant '{variant}'")
    if architecture == "efficientnet" and variant not in _EFFICIENTNET_BUILDERS:
        raise ValueError(f"Unknown EfficientNet variant '{variant}'")
    if architecture == "yolo" and variant not in _YOLO_VARIANTS:
        if not variant.endswith(".pt"):
            raise ValueError(f"Unknown YOLO variant '{variant}'")

    export = _parse_export(export_raw, detect=architecture in _DETECT_ARCHITECTURES)
    experiment = _parse_experiment(exp_raw, config_path)
    weights_path = _parse_weights(model_raw)
    mlflow_fields = _parse_mlflow_model_fields(model_raw)
    quantization = _parse_quantization(quant_raw)
    benchmark = _parse_benchmark(bench_raw)
    tensorrt = _parse_tensorrt(trt_raw)

    if architecture in _CLASSIFY_ARCHITECTURES:
        num_classes = model_raw.get("num_classes")
        if num_classes is None:
            raise ValueError("model.num_classes is required for classifiers")
        num_classes = int(num_classes)
        if num_classes <= 0:
            raise ValueError("model.num_classes must be > 0")
        return ClassifyOptimizeConfig(
            experiment=experiment,
            model=OptimizeModelConfig(
                architecture=architecture,
                variant=variant,
                weights_path=weights_path,
                num_classes=num_classes,
                **mlflow_fields,
            ),
            export=export,
            calibration=_parse_classify_calibration(calib_raw, export.formats),
            quantization=quantization,
            benchmark=benchmark,
            tensorrt=tensorrt,
            source_path=config_path,
        )

    return DetectOptimizeConfig(
        experiment=experiment,
        model=OptimizeModelConfig(
            architecture=architecture,
            variant=variant,
            weights_path=weights_path,
            num_classes=(
                int(model_raw["num_classes"])
                if model_raw.get("num_classes") is not None
                else None
            ),
            **mlflow_fields,
        ),
        export=export,
        calibration=_parse_detect_calibration(calib_raw, export.formats),
        quantization=quantization,
        benchmark=benchmark,
        tensorrt=tensorrt,
        source_path=config_path,
    )
