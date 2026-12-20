"""ONNX Runtime INT8 quantization for classifiers and YOLO sweep graphs."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from models.data.datasets import (
    DEFAULT_SELECTION_FRACTION,
    DEFAULT_SELECTION_SEED,
    ClassificationSubset,
    YoloImageDataset,
    build_dataset,
    classification_labels,
    stratified_sample_indices,
)
from models.data.transforms import load_transform_recipe
from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    QuantizationConfig,
)

# Independent of export.batch_size when the ONNX batch axis is dynamic.
DEFAULT_CALIBRATION_BATCH_SIZE = 32
# Ultralytics INT8 keeps decode / activation ops in float; only weighted ops
# are quantized, plus the detect-head output convolutions stay excluded.
_YOLO_WEIGHTED_OPS = frozenset({"Conv", "Gemm", "MatMul"})
_YOLO_HEAD_INDEX_RE = re.compile(r"/model\.(\d+)/")


class OrtCalibrationReader:
    """ONNX Runtime calibration data reader over a PyTorch loader."""

    def __init__(
        self,
        loader: DataLoader,
        input_name: str,
        num_samples: int,
    ):
        """Store loader settings for sequential calibration reads."""
        self.loader = loader
        self.input_name = input_name
        self.num_samples = num_samples
        self._iter: Iterator[Any] | None = None
        self._seen = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration batch or ``None`` when finished."""
        if self._iter is None:
            self._iter = iter(self.loader)
            self._seen = 0
        if self._seen >= self.num_samples:
            return None
        try:
            images, _targets = next(self._iter)
        except StopIteration:
            return None
        array = images.detach().cpu().numpy().astype(np.float32)
        remaining = self.num_samples - self._seen
        if array.shape[0] > remaining:
            array = array[:remaining]
        self._seen += int(array.shape[0])
        return {self.input_name: array}

    def rewind(self) -> None:
        """Reset the reader so calibration can make another pass."""
        self._iter = None
        self._seen = 0


def onnx_input_name(onnx_path: Path, *, default: str = "input") -> str:
    """Return the first graph input name, or ``default`` when unreadable.

    Classifier exports use ``input``. Ultralytics YOLO ONNX uses ``images``.
    Dummy test graphs that are not valid ONNX fall back to ``default``.

    Args:
        onnx_path: Exported ONNX graph.
        default: Name used when the graph cannot be loaded.

    Returns:
        ONNX input tensor name.
    """
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
    except Exception:  # noqa: BLE001 — dummy graphs still need a reader name
        return default
    if not model.graph.input:
        return default
    name = str(model.graph.input[0].name or "").strip()
    return name or default


def onnx_static_batch_size(onnx_path: Path) -> int | None:
    """Return the static input batch size, or ``None`` when it is dynamic.

    Args:
        onnx_path: Exported ONNX graph.

    Returns:
        Positive batch size when dim 0 is a fixed integer, otherwise ``None``.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    if not model.graph.input:
        return None
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if not dims:
        return None
    batch = dims[0]
    if batch.dim_param or not batch.dim_value:
        return None
    return int(batch.dim_value)


def calibration_loader_batch_size(
    *,
    num_samples: int,
    onnx_path: Path | None = None,
) -> int:
    """Choose a calibration batch size from the exported graph.

    A static batch axis must be fed that many images at a time. A dynamic
    axis (or a missing graph) uses ``DEFAULT_CALIBRATION_BATCH_SIZE``, capped
    by ``num_samples``, independently of ``export.batch_size``.

    Args:
        num_samples: Calibration sample count.
        onnx_path: Optional exported FP32 ONNX path.

    Returns:
        DataLoader batch size, at least 1.
    """
    cap = max(1, int(num_samples))
    if onnx_path is not None and Path(onnx_path).is_file():
        static = onnx_static_batch_size(Path(onnx_path))
        if static is not None:
            return max(1, static)
    return max(1, min(DEFAULT_CALIBRATION_BATCH_SIZE, cap))


def build_calibration_loader(
    config: ClassifyOptimizeConfig,
    *,
    onnx_path: Path | None = None,
) -> DataLoader:
    """Build a DataLoader over a stratified calibration subset.

    Args:
        config: Classifier optimize config with a calibration dataset.
        onnx_path: Optional FP32 ONNX used to pick the loader batch size.

    Returns:
        Loader over at most ``calibration.num_samples`` images.

    Raises:
        ValueError: ``calibration.dataset`` is missing.
    """
    spec = config.calibration.dataset
    if spec is None:
        raise ValueError("calibration.dataset is required for classifier int8")

    transforms = load_transform_recipe(
        config.calibration.transforms_recipe,
        image_size=config.export.image_size,
    )
    dataset = build_dataset(
        name=spec.name,
        split=spec.split,
        root=spec.root,
        transform=transforms.val,
        fraction=DEFAULT_SELECTION_FRACTION,
        seed=DEFAULT_SELECTION_SEED,
    )
    labels = classification_labels(dataset)
    sample_n = min(int(config.calibration.num_samples), len(dataset))
    indices = stratified_sample_indices(
        labels,
        sample_n,
        seed=int(config.calibration.seed),
    )
    subset = ClassificationSubset(dataset, indices)
    batch_size = calibration_loader_batch_size(
        num_samples=len(subset),
        onnx_path=onnx_path,
    )
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.calibration.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def letterbox_yolo_image(image: Image.Image, image_size: int) -> torch.Tensor:
    """Letterbox a PIL image to a square YOLO tensor in ``[0, 1]``.

    Args:
        image: RGB detection image.
        image_size: Square export size.

    Returns:
        Float32 CHW tensor of shape ``(3, image_size, image_size)``.
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    scale = min(image_size / max(width, 1), image_size / max(height, 1))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    resized = rgb.resize((new_w, new_h), resampling)
    canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    canvas.paste(resized, ((image_size - new_w) // 2, (image_size - new_h) // 2))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class YoloLetterboxTransform:
    """Callable letterbox transform for YOLO calibration images."""

    def __init__(self, image_size: int):
        """Store the square export size.

        Args:
            image_size: Square export size in pixels.
        """
        self.image_size = int(image_size)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Letterbox ``image`` to ``image_size``.

        Args:
            image: RGB detection image.

        Returns:
            Float32 CHW tensor.
        """
        return letterbox_yolo_image(image, self.image_size)


def build_yolo_calibration_loader(
    config: DetectOptimizeConfig,
    *,
    onnx_path: Path | None = None,
) -> DataLoader:
    """Build a YOLO calibration loader from the train split.

    Samples up to ``calibration.num_samples`` images with ``calibration.seed``.
    Images are letterboxed and scaled to ``[0, 1]``, matching YOLO ONNX input.

    Args:
        config: YOLO optimize config with a calibration dataset.
        onnx_path: Optional FP32 ONNX used to pick the loader batch size.

    Returns:
        Loader over the sampled calibration images.

    Raises:
        ValueError: ``calibration.dataset`` is missing.
    """
    spec = config.calibration.dataset
    if spec is None:
        raise ValueError("calibration.dataset is required for YOLO int8 sweep")
    root = spec.root or config.calibration.yolo_data_yaml
    if not root:
        raise ValueError("YOLO calibration requires a dataset root or data YAML")
    dataset = YoloImageDataset(
        root,
        split=spec.split,
        transform=YoloLetterboxTransform(config.export.image_size),
    )
    sample_n = min(int(config.calibration.num_samples), len(dataset))
    rng = random.Random(int(config.calibration.seed))
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    subset = Subset(dataset, sorted(indices[:sample_n]))
    batch_size = calibration_loader_batch_size(
        num_samples=len(subset),
        onnx_path=onnx_path,
    )
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _yolo_detect_head_pattern(graph: Any) -> re.Pattern[str]:
    """Return the Ultralytics pattern for detect-head output convolutions.

    Args:
        graph: ONNX ``GraphProto`` whose node names may include ``/model.N/``.

    Returns:
        Pattern matching the last ``/model.N/`` block's bare Conv / dfl nodes.
    """
    head = max(
        (
            int(match[1])
            for node in graph.node
            if (match := _YOLO_HEAD_INDEX_RE.search(node.name))
        ),
        default=-1,
    )
    return re.compile(rf".*/model\.{head}/((?!.*/conv/).*/Conv(Transpose)?$|dfl/)")


def yolo_nodes_to_exclude(onnx_path: Path) -> list[str]:
    """Return YOLO nodes that Ultralytics INT8 leaves in float.

    Non-weighted ops such as ``Concat`` and ``Sigmoid`` stay excluded so a
    single INT8 scale is not shared across box pixels and class scores. The
    detect-head output convolutions are excluded as well.

    Args:
        onnx_path: FP32 YOLO ONNX graph.

    Returns:
        Node names to pass as ``quantization.nodes_to_exclude``.
    """
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    head = _yolo_detect_head_pattern(model.graph)
    return [
        node.name
        for node in model.graph.node
        if node.op_type not in _YOLO_WEIGHTED_OPS or head.match(node.name)
    ]


def quantize_onnx_static(
    fp32_onnx: Path,
    int8_onnx: Path,
    loader: DataLoader,
    *,
    num_samples: int,
    quantization: QuantizationConfig | None = None,
) -> Path:
    """Static INT8 quantization with ONNX Runtime.

    Args:
        fp32_onnx: Source FP32 ONNX graph.
        int8_onnx: Destination INT8 ONNX path.
        loader: Calibration DataLoader whose batches match the graph.
        num_samples: Maximum calibration images to consume.
        quantization: Resolved ORT settings. ``None`` uses the historical
            defaults (QDQ, QInt8, MinMax, per-tensor).

    Returns:
        ``int8_onnx`` after quantization.
    """
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.calibrate import CalibrationDataReader
    from onnxruntime.quantization.shape_inference import quant_pre_process

    settings = quantization or QuantizationConfig()
    quant_format = {
        "qdq": QuantFormat.QDQ,
        "qoperator": QuantFormat.QOperator,
    }[settings.format]
    quant_type = {
        "quint8": QuantType.QUInt8,
        "qint8": QuantType.QInt8,
    }
    calibrate_method = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }[settings.calibrate_method]

    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    preprocessed = fp32_onnx.with_name(fp32_onnx.stem + "_preprocessed.onnx")
    quant_pre_process(
        input_model_path=str(fp32_onnx),
        output_model_path=str(preprocessed),
    )
    input_name = onnx_input_name(preprocessed)

    class Reader(CalibrationDataReader):
        """Adapter around ``OrtCalibrationReader``."""

        def __init__(self) -> None:
            self._inner = OrtCalibrationReader(
                loader=loader,
                input_name=input_name,
                num_samples=num_samples,
            )

        def get_next(self) -> dict[str, np.ndarray] | None:
            return self._inner.get_next()

        def rewind(self) -> None:
            self._inner.rewind()

    try:
        quantize_static(
            model_input=str(preprocessed),
            model_output=str(int8_onnx),
            calibration_data_reader=Reader(),
            quant_format=quant_format,
            activation_type=quant_type[settings.activation_type],
            weight_type=quant_type[settings.weight_type],
            per_channel=settings.per_channel,
            reduce_range=settings.reduce_range,
            calibrate_method=calibrate_method,
            nodes_to_exclude=settings.nodes_to_exclude,
            op_types_to_quantize=settings.op_types_to_quantize,
        )
    finally:
        if preprocessed.exists() and preprocessed != fp32_onnx:
            preprocessed.unlink(missing_ok=True)
    return int8_onnx


def quantize_onnx_dynamic(fp32_onnx: Path, dynamic_onnx: Path) -> Path:
    """Dynamic INT8 quantization with ONNX Runtime (weights only).

    Activations stay in float; only weights are quantized to signed INT8.
    No calibration dataset is required.

    Args:
        fp32_onnx: Source FP32 ONNX graph.
        dynamic_onnx: Destination dynamic INT8 ONNX path.

    Returns:
        ``dynamic_onnx`` after quantization.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dynamic_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(dynamic_onnx),
        weight_type=QuantType.QInt8,
    )
    return dynamic_onnx
