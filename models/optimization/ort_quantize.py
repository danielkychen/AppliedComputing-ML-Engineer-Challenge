"""ONNX Runtime INT8 quantization for classifier and YOLO graphs."""

from __future__ import annotations

import contextlib
import logging
import random
import re
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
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
    OptimizeConfig,
    QuantizationConfig,
)

logger = logging.getLogger(__name__)

# Independent of export.batch_size when the ONNX batch axis is dynamic.
DEFAULT_CALIBRATION_BATCH_SIZE = 32
# Activation memory one calibration chunk may use. ONNX Runtime keeps every
# calibrated tensor for every image in a chunk, then copies them while it
# builds histograms, so a chunk costs about _CALIBRATION_MEMORY_OVERHEAD times
# the activations it holds.
DEFAULT_CALIBRATION_MEMORY_MB = 1024
_CALIBRATION_MEMORY_OVERHEAD = 3
# Chunk size when the graph's activation sizes cannot be read.
_FALLBACK_CHUNK_IMAGES = 8
# Ultralytics INT8 keeps decode / activation ops in float; only weighted ops
# are quantized, plus the detect-head output convolutions stay excluded.
_YOLO_WEIGHTED_OPS = frozenset({"Conv", "Gemm", "MatMul"})
_YOLO_HEAD_INDEX_RE = re.compile(r"/model\.(\d+)/")


class OrtCalibrationReader:
    """ONNX Runtime calibration data reader over a PyTorch loader.

    Each item is one ``session.run`` input. ``max_batch`` splits loader
    batches into smaller items for graphs with a dynamic batch axis.
    ``__len__`` and ``set_range`` let ONNX Runtime collect calibration data
    a few items at a time (``CalibStridedMinMax``) instead of holding every
    activation for every sample in memory at once.

    Call ``close`` when calibration ends. A half-read DataLoader iterator
    keeps its worker processes alive until it is closed.
    """

    def __init__(
        self,
        loader: DataLoader,
        input_name: str,
        num_samples: int,
        *,
        max_batch: int | None = None,
    ):
        """Store loader settings for sequential calibration reads.

        Args:
            loader: Calibration DataLoader yielding ``(images, targets)``.
            input_name: ONNX graph input name.
            num_samples: Maximum images to read.
            max_batch: Split loader batches into items of at most this many
                images. ``None`` keeps loader batches whole.
        """
        self.loader = loader
        self.input_name = input_name
        self.num_samples = num_samples
        self.max_batch = max_batch
        self._items: Iterator[np.ndarray] | None = None
        self._index = 0
        self._end: int | None = None

    def _iter_items(self) -> Iterator[np.ndarray]:
        """Return a generator over calibration arrays.

        The generator gets plain values, not ``self``: a generator that
        held the reader would form a reference cycle with ``self._items``,
        and only the cyclic garbage collector would then free the loader's
        worker processes.
        """
        return _calibration_items(self.loader, self.num_samples, self.max_batch)

    def _start(self) -> None:
        """Close any open pass and start reading from item 0."""
        self.close()
        self._items = self._iter_items()
        self._index = 0

    def _item_sizes(self) -> list[int]:
        """Return the image count of every item without loading images."""
        batch = self.loader.batch_size
        if batch is None:
            return [int(item.shape[0]) for item in self._iter_items()]
        total = min(int(self.num_samples), len(self.loader.dataset))
        sizes: list[int] = []
        for start in range(0, total, int(batch)):
            size = min(int(batch), total - start)
            step = self.max_batch or size
            sizes.extend(min(step, size - s) for s in range(0, size, step))
        return sizes

    def __len__(self) -> int:
        """Return how many items (``session.run`` calls) the reader yields."""
        return len(self._item_sizes())

    def set_range(self, start_index: int, end_index: int) -> None:
        """Limit the next reads to items ``[start_index, end_index)``.

        Args:
            start_index: First item to yield.
            end_index: Item index to stop before.
        """
        if self._items is None or start_index != self._index:
            self._start()
            for _ in range(start_index):
                if next(self._items, None) is None:
                    break
                self._index += 1
        self._end = end_index

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration batch or ``None`` when finished."""
        if self._items is None:
            self._start()
        if self._end is not None and self._index >= self._end:
            return None
        array = next(self._items, None)
        if array is None:
            return None
        self._index += 1
        return {self.input_name: array}

    def rewind(self) -> None:
        """Reset the reader so calibration can make another pass."""
        self.close()
        self._end = None

    def close(self) -> None:
        """Stop the current pass and shut down the loader's workers."""
        items, self._items = self._items, None
        self._index = 0
        if items is not None:
            items.close()


def _calibration_items(
    loader: DataLoader,
    num_samples: int,
    max_batch: int | None,
) -> Iterator[np.ndarray]:
    """Yield calibration arrays from ``loader``, capped at ``num_samples``.

    Args:
        loader: Calibration DataLoader yielding ``(images, targets)``.
        num_samples: Maximum images to yield.
        max_batch: Split loader batches into items of at most this many
            images. ``None`` keeps loader batches whole.

    Yields:
        Contiguous float32 arrays, one per ``session.run`` call.
    """
    seen = 0
    batches = iter(loader)
    try:
        for images, _targets in batches:
            if seen >= num_samples:
                return
            array = images.detach().cpu().numpy().astype(np.float32)
            array = array[: num_samples - seen]
            seen += int(array.shape[0])
            step = max_batch or int(array.shape[0])
            for start in range(0, int(array.shape[0]), step):
                yield np.ascontiguousarray(array[start : start + step])
    finally:
        shutdown = getattr(batches, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()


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

    Matches serving and Ultralytics inference ``LetterBox``: OpenCV linear
    resize, scale-up of small images, ``round(pad/2 ± 0.1)`` padding, and
    fill 114.

    Args:
        image: RGB detection image.
        image_size: Square export size.

    Returns:
        Float32 CHW tensor of shape ``(3, image_size, image_size)``.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    scale = min(image_size / max(orig_w, 1), image_size / max(orig_h, 1))
    new_w = max(int(round(orig_w * scale)), 1)
    new_h = max(int(round(orig_h * scale)), 1)
    if (orig_w, orig_h) != (new_w, new_h):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (image_size - new_w) / 2.0
    dh = (image_size - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(
        rgb,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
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
    Images are letterboxed with the serving OpenCV path and scaled to
    ``[0, 1]``, matching YOLO ONNX input.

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
        raise ValueError("calibration.dataset is required for YOLO INT8")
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


def resolve_quantization(config: OptimizeConfig, fp32_onnx: Path) -> QuantizationConfig:
    """Return ``config.quantization`` with YOLO's float nodes filled in.

    Classifier settings are returned as they are. A YOLO config without
    ``nodes_to_exclude`` keeps the decode and detect-head nodes in float, the
    same ones Ultralytics INT8 leaves out.

    Args:
        config: Loaded optimize config.
        fp32_onnx: FP32 graph used to name YOLO nodes.

    Returns:
        Quantization settings for :func:`quantize_onnx_static`.
    """
    base = config.quantization
    if isinstance(config, DetectOptimizeConfig) and base.nodes_to_exclude is None:
        return replace(base, nodes_to_exclude=yolo_nodes_to_exclude(fp32_onnx))
    return base


def _infer_shapes_at(model: Any, image_size: int) -> Any:
    """Return ``model`` shape-inferred for one ``image_size`` square image."""
    import onnx
    from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed

    graph_input = model.graph.input[0]
    channels = graph_input.type.tensor_type.shape.dim[1].dim_value
    # Drop shapes inferred for symbolic sizes so they are worked out again.
    del model.graph.value_info[:]
    make_input_shape_fixed(
        model.graph, graph_input.name, [1, channels, image_size, image_size]
    )
    return onnx.shape_inference.infer_shapes(model)


def calibration_bytes_per_image(
    onnx_path: Path, *, image_size: int | None = None
) -> int | None:
    """Estimate the float activation bytes one image produces in a graph.

    Sums every float tensor in ``value_info`` and the graph outputs, leaving
    out the batch axis. Run it on a shape-inferred graph (after
    ``quant_pre_process``). It is an upper bound on what calibration keeps,
    because ONNX Runtime calibrates only the inputs and outputs of quantized
    nodes.

    Args:
        onnx_path: Shape-inferred ONNX graph.
        image_size: Side of the square calibration images. Needed when the
            graph's height and width are dynamic (Ultralytics ``dynamic=True``),
            whose activation shapes are otherwise unknown.

    Returns:
        Bytes per image, or ``None`` when the graph cannot be read or has no
        fully known activation shapes.
    """
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
        if image_size is not None:
            model = _infer_shapes_at(model, image_size)
    except Exception:  # noqa: BLE001 — unreadable graphs use the fallback chunk
        return None
    itemsize = {onnx.TensorProto.FLOAT: 4, onnx.TensorProto.FLOAT16: 2}
    total = 0
    # Shape inference can list a graph output in value_info too.
    infos = {info.name: info for info in model.graph.value_info}
    infos.update({info.name: info for info in model.graph.output})
    for info in infos.values():
        tensor = info.type.tensor_type
        width = itemsize.get(tensor.elem_type)
        dims = tensor.shape.dim
        if width is None or not dims:
            continue
        if any(not dim.dim_value for dim in dims[1:]):
            continue
        total += width * int(np.prod([dim.dim_value for dim in dims[1:]]))
    return total or None


def calibration_chunk_images(
    bytes_per_image: int | None,
    *,
    memory_mb: int = DEFAULT_CALIBRATION_MEMORY_MB,
) -> int:
    """Return how many images one calibration chunk may hold.

    Args:
        bytes_per_image: Estimate from ``calibration_bytes_per_image``.
        memory_mb: Memory one chunk may use, in MiB.

    Returns:
        Images per chunk, at least 1.
    """
    if not bytes_per_image:
        return _FALLBACK_CHUNK_IMAGES
    budget = int(memory_mb) * 1024 * 1024
    return max(1, budget // (bytes_per_image * _CALIBRATION_MEMORY_OVERHEAD))


def largest_divisor_at_most(total: int, limit: int) -> int:
    """Return the largest divisor of ``total`` that is ``<= limit``.

    ONNX Runtime's strided calibration needs the stride to divide the
    number of reader items exactly.

    Args:
        total: Number of reader items.
        limit: Largest stride allowed.

    Returns:
        A divisor of ``total`` (1 when ``total`` or ``limit`` is below 1).
    """
    if total < 1 or limit < 1:
        return 1
    for stride in range(min(total, limit), 0, -1):
        if total % stride == 0:
            return stride
    return 1


def _static_batch_or_none(onnx_path: Path) -> int | None:
    """Return the static batch size, or ``None`` if dynamic or unreadable."""
    try:
        return onnx_static_batch_size(onnx_path)
    except Exception:  # noqa: BLE001 — unreadable graphs are treated as dynamic
        return None


def _preprocess_for_quantization(fp32_onnx: Path, preprocessed: Path) -> None:
    """Write a shape-inferred, optimised copy of ``fp32_onnx``.

    ONNX Runtime's symbolic shape inference cannot finish on a YOLO graph with
    dynamic axes. Plain ONNX shape inference is enough there, because only
    ``Conv`` / ``MatMul`` nodes are quantized, so it is the fallback.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # When shape inference fails, ONNX Runtime saves a debug copy of the
    # model, weights included, into the working directory. Run it from a
    # temporary directory so a failed variant leaves nothing behind.
    with tempfile.TemporaryDirectory(prefix="quant-pre-") as scratch:
        with contextlib.chdir(scratch):
            paths = {
                "input_model_path": str(fp32_onnx),
                "output_model_path": str(preprocessed),
            }
            try:
                quant_pre_process(**paths)
            except Exception as exc:  # noqa: BLE001 — ORT raises bare Exception
                logger.warning(
                    "Symbolic shape inference failed for %s (%s); "
                    "using ONNX shape inference only",
                    fp32_onnx.name,
                    exc,
                )
                quant_pre_process(**paths, skip_symbolic_shape=True)


def quantize_onnx_static(
    fp32_onnx: Path,
    int8_onnx: Path,
    loader: DataLoader,
    *,
    num_samples: int,
    quantization: QuantizationConfig | None = None,
    memory_mb: int = DEFAULT_CALIBRATION_MEMORY_MB,
    image_size: int | None = None,
) -> Path:
    """Static INT8 quantization with ONNX Runtime.

    Calibration runs in chunks sized so a chunk's activations fit in
    ``memory_mb``. Without chunks ONNX Runtime keeps every calibrated tensor
    for every sample, which for 512 samples is tens of GB on these models.
    MinMax ranges merge exactly across chunks. Entropy and percentile
    histograms merge by widening bins, so results can differ slightly from
    one pass over all samples.

    Args:
        fp32_onnx: Source FP32 ONNX graph.
        int8_onnx: Destination INT8 ONNX path.
        loader: Calibration DataLoader whose batches match the graph.
        num_samples: Maximum calibration images to consume.
        quantization: Resolved ORT settings. ``None`` uses the historical
            defaults (QDQ, QInt8, MinMax, per-tensor).
        memory_mb: Memory one calibration chunk may use, in MiB.
        image_size: Side of the calibration images, for graphs with a dynamic
            height and width (see :func:`calibration_bytes_per_image`).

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
    fp32_onnx = Path(fp32_onnx).resolve()
    preprocessed = fp32_onnx.with_name(fp32_onnx.stem + "_preprocessed.onnx")
    _preprocess_for_quantization(fp32_onnx, preprocessed)
    input_name = onnx_input_name(preprocessed)
    static_batch = _static_batch_or_none(preprocessed)
    chunk_images = calibration_chunk_images(
        calibration_bytes_per_image(preprocessed, image_size=image_size),
        memory_mb=memory_mb,
    )
    # A static batch axis must be fed whole loader batches; a dynamic one
    # is fed at most one chunk per session.run call.
    max_batch = None if static_batch else chunk_images
    item_images = static_batch or chunk_images

    class Reader(CalibrationDataReader):
        """Adapter around ``OrtCalibrationReader``."""

        def __init__(self) -> None:
            self._inner = OrtCalibrationReader(
                loader=loader,
                input_name=input_name,
                num_samples=num_samples,
                max_batch=max_batch,
            )

        def get_next(self) -> dict[str, np.ndarray] | None:
            return self._inner.get_next()

        def rewind(self) -> None:
            self._inner.rewind()

        def __len__(self) -> int:
            return len(self._inner)

        def set_range(self, start_index: int, end_index: int) -> None:
            self._inner.set_range(start_index, end_index)

        def close(self) -> None:
            self._inner.close()

    reader = Reader()
    stride = largest_divisor_at_most(len(reader), chunk_images // item_images)

    try:
        quantize_static(
            model_input=str(preprocessed),
            model_output=str(int8_onnx),
            calibration_data_reader=reader,
            quant_format=quant_format,
            activation_type=quant_type[settings.activation_type],
            weight_type=quant_type[settings.weight_type],
            per_channel=settings.per_channel,
            reduce_range=settings.reduce_range,
            calibrate_method=calibrate_method,
            nodes_to_exclude=settings.nodes_to_exclude,
            op_types_to_quantize=settings.op_types_to_quantize,
            extra_options={"CalibStridedMinMax": stride},
        )
    finally:
        reader.close()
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
