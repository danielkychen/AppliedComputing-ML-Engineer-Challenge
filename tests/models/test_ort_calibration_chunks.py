"""INT8 calibration runs in memory-sized chunks instead of one pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch.utils.data import DataLoader, TensorDataset

from models.optimization import ort_quantize
from models.optimization.config import QuantizationConfig
from models.optimization.ort_quantize import (
    OrtCalibrationReader,
    calibration_bytes_per_image,
    calibration_chunk_images,
    largest_divisor_at_most,
    quantize_onnx_static,
)

MIB = 1024 * 1024


def _loader(count: int, batch_size: int, *, size: int = 8) -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(count, 3, size, size, generator=generator)
    targets = torch.zeros(count, dtype=torch.long)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size)


def _tiny_conv_graph(
    path: Path, *, batch: int | str, side: tuple[int | str, int | str] = (8, 8)
) -> Path:
    """Write Conv -> Relu with static or dynamic batch, height and width."""
    weight = np.random.default_rng(0).standard_normal((4, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["input", "w"], ["conv"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["conv"], ["output"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, *side])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch, 4, *side])],
        initializer=[numpy_helper.from_array(weight, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _activation_scales(path: Path) -> dict[str, float]:
    model = onnx.load(str(path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    return {
        node.input[0]: float(np.ravel(inits[node.input[1]])[0])
        for node in model.graph.node
        if node.op_type == "QuantizeLinear" and node.input[1] in inits
    }


def test_reader_splits_loader_batches_and_reports_length():
    reader = OrtCalibrationReader(_loader(10, 4), "input", num_samples=9, max_batch=3)

    # Loader batches 4, 4, 2 are capped to 9 images, then split into <= 3.
    assert len(reader) == 5
    sizes = []
    while (item := reader.get_next()) is not None:
        sizes.append(item["input"].shape[0])
    assert sizes == [3, 1, 3, 1, 1]


def test_reader_set_range_yields_only_that_range():
    images = torch.arange(6, dtype=torch.float32).view(6, 1, 1, 1)
    loader = DataLoader(TensorDataset(images, torch.zeros(6)), batch_size=1)
    reader = OrtCalibrationReader(loader, "x", num_samples=6)

    chunks = []
    for start in range(0, len(reader), 2):
        reader.set_range(start, start + 2)
        chunk = []
        while (item := reader.get_next()) is not None:
            chunk.append(float(item["x"].ravel()[0]))
        chunks.append(chunk)
    assert chunks == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]

    # A range that does not follow the last one restarts the loader.
    reader.set_range(1, 3)
    values = []
    while (item := reader.get_next()) is not None:
        values.append(float(item["x"].ravel()[0]))
    assert values == [1.0, 2.0]

    reader.rewind()
    assert len([reader.get_next() for _ in range(6)]) == 6
    assert reader.get_next() is None


@pytest.mark.parametrize(
    ("total", "limit", "expected"),
    [(512, 3, 2), (13, 4, 1), (12, 12, 12), (12, 50, 12), (0, 4, 1), (6, 0, 1)],
)
def test_largest_divisor_at_most(total: int, limit: int, expected: int):
    assert largest_divisor_at_most(total, limit) == expected


def test_calibration_chunk_images_fits_the_budget():
    assert calibration_chunk_images(None) == ort_quantize._FALLBACK_CHUNK_IMAGES
    # 100 MiB per image, three copies each: three images fit in 1 GiB.
    assert calibration_chunk_images(100 * MIB, memory_mb=1024) == 3
    assert calibration_chunk_images(10 * 1024 * MIB, memory_mb=1) == 1


def test_calibration_bytes_per_image_reads_activation_shapes(tmp_path: Path):
    from onnxruntime.quantization.shape_inference import quant_pre_process

    raw = _tiny_conv_graph(tmp_path / "tiny.onnx", batch="batch")
    inferred = tmp_path / "tiny_pre.onnx"
    quant_pre_process(input_model_path=str(raw), output_model_path=str(inferred))

    # Conv and Relu outputs: 4 x 8 x 8 float32 each, batch axis left out.
    assert calibration_bytes_per_image(inferred) == 2 * 4 * 8 * 8 * 4

    junk = tmp_path / "junk.onnx"
    junk.write_bytes(b"not onnx")
    assert calibration_bytes_per_image(junk) is None


def test_calibration_bytes_per_image_needs_image_size_for_dynamic_sides(
    tmp_path: Path,
):
    graph = _tiny_conv_graph(
        tmp_path / "tiny.onnx", batch="batch", side=("height", "width")
    )
    assert calibration_bytes_per_image(graph) is None
    assert calibration_bytes_per_image(graph, image_size=8) == 2 * 4 * 8 * 8 * 4


def test_quantize_falls_back_when_symbolic_shape_inference_fails(
    tmp_path: Path, monkeypatch
):
    """YOLO graphs with dynamic axes still quantize, in budget-sized chunks."""
    from onnxruntime.quantization import shape_inference

    real = shape_inference.quant_pre_process
    skipped: list[bool] = []

    def flaky(*, skip_symbolic_shape: bool = False, **kwargs):
        skipped.append(skip_symbolic_shape)
        if not skip_symbolic_shape:
            raise Exception("Incomplete symbolic shape inference")
        real(skip_symbolic_shape=True, **kwargs)

    monkeypatch.setattr(shape_inference, "quant_pre_process", flaky)
    calls = _count_collect_calls(monkeypatch)
    graph = _tiny_conv_graph(
        tmp_path / "tiny.onnx", batch="batch", side=("height", "width")
    )
    monkeypatch.setattr(ort_quantize, "_CALIBRATION_MEMORY_OVERHEAD", 512)
    int8 = quantize_onnx_static(
        graph,
        tmp_path / "int8.onnx",
        _loader(8, 4),
        num_samples=8,
        memory_mb=2,
        image_size=8,
    )
    assert skipped == [False, True]
    assert len(calls) > 1
    assert _activation_scales(int8)


def _count_collect_calls(monkeypatch) -> list[int]:
    from onnxruntime.quantization.calibrate import (
        HistogramCalibrater,
        MinMaxCalibrater,
    )

    calls: list[int] = []
    for cls in (MinMaxCalibrater, HistogramCalibrater):
        original = cls.collect_data

        def counted(self, data_reader, _original=original):
            calls.append(1)
            return _original(self, data_reader)

        monkeypatch.setattr(cls, "collect_data", counted)
    return calls


def test_dynamic_batch_graph_collects_one_chunk_at_a_time(tmp_path: Path, monkeypatch):
    fp32 = _tiny_conv_graph(tmp_path / "model.onnx", batch="batch")
    calls = _count_collect_calls(monkeypatch)

    monkeypatch.setattr(ort_quantize, "calibration_chunk_images", lambda *_a, **_k: 2)
    chunked = tmp_path / "chunked.onnx"
    quantize_onnx_static(fp32, chunked, _loader(8, 4), num_samples=8)
    assert len(calls) == 4

    calls.clear()
    monkeypatch.setattr(ort_quantize, "calibration_chunk_images", lambda *_a, **_k: 64)
    whole = tmp_path / "whole.onnx"
    quantize_onnx_static(fp32, whole, _loader(8, 4), num_samples=8)
    assert len(calls) == 2

    # MinMax ranges merge exactly, so chunking leaves the scales unchanged.
    assert _activation_scales(chunked) == _activation_scales(whole)


def test_static_batch_graph_strides_over_whole_batches(tmp_path: Path, monkeypatch):
    fp32 = _tiny_conv_graph(tmp_path / "model.onnx", batch=1)
    calls = _count_collect_calls(monkeypatch)
    monkeypatch.setattr(ort_quantize, "calibration_chunk_images", lambda *_a, **_k: 2)

    int8 = tmp_path / "int8.onnx"
    quantize_onnx_static(
        fp32,
        int8,
        _loader(6, 1),
        num_samples=6,
        quantization=QuantizationConfig(calibrate_method="entropy"),
    )

    assert len(calls) == 3
    assert int8.stat().st_size > 0


def test_calibration_shuts_down_loader_workers(tmp_path: Path, monkeypatch):
    """Each quantize call must not leave DataLoader worker processes behind."""
    import gc
    import multiprocessing

    fp32 = _tiny_conv_graph(tmp_path / "model.onnx", batch="batch")
    monkeypatch.setattr(ort_quantize, "calibration_chunk_images", lambda *_a, **_k: 2)
    images = torch.randn(8, 3, 8, 8)
    loader = DataLoader(
        TensorDataset(images, torch.zeros(8)), batch_size=4, num_workers=2
    )

    gc.disable()  # cyclic GC must not be what cleans up the workers
    try:
        for run in range(3):
            quantize_onnx_static(
                fp32, tmp_path / f"int8_{run}.onnx", loader, num_samples=8
            )
            assert multiprocessing.active_children() == []
    finally:
        gc.enable()
