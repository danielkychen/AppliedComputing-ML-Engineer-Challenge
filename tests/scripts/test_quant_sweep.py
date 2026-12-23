"""Tests for the INT8 quantization sweep script."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.config import (
    BenchmarkConfig,
    ClassifyCalibrationConfig,
    ClassifyOptimizeConfig,
    DetectCalibrationConfig,
    DetectOptimizeConfig,
    ExportConfig,
    OptimizeExperimentConfig,
    OptimizeModelConfig,
    QuantizationConfig,
)
from models.optimization.ort_quantize import (
    build_yolo_calibration_loader,
    letterbox_yolo_image,
    onnx_input_name,
    quantize_onnx_static,
    resolve_quantization,
    yolo_nodes_to_exclude,
)
from models.training.config import DatasetSpec
from models.validation.config import (
    DetectValidateConfig,
    ValidateEvalConfig,
    ValidateExperimentConfig,
    ValidateModelConfig,
)
from scripts.quant_sweep import (
    SweepRow,
    count_eval_images,
    export_fp32_onnx,
    is_mislabelled_variant,
    iter_sweep_variants,
    markdown_table_cell,
    run_quant_sweep,
    scheme_label,
    sibling_validate_config_path,
    variant_name,
    write_sweep_markdown,
)


def _tiny_eval_loader(*, n: int = 8, image_size: int = 32, classes: int = 3):
    images = torch.randn(n, 3, image_size, image_size)
    targets = torch.arange(n, dtype=torch.long) % classes
    return DataLoader(TensorDataset(images, targets), batch_size=4)


def _tiny_calib_loader(*, n: int = 16, image_size: int = 32):
    images = torch.rand(n, 3, image_size, image_size)
    targets = torch.zeros(n, dtype=torch.long)
    return DataLoader(TensorDataset(images, targets), batch_size=1)


def test_iter_sweep_variants_covers_full_grid():
    variants = iter_sweep_variants(QuantizationConfig())
    assert len(variants) == 30
    keys = {
        (
            item.format,
            item.activation_type,
            item.weight_type,
            item.reduce_range,
            item.per_channel,
            item.calibrate_method,
        )
        for item in variants
    }
    assert len(keys) == 30
    assert {item.calibrate_method for item in variants} == {"minmax", "percentile"}


def test_sweep_grid_includes_overflow_safe_schemes():
    variants = iter_sweep_variants(QuantizationConfig())
    schemes = {scheme_label(item) for item in variants}
    assert schemes == {"u8s8", "u8s8rr", "u8u8", "s8s8"}
    names = {variant_name(item) for item in variants}
    assert len(names) == 30
    assert "qdq_u8s8rr_pc1_percentile" in names
    assert "qoperator_u8u8_pc0_minmax" in names
    assert "qdq_u8u8_pc1_percentile" in names
    assert not any(name.startswith("qoperator_u8u8_pc1") for name in names)


def load_quantization(path: Path) -> QuantizationConfig:
    """Return the ``quantization:`` block of an optimize YAML."""
    return QuantizationConfig(**yaml.safe_load(path.read_text("utf-8"))["quantization"])


SHIPPED_MODELS = ("efficientnet_b0_tiny_imagenet", "resnet50_cifar100", "yolov8n")


def test_shipped_configs_avoid_avx2_overflow():
    root = Path(__file__).resolve().parents[2] / "configs" / "optimize"
    for stem in SHIPPED_MODELS:
        quant = load_quantization(root / f"{stem}.yml")
        unsigned_by_signed = (
            quant.activation_type == "quint8" and quant.weight_type == "qint8"
        )
        assert not unsigned_by_signed or quant.reduce_range, stem
        assert quant.per_channel, stem
        assert quant.calibrate_method == "percentile", stem


@pytest.mark.parametrize("stem", SHIPPED_MODELS)
def test_shipped_int8_drop_gate_covers_the_committed_sweep(stem: str):
    """The INT8 drop gate admits the shipped settings' measured drop."""
    root = Path(__file__).resolve().parents[2]
    settings = load_quantization(root / "configs" / "optimize" / f"{stem}.yml")
    report = (root / "benchmarks" / f"quant_sweep_{stem}.md").read_text("utf-8")
    header, *rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in report.splitlines()
        if line.startswith("|") and "---" not in line
    ]
    table = {row[0]: dict(zip(header, row, strict=True)) for row in rows}
    drop = float(table[variant_name(settings)]["delta_vs_fp32"])

    validate = yaml.safe_load(
        (root / "configs" / "validate" / f"{stem}.yml").read_text("utf-8")
    )
    metric = "map50_95" if stem == "yolov8n" else "top1"
    gate = validate["gates"][f"max_{metric}_drop"]
    assert drop < gate <= drop + 0.05


def _write_tiny_yolo_fp32_onnx(path: Path) -> Path:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    weights = numpy_helper.from_array(
        np.ones((4, 3, 1, 1), dtype=np.float32),
        name="W",
    )
    bias = numpy_helper.from_array(np.zeros(4, dtype=np.float32), name="B")
    head_w = numpy_helper.from_array(
        np.ones((4, 4, 1, 1), dtype=np.float32),
        name="W_head",
    )
    head_b = numpy_helper.from_array(np.zeros(4, dtype=np.float32), name="B_head")
    graph = helper.make_graph(
        [
            helper.make_node(
                "Conv",
                ["images", "W", "B"],
                ["c"],
                name="/model.0/conv/Conv",
            ),
            helper.make_node(
                "Sigmoid",
                ["c"],
                ["s"],
                name="/model.0/act/Sigmoid",
            ),
            helper.make_node(
                "Conv",
                ["s", "W_head", "B_head"],
                ["h"],
                name="/model.22/cv2.0/Conv",
            ),
            helper.make_node(
                "Concat",
                ["h", "h"],
                ["cat"],
                name="/model.22/Concat_3",
                axis=1,
            ),
            helper.make_node(
                "Sigmoid",
                ["cat"],
                ["output0"],
                name="/model.22/Sigmoid",
            ),
        ],
        "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 8, 8, 8])],
        [weights, bias, head_w, head_b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _detect_optimize_config(tmp_path: Path, **quant_kwargs) -> DetectOptimizeConfig:
    return DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(architecture="yolo", variant="yolov8n"),
        export=ExportConfig(formats=["onnx"], image_size=8, batch_size=1),
        calibration=DetectCalibrationConfig(
            dataset=DatasetSpec(name="yolo", root=str(tmp_path), split="train"),
            num_samples=4,
            seed=42,
        ),
        quantization=QuantizationConfig(**quant_kwargs),
    )


def test_yolo_nodes_to_exclude_keeps_decode_ops_in_float(tmp_path: Path):
    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")
    excluded = yolo_nodes_to_exclude(onnx_path)
    assert "/model.0/act/Sigmoid" in excluded
    assert "/model.22/Concat_3" in excluded
    assert "/model.22/Sigmoid" in excluded
    assert "/model.22/cv2.0/Conv" in excluded
    assert "/model.0/conv/Conv" not in excluded


def test_resolve_quantization_fills_yolo_exclusions(tmp_path: Path):
    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")
    config = _detect_optimize_config(tmp_path)
    assert config.quantization.nodes_to_exclude is None
    assert config.quantization.op_types_to_quantize is None
    base = resolve_quantization(config, onnx_path)
    assert base.nodes_to_exclude == yolo_nodes_to_exclude(onnx_path)
    assert "/model.22/Concat_3" in base.nodes_to_exclude
    assert "/model.22/Sigmoid" in base.nodes_to_exclude
    variants = iter_sweep_variants(base)
    assert all(item.nodes_to_exclude == base.nodes_to_exclude for item in variants)


def test_resolve_quantization_keeps_explicit_yolo_exclusions(tmp_path: Path):
    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")
    config = _detect_optimize_config(
        tmp_path,
        nodes_to_exclude=["/model.22/Concat_3"],
    )
    base = resolve_quantization(config, onnx_path)
    assert base.nodes_to_exclude == ["/model.22/Concat_3"]


def test_resolve_quantization_keeps_classifier_defaults(tmp_path: Path):
    onnx_path = tmp_path / "unused.onnx"
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="sweep",
            output_dir=str(tmp_path / "artifacts"),
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tmp_path / "best.pt"),
            num_classes=3,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1, opset=18),
        calibration=ClassifyCalibrationConfig(num_samples=16, seed=42, num_workers=0),
    )
    base = resolve_quantization(config, onnx_path)
    assert base.nodes_to_exclude is None
    assert base.op_types_to_quantize is None


def _node_input_producers(model) -> dict[str, str]:
    producers: dict[str, str] = {}
    for node in model.graph.node:
        for output in node.output:
            producers[output] = node.op_type
    return producers


def test_yolo_sweep_quantization_leaves_concat_and_sigmoid_in_float(tmp_path: Path):
    import onnx

    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")
    images = torch.rand(8, 3, 8, 8)
    targets = torch.zeros(8, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, targets), batch_size=1)
    config = _detect_optimize_config(tmp_path)
    settings = resolve_quantization(config, onnx_path)
    int8_path = tmp_path / "yolo_int8.onnx"
    quantize_onnx_static(
        onnx_path,
        int8_path,
        loader,
        num_samples=8,
        quantization=settings,
    )
    quantized = onnx.load(str(int8_path), load_external_data=False)
    producers = _node_input_producers(quantized)
    decode = {
        node.name: node
        for node in quantized.graph.node
        if node.name in {"/model.22/Concat_3", "/model.22/Sigmoid"}
    }
    assert set(decode) == {"/model.22/Concat_3", "/model.22/Sigmoid"}
    for node in decode.values():
        assert all(producers.get(name) != "DequantizeLinear" for name in node.input)


def test_markdown_table_cell_collapses_newlines_and_escapes_pipes():
    assert markdown_table_cell("ORT failed\nline2 | extra\r\nline3") == (
        "ORT failed line2 \\| extra line3"
    )


def test_write_sweep_markdown_keeps_multiline_errors_on_one_row(tmp_path: Path):
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="sweep",
            output_dir=str(tmp_path / "artifacts"),
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tmp_path / "best.pt"),
            num_classes=3,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1, opset=18),
        calibration=ClassifyCalibrationConfig(num_samples=16, seed=42, num_workers=0),
    )
    output = tmp_path / "quant_sweep_errors.md"
    write_sweep_markdown(
        output,
        config_path=Path("configs/optimize/efficientnet_b0_tiny_imagenet.yml"),
        config=config,
        rows=[
            SweepRow("fp32", "", "", "", "", "", "", 1.0, 0.5, 0.0),
            SweepRow(
                "qdq_s8s8_pc0_minmax",
                "qdq",
                "qint8",
                "qint8",
                "false",
                "false",
                "minmax",
                None,
                None,
                None,
                error="ORT failed\nline2 | extra\nline3",
            ),
            SweepRow(
                "qdq_u8s8rr_pc0_percentile",
                "qdq",
                "quint8",
                "qint8",
                "true",
                "false",
                "percentile",
                2.0,
                0.4,
                0.1,
            ),
        ],
        eval_images=8,
        environment={},
    )
    text = output.read_text(encoding="utf-8")
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| ")
        and not line.startswith("| variant")
        and "---" not in line
    ]
    assert len(rows) == 3
    assert rows[1].startswith("| qdq_s8s8_pc0_minmax |")
    assert "ORT failed line2 \\| extra line3" in rows[1]
    assert "\\\\|" not in rows[1]
    assert rows[2].startswith(
        "| qdq_u8s8rr_pc0_percentile | qdq | quint8 | qint8 | true | false |"
    )
    assert "\nline2" not in text


def test_failed_sweep_error_is_escaped_once_when_written(tmp_path: Path):
    raw = "ORT failed: expected |a| got |b|"
    row = SweepRow(
        "qdq_s8s8_pc0_minmax",
        "qdq",
        "qint8",
        "qint8",
        "false",
        "false",
        "minmax",
        None,
        None,
        None,
        error=raw,
    )
    assert row.error == raw
    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="sweep",
            output_dir=str(tmp_path / "artifacts"),
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(tmp_path / "best.pt"),
            num_classes=3,
        ),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1, opset=18),
        calibration=ClassifyCalibrationConfig(num_samples=16, seed=42, num_workers=0),
    )
    output = tmp_path / "quant_sweep_pipe.md"
    write_sweep_markdown(
        output,
        config_path=Path("configs/optimize/efficientnet_b0_tiny_imagenet.yml"),
        config=config,
        rows=[row],
        eval_images=8,
        environment={},
    )
    text = output.read_text(encoding="utf-8")
    failed = next(
        line for line in text.splitlines() if line.startswith("| qdq_s8s8_pc0_minmax |")
    )
    assert failed.endswith("| ORT failed: expected \\|a\\| got \\|b\\| |")
    assert "\\\\|" not in failed


def test_sibling_validate_config_uses_optimize_stem():
    path = sibling_validate_config_path(Path("configs/optimize/resnet50_cifar100.yml"))
    assert path.name == "resnet50_cifar100.yml"
    assert path.parent.name == "validate"
    assert path.is_file()


def test_letterbox_yolo_image_is_square_unit_tensor():
    image = Image.new("RGB", (20, 10), color=(255, 0, 0))
    tensor = letterbox_yolo_image(image, 16)
    assert tuple(tensor.shape) == (3, 16, 16)
    assert float(tensor.max()) <= 1.0
    assert float(tensor.min()) >= 0.0


def test_letterbox_yolo_image_matches_serving_letterbox():
    """INT8 calibration uses the same OpenCV letterbox as YOLO serving."""
    from types import SimpleNamespace

    import numpy as np

    from api.services.inference_service import preprocess_image

    rng = np.random.default_rng(29)
    image = Image.fromarray(
        rng.integers(0, 256, size=(50, 80, 3), dtype=np.uint8),
        mode="RGB",
    )
    calibrated = letterbox_yolo_image(image, 64)
    bundle = SimpleNamespace(
        preprocessing={
            "resize": {
                "mode": "letterbox",
                "height": 64,
                "width": 64,
                "fill": 114,
            },
            "normalize": {
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "max_pixel_value": 255.0,
            },
        }
    )
    served = preprocess_image(bundle, image).tensor[0]
    np.testing.assert_allclose(
        calibrated.numpy(),
        served,
        atol=1e-6,
        rtol=0.0,
    )


def test_onnx_input_name_reads_graph_and_falls_back(tmp_path: Path):
    dummy = tmp_path / "dummy.onnx"
    dummy.write_bytes(b"not-onnx")
    assert onnx_input_name(dummy) == "input"

    class Tiny(torch.nn.Module):
        def forward(self, images):
            return images.mean(dim=(2, 3))

    onnx_path = tmp_path / "images.onnx"
    model = Tiny().eval()
    torch.onnx.export(
        model,
        torch.randn(1, 3, 8, 8),
        str(onnx_path),
        input_names=["images"],
        output_names=["output0"],
        opset_version=18,
        dynamo=False,
    )
    assert onnx_input_name(onnx_path) == "images"


def test_yolo_calibration_loader_samples_train_split(tmp_path: Path):
    root = tmp_path / "coco"
    images = root / "images"
    images.mkdir(parents=True)
    for index in range(6):
        Image.new("RGB", (24, 16), color=(index * 20, 8, 16)).save(
            images / f"img_{index}.jpg"
        )
    (root / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
    )
    config = DetectOptimizeConfig(
        experiment=OptimizeExperimentConfig(name="y", output_dir=str(tmp_path / "out")),
        model=OptimizeModelConfig(architecture="yolo", variant="yolov8n"),
        export=ExportConfig(formats=["onnx"], image_size=32, batch_size=1),
        calibration=DetectCalibrationConfig(
            dataset=DatasetSpec(name="yolo", root=str(root), split="train"),
            num_samples=4,
            seed=42,
        ),
    )
    loader = build_yolo_calibration_loader(config)
    batch, labels = next(iter(loader))
    assert batch.shape[1:] == (3, 32, 32)
    assert labels.tolist() == [0] * batch.shape[0]
    assert len(loader.dataset) == 4
    again = build_yolo_calibration_loader(config)
    assert list(loader.dataset.indices) == list(again.dataset.indices)


def _write_tiny_fp32_onnx(_config, work_dir: Path) -> Path:
    class TinyClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            hidden = torch.relu(self.conv(inputs))
            hidden = self.pool(hidden).flatten(1)
            return self.fc(hidden)

    onnx_path = work_dir / "model.onnx"
    torch.onnx.export(
        TinyClassifier().eval(),
        torch.randn(1, 3, 32, 32),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=False,
    )
    return onnx_path


def _weight_dtypes(onnx_path: Path, *, min_axes: int = 2) -> set[str]:
    """Return the 8-bit types of the graph's quantized weight tensors.

    Weights are the 8-bit initializers with at least ``min_axes`` axes
    (4 keeps only convolution weights); zero points are scalars or
    per-channel vectors.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    return {
        onnx.TensorProto.DataType.Name(init.data_type)
        for init in model.graph.initializer
        if init.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)
        and len(init.dims) >= min_axes
    }


def test_sweep_weight_labels_match_stored_weights(tmp_path: Path):
    """Each grid variant must store the weight type its row reports.

    The QOperator quantizer stores per-channel uint8 convolution weights as
    int8, so those variants would measure the u8s8 overflow case under a
    u8u8 label.
    The grid leaves them out; if ONNX Runtime stops converting them, the
    last assertion fails and they can go back in.
    """
    fp32 = _write_tiny_fp32_onnx(None, tmp_path)
    expected_name = {"quint8": "UINT8", "qint8": "INT8"}
    combos = {
        (item.format, item.weight_type, item.per_channel)
        for item in iter_sweep_variants(QuantizationConfig())
    }
    combos.add(("qoperator", "quint8", True))
    for fmt, weight_type, per_channel in sorted(combos):
        settings = QuantizationConfig(
            format=fmt,
            activation_type="quint8",
            weight_type=weight_type,
            per_channel=per_channel,
        )
        int8 = quantize_onnx_static(
            fp32,
            tmp_path / f"tiny_{fmt}_{weight_type}_{per_channel}.onnx",
            _tiny_calib_loader(),
            num_samples=8,
            quantization=settings,
        )
        if is_mislabelled_variant(fmt, weight_type, per_channel):
            conv = _weight_dtypes(int8, min_axes=4)
            assert conv == {"INT8"}, (fmt, weight_type, per_channel)
        else:
            assert _weight_dtypes(int8) == {expected_name[weight_type]}, (
                fmt,
                weight_type,
                per_channel,
            )


def test_quant_sweep_tiny_efficientnet_under_30s(tmp_path: Path, monkeypatch):
    weights = tmp_path / "best.pt"
    EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=3,
        pretrained=False,
        device="cpu",
    ).save(str(weights))
    monkeypatch.setattr(
        "scripts.quant_sweep.export_fp32_onnx",
        _write_tiny_fp32_onnx,
    )

    config = ClassifyOptimizeConfig(
        experiment=OptimizeExperimentConfig(
            name="sweep",
            output_dir=str(tmp_path / "artifacts"),
        ),
        model=OptimizeModelConfig(
            architecture="efficientnet",
            variant="efficientnet_b0",
            weights_path=str(weights),
            num_classes=3,
        ),
        export=ExportConfig(
            formats=["onnx"],
            image_size=32,
            batch_size=1,
            opset=18,
        ),
        calibration=ClassifyCalibrationConfig(num_samples=16, seed=42, num_workers=0),
        benchmark=BenchmarkConfig(warmup=0, runs=2, intra_op_threads=1),
    )
    output = tmp_path / "quant_sweep_tiny.md"
    started = time.perf_counter()
    written = run_quant_sweep(
        config,
        config_path=Path("configs/optimize/efficientnet_b0_tiny_imagenet.yml"),
        output=output,
        eval_limit=8,
        calib_loader=_tiny_calib_loader(),
        eval_loader=_tiny_eval_loader(),
        # Small enough that calibration runs in several chunks.
        calib_memory_mb=1,
    )
    elapsed = time.perf_counter() - started
    assert written == output
    assert output.is_file()
    text = output.read_text(encoding="utf-8")
    assert "Quantization sweep: efficientnet_b0_tiny_imagenet" in text
    assert "| fp32 |" in text
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("| ")
        and not line.startswith("| variant")
        and "---" not in line
    ]
    assert len(rows) == 31
    assert "- eval images: 8" in text
    for line in rows:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert cells[-1] == ""
        assert cells[7] != ""
        assert cells[8] != ""
    assert elapsed < 30.0


def test_calib_memory_flag_defaults_to_one_gib():
    from scripts.quant_sweep import parse_args

    assert parse_args(["--config", "x.yml"]).calib_memory_mb == 1024
    args = parse_args(["--config", "x.yml", "--calib-memory-mb", "256"])
    assert args.calib_memory_mb == 256


def test_yolo_sweep_exports_fixed_batch_onnx(tmp_path: Path, monkeypatch):
    seen = {}
    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")

    def fake_export_yolo(config):
        seen["config"] = config
        return SimpleNamespace(artifacts={"onnx_fp32": str(onnx_path)})

    monkeypatch.setattr("scripts.quant_sweep.export_yolo", fake_export_yolo)
    config = replace(
        _detect_optimize_config(tmp_path),
        benchmark=BenchmarkConfig(batch_sizes=[1, 8]),
    )
    assert export_fp32_onnx(config, tmp_path / "work") == onnx_path
    exported = seen["config"]
    assert exported.benchmark.batch_sizes == [1]
    assert exported.export.formats == ["onnx"]
    assert exported.experiment.output_dir == str(tmp_path / "work")


def test_quantize_onnx_static_keeps_failed_shape_dump_out_of_cwd(
    tmp_path: Path, monkeypatch
):
    import onnxruntime.quantization.shape_inference as shape_inference

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    def failing_pre_process(**_kwargs):
        # ONNX Runtime writes this debug model before raising.
        Path("sym_shape_infer_temp.onnx").write_bytes(b"debug")
        Path("weights.data").write_bytes(b"debug")
        raise RuntimeError("Incomplete symbolic shape inference")

    monkeypatch.setattr(shape_inference, "quant_pre_process", failing_pre_process)
    onnx_path = _write_tiny_yolo_fp32_onnx(tmp_path / "yolo.onnx")
    try:
        quantize_onnx_static(
            onnx_path,
            tmp_path / "yolo_int8.onnx",
            _tiny_calib_loader(image_size=8),
            num_samples=4,
        )
    except RuntimeError as exc:
        assert "Incomplete symbolic shape inference" in str(exc)
    else:
        raise AssertionError("quantize_onnx_static should re-raise")
    assert Path(os.getcwd()) == cwd
    assert list(cwd.iterdir()) == []


def _detect_validate_config(data_yaml: Path, *, max_batches: int | None):
    return DetectValidateConfig(
        experiment=ValidateExperimentConfig(name="v", output_dir="/tmp/v"),
        model=ValidateModelConfig(architecture="yolo", variant="yolov8n"),
        eval=ValidateEvalConfig(
            dataset=DatasetSpec(name="yolo", root=None, split="val"),
            image_size=640,
            batch_size=2,
            num_workers=0,
            max_batches=max_batches,
            yolo_data_yaml=str(data_yaml),
        ),
    )


def test_count_eval_images_reports_scored_images(tmp_path: Path):
    assert count_eval_images(_tiny_eval_loader(n=5), None) == 5

    images = tmp_path / "images" / "val"
    images.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (8, 8)).save(images / f"{index}.jpg")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(tmp_path), "val": "images/val", "names": {}})
    )
    uncapped = _detect_validate_config(data_yaml, max_batches=None)
    assert count_eval_images(None, uncapped) == 3
    capped = _detect_validate_config(data_yaml, max_batches=1)
    assert count_eval_images(None, capped) == 2
