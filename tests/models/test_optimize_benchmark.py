"""Unit tests for optimize inference benchmarking helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from models.optimization.benchmark import (
    _session_options,
    _time_ort_session,
    benchmark_engine,
    benchmark_pytorch,
    collect_benchmark_environment,
    engine_file_metrics,
    format_benchmark_report,
    latency_stats,
    onnx_file_metrics,
    pytorch_file_metrics,
    sweep_onnx_file_metrics,
)
from models.optimization.formats import (
    artifact_size_mb,
    file_size_mb,
    onnx_artifact_files,
)


def _write_tiny_external_onnx(directory: Path) -> tuple[Path, Path]:
    """Export a tiny ONNX graph whose weights live in a sidecar file."""
    import onnx
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(256, 256)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.fc(inputs)

    embedded = directory / "embedded.onnx"
    graph = directory / "model.onnx"
    model = Tiny().eval()
    dummy = torch.randn(1, 256)
    torch.onnx.export(
        model,
        (dummy,),
        str(embedded),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    onnx.save_model(
        onnx.load(str(embedded)),
        str(graph),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=1024,
    )
    embedded.unlink()
    sidecar = directory / "model.onnx.data"
    assert graph.is_file() and sidecar.is_file()
    assert sidecar.stat().st_size > 0
    return graph, sidecar


def test_onnx_artifact_files_and_size_include_external_data(tmp_path: Path):
    graph, sidecar = _write_tiny_external_onnx(tmp_path)
    files = onnx_artifact_files(graph)
    assert files[0] == graph
    assert sidecar in files
    expected = file_size_mb(graph) + file_size_mb(sidecar)
    assert artifact_size_mb(graph) == pytest.approx(expected)
    assert artifact_size_mb(graph) > file_size_mb(graph)
    metrics = onnx_file_metrics(graph, image_size=32, batch_size=1, benchmark=False)
    assert metrics["size_mb"] == pytest.approx(expected)


def test_latency_stats_from_fixed_samples():
    stats = latency_stats([10.0, 20.0, 30.0, 40.0, 50.0], batch_size=2)
    assert stats["p50"] == pytest.approx(30.0)
    assert stats["p90"] == pytest.approx(46.0)
    assert stats["p99"] == pytest.approx(49.6)
    assert stats["mean"] == pytest.approx(30.0)
    assert stats["std"] == pytest.approx(np_std([10.0, 20.0, 30.0, 40.0, 50.0]))
    assert stats["throughput_ips"] == pytest.approx(2 * 1000.0 / 30.0)


def np_std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return (sum((item - mean) ** 2 for item in values) / len(values)) ** 0.5


def test_time_ort_session_stats_on_fake_session():
    session = MagicMock()
    clock = iter(
        [
            0.000,
            0.010,  # 10 ms
            0.010,
            0.030,  # 20 ms
            0.030,
            0.060,  # 30 ms
        ]
    )
    with patch(
        "models.optimization.benchmark.time.perf_counter",
        side_effect=lambda: next(clock),
    ):
        stats = _time_ort_session(
            session, {"input": None}, warmup=2, runs=3, batch_size=1
        )
    assert session.run.call_count == 5
    assert stats["p50"] == pytest.approx(20.0)
    assert stats["mean"] == pytest.approx(20.0)
    assert stats["p90"] == pytest.approx(28.0)
    assert stats["throughput_ips"] == pytest.approx(50.0)
    assert set(stats) == {"p50", "p90", "p99", "mean", "std", "throughput_ips"}


def test_collect_benchmark_environment_has_cpu_and_ort_fields():
    environment = collect_benchmark_environment()
    assert environment["cpu_model"]
    assert environment["cpu_physical_cores"] >= 1
    assert isinstance(environment["avx2"], bool)
    assert isinstance(environment["avx512"], bool)
    assert isinstance(environment["vnni"], bool)
    assert environment["ort_version"]
    assert "CPUExecutionProvider" in environment["ort_providers"]


def test_format_benchmark_report_includes_cpu_and_gpu():
    report = format_benchmark_report(
        {
            "files": {
                "model.onnx": {
                    "size_mb": 2.5,
                    "latency_ms_cpu": 10.0,
                    "latency_ms_gpu": 3.25,
                },
                "model_fp16.engine": {
                    "size_mb": 1.0,
                    "latency_error": "trtexec not found on PATH",
                },
            }
        }
    )
    assert "Benchmark results:" in report
    assert "model.onnx: size=2.500 MB, cpu=10.000 ms, gpu=3.250 ms" in report
    assert "latency skipped" in report


def test_format_benchmark_report_empty():
    assert format_benchmark_report({}) == "Benchmark results: (no artifacts)"


def test_engine_file_metrics_records_gpu_latency(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine", return_value=1.5
    ) as mocked:
        metrics = engine_file_metrics(engine, runs=5)
    assert metrics["size_mb"] > 0
    assert metrics["latency_ms_gpu"] == 1.5
    mocked.assert_called_once()


def test_engine_file_metrics_soft_fails(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine",
        side_effect=RuntimeError("trtexec not found on PATH"),
    ):
        metrics = engine_file_metrics(engine)
    assert "size_mb" in metrics
    assert "latency_ms_gpu" not in metrics
    assert "trtexec not found" in metrics["latency_error"]


def test_onnx_file_metrics_soft_fails_invalid_model(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"not-onnx")
    metrics = onnx_file_metrics(onnx, image_size=32, batch_size=1, runs=1, warmup=0)
    assert "size_mb" in metrics
    assert "latency_ms_cpu" not in metrics
    assert "latency_error" in metrics


def test_benchmark_engine_parses_trtexec_median(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = (
        "[I] GPU Compute Time: min = 0.40 ms, max = 0.90 ms, "
        "mean = 0.55 ms, median = 0.52 ms\n"
    )
    completed.stderr = ""
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ) as mocked,
    ):
        latency = benchmark_engine(engine, runs=10, warmup_ms=100)
    assert latency == pytest.approx(0.52)
    cmd = mocked.call_args.args[0]
    assert cmd[0] == "/usr/bin/trtexec"
    assert f"--loadEngine={engine}" in cmd
    assert "--iterations=10" in cmd


def test_benchmark_engine_missing_binary(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with (
        patch("models.optimization.benchmark.shutil.which", return_value=None),
        pytest.raises(RuntimeError, match="trtexec not found"),
    ):
        benchmark_engine(engine)


def test_benchmark_engine_nonzero_exit(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 1
    completed.stdout = ""
    completed.stderr = "engine load failed"
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ),
        pytest.raises(RuntimeError, match="trtexec benchmark failed"),
    ):
        benchmark_engine(engine)


def test_benchmark_engine_unparseable_output(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    completed = MagicMock()
    completed.returncode = 0
    completed.stdout = "no timing lines here"
    completed.stderr = ""
    with (
        patch(
            "models.optimization.benchmark.shutil.which",
            return_value="/usr/bin/trtexec",
        ),
        patch(
            "models.optimization.benchmark.subprocess.run",
            return_value=completed,
        ),
        pytest.raises(RuntimeError, match="Could not parse GPU Compute Time"),
    ):
        benchmark_engine(engine)


def test_resolve_onnx_feed_uses_input_name_and_dynamic_dims():
    from models.optimization.benchmark import _resolve_onnx_feed

    inp = MagicMock()
    inp.name = "images"
    inp.shape = ["batch", 3, "h", "w"]
    session = MagicMock()
    session.get_inputs.return_value = [inp]

    feed = _resolve_onnx_feed(session, image_size=64, batch_size=2)
    assert list(feed) == ["images"]
    assert feed["images"].shape == (2, 3, 64, 64)
    assert feed["images"].dtype.name == "float32"


def test_resolve_onnx_feed_falls_back_for_non_nchw():
    from models.optimization.benchmark import _resolve_onnx_feed

    inp = MagicMock()
    inp.name = "input"
    inp.shape = [1, 3]
    session = MagicMock()
    session.get_inputs.return_value = [inp]

    feed = _resolve_onnx_feed(session, image_size=32, batch_size=1)
    assert feed["input"].shape == (1, 3, 32, 32)


def test_format_benchmark_report_cpu_only_marks_gpu_na():
    report = format_benchmark_report(
        {
            "files": {
                "model.onnx": {
                    "size_mb": 1.0,
                    "latency_ms_cpu": 2.0,
                    "skipped": {"gpu": "CUDA not available"},
                }
            }
        }
    )
    assert "cpu=2.000 ms" in report
    assert "gpu=n/a" in report


def test_onnx_file_metrics_records_cuda_unavailable_as_skipped(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    cpu_stats = {
        "p50": 4.5,
        "p90": 5.0,
        "p99": 5.5,
        "mean": 4.6,
        "std": 0.2,
        "throughput_ips": 222.2,
    }
    with (
        patch(
            "models.optimization.benchmark.benchmark_onnx_cpu",
            return_value=cpu_stats,
        ),
        patch(
            "models.optimization.benchmark.benchmark_onnx_gpu",
            side_effect=RuntimeError("CUDAExecutionProvider is not available"),
        ),
    ):
        metrics = onnx_file_metrics(onnx, image_size=32, batch_size=1)
    assert metrics["latency_ms_cpu"] == 4.5
    assert metrics["latency_cpu"]["p90"] == 5.0
    assert "latency_ms_gpu" not in metrics
    assert metrics["skipped"]["gpu"] == "CUDA not available"
    assert "latency_error" not in metrics


def test_onnx_file_metrics_keeps_latency_error_when_gpu_fails(tmp_path: Path):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")
    cpu_stats = {
        "p50": 4.5,
        "p90": 5.0,
        "p99": 5.5,
        "mean": 4.6,
        "std": 0.2,
        "throughput_ips": 222.2,
    }
    with (
        patch(
            "models.optimization.benchmark.benchmark_onnx_cpu",
            return_value=cpu_stats,
        ),
        patch(
            "models.optimization.benchmark.benchmark_onnx_gpu",
            side_effect=RuntimeError("CUDA session exploded"),
        ),
    ):
        metrics = onnx_file_metrics(onnx, image_size=32, batch_size=1)
    assert metrics["latency_ms_cpu"] == 4.5
    assert "latency_ms_gpu" not in metrics
    assert "gpu:" in metrics["latency_error"]


def test_benchmark_onnx_gpu_rejects_cpu_fallback(tmp_path: Path):
    from models.optimization.benchmark import benchmark_onnx_gpu

    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"onnx")

    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    fake_ort.SessionOptions.return_value = MagicMock()
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = "all"
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    onnx_input = MagicMock()
    onnx_input.name = "input"
    onnx_input.shape = [1, 3, 32, 32]
    session.get_inputs.return_value = [onnx_input]
    fake_ort.InferenceSession.return_value = session

    with (
        patch.dict("sys.modules", {"onnxruntime": fake_ort}),
        pytest.raises(RuntimeError, match="fell back"),
    ):
        benchmark_onnx_gpu(onnx, image_size=32, batch_size=1, runs=1, warmup=0)


def test_benchmark_engine_falls_back_to_ultralytics(tmp_path: Path):
    from models.optimization.benchmark import benchmark_engine

    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with (
        patch(
            "models.optimization.benchmark.benchmark_engine_trtexec",
            side_effect=RuntimeError("trtexec not found on PATH"),
        ),
        patch(
            "models.optimization.benchmark.benchmark_engine_ultralytics",
            return_value=2.25,
        ) as mocked,
    ):
        latency = benchmark_engine(engine, image_size=640, runs=3)
    assert latency == 2.25
    mocked.assert_called_once()


def test_benchmark_pytorch_times_tiny_module_under_inference_mode():
    import torch
    from torch import nn

    seen: list[bool] = []

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            seen.append(torch.is_inference_mode_enabled())
            return self.conv(inputs)

    stats = benchmark_pytorch(
        Tiny(),
        image_size=8,
        batch_size=2,
        warmup=1,
        runs=3,
        intra_op_threads=1,
    )
    assert seen
    assert all(seen)
    assert set(stats) == {"p50", "p90", "p99", "mean", "std", "throughput_ips"}
    assert stats["p50"] > 0
    assert stats["throughput_ips"] == pytest.approx(2 * 1000.0 / stats["p50"])


def test_session_options_set_the_thread_count_explicitly():
    # ORT pins its workers to cores only when the count is left at 0.
    with patch("models.optimization.benchmark._physical_core_count", return_value=6):
        assert _session_options(intra_op_threads=0).intra_op_num_threads == 6
        assert _session_options(intra_op_threads=3).intra_op_num_threads == 3


def test_pytorch_file_metrics_records_checkpoint_size(tmp_path: Path):
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs.mean(dim=(2, 3))

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"checkpoint-bytes")
    metrics = pytorch_file_metrics(
        Tiny(),
        weights_path=weights,
        image_size=8,
        batch_size=1,
        warmup=0,
        runs=2,
        intra_op_threads=1,
    )
    assert metrics["size_mb"] > 0
    assert metrics["batch_size"] == 1
    assert metrics["latency_ms_cpu"] == metrics["latency_cpu"]["p50"]


def _write_tiny_dynamic_onnx(path: Path) -> Path:
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.conv(inputs)

    dummy = torch.randn(1, 3, 8, 8)
    batch_dim = torch.export.Dim("batch", min=1)
    torch.onnx.export(
        Tiny().eval(),
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: batch_dim},),
    )
    return path


def test_onnx_batch_sweep_records_one_entry_per_size(tmp_path: Path):
    onnx_path = _write_tiny_dynamic_onnx(tmp_path / "model.onnx")
    metrics = sweep_onnx_file_metrics(
        onnx_path,
        image_size=8,
        batch_sizes=[1, 8],
        warmup=0,
        runs=2,
        intra_op_threads=1,
    )
    assert metrics["batch_size"] == 1
    assert metrics["latency_ms_cpu"] == metrics["latency_cpu"]["p50"]
    assert set(metrics["batches"]) == {"1", "8"}
    assert metrics["batches"]["1"]["latency_cpu"]["p50"] == metrics["latency_ms_cpu"]
    assert metrics["batches"]["8"]["batch_size"] == 8
    assert metrics["batches"]["8"]["latency_cpu"]["throughput_ips"] > 0


def test_engine_file_metrics_passes_image_size_for_fallback(tmp_path: Path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"engine")
    with patch(
        "models.optimization.benchmark.benchmark_engine",
        return_value=0.75,
    ) as mocked:
        metrics = engine_file_metrics(engine, image_size=640)
    assert metrics["latency_ms_gpu"] == 0.75
    assert mocked.call_args.kwargs["image_size"] == 640
