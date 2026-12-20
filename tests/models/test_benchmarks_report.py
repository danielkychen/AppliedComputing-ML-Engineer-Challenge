"""Tests for aggregating MLflow optimize metrics into benchmarks/ reports."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from models.benchmarks_report import main, parse_args
from models.optimization.report import (
    BenchmarkRow,
    metric_stem_to_artifact,
    render_markdown,
    write_benchmark_report,
)


def test_metric_stem_to_artifact():
    assert metric_stem_to_artifact("model_onnx") == "model.onnx"
    assert metric_stem_to_artifact("model_int8_onnx") == "model_int8.onnx"
    assert metric_stem_to_artifact("model_fp16_engine") == "model_fp16.engine"


def test_write_benchmark_report_empty(tmp_path: Path, mlflow_env: Path):
    out = tmp_path / "benchmarks"
    result = write_benchmark_report(output_dir=out)
    assert result["mlflow_optimize_runs"] == 0
    assert result["rows"] == 0
    assert (out / "summary.json").exists()
    assert (out / "comparison.md").exists()
    assert (out / "comparison.csv").exists()
    markdown = (out / "comparison.md").read_text()
    assert "No export metrics were found in MLflow optimize runs." in markdown
    summary = json.loads((out / "summary.json").read_text())
    assert "artifacts_root" not in summary
    assert summary["mlflow_optimize_runs"] == 0


def test_render_markdown_includes_percentile_columns_and_environment():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=10.0,
            latency_ms_cpu=5.0,
            latency_ms_gpu=None,
            p50=5.0,
            p90=6.0,
            p99=7.0,
            mean=5.2,
            std=0.4,
            throughput_ips=200.0,
        )
    ]
    environment = {
        "cpu_model": "Example CPU",
        "cpu_physical_cores": 4,
        "avx2": True,
        "avx512": False,
        "vnni": False,
        "ort_version": "1.32.0",
        "ort_providers": ["CPUExecutionProvider"],
    }
    text = render_markdown(rows, environment=environment)
    assert "p50" in text
    assert "p90" in text
    assert "p99" in text
    assert "throughput_ips" in text
    assert "CPU: Example CPU (4 physical cores)" in text
    assert "VNNI: no" in text
    assert "6.000" in text
    assert "200.00" in text
    assert " batch |" in text or "| batch |" in text
    assert "top1" in text
    assert "map50_95" in text
    assert "delta_vs_pytorch" in text


def test_render_markdown_includes_pytorch_and_batch_rows():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=9.0,
            latency_ms_gpu=None,
            p50=9.0,
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=8,
            size_mb=10.0,
            latency_ms_cpu=20.0,
            latency_ms_gpu=None,
            p50=20.0,
        ),
    ]
    text = render_markdown(rows)
    assert "| pytorch |" in text or " pytorch |" in text
    assert "| 1 |" in text
    assert "| 8 |" in text
    assert "pytorch" in text


def test_render_markdown_highlights():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=10.0,
            latency_ms_gpu=None,
            p50=10.0,
            top1=0.80,
            delta_vs_pytorch=0.0,
            model_uri="models:/a/1",
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=10.0,
            latency_ms_cpu=5.0,
            latency_ms_gpu=None,
            p50=5.0,
            top1=0.80,
            delta_vs_pytorch=0.0,
            model_uri="models:/a/1",
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model_int8.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=4.0,
            latency_ms_cpu=4.0,
            latency_ms_gpu=None,
            p50=4.0,
            top1=0.795,
            delta_vs_pytorch=-0.005,
            run_id="run-1",
            model_uri="models:/a/1",
        ),
        BenchmarkRow(
            experiment="b",
            model_type="resnet",
            variant="resnet50",
            artifact="model.onnx",
            export_dir="y",
            image_size=224,
            batch_size=1,
            size_mb=1.0,
            latency_ms_cpu=20.0,
            latency_ms_gpu=None,
            p50=20.0,
        ),
    ]
    text = render_markdown(rows)
    assert "Fastest GPU:" not in text
    assert "Smallest artifact:" not in text
    assert "### a / efficientnet b0 (models:/a/1)" in text
    assert "### b / resnet resnet50" in text
    assert "Fastest within accuracy budget: `model_int8.onnx`" in text
    assert "INT8 size vs FP32:" in text
    assert "Speed-up vs PyTorch: 2.50×" in text
    assert "run-1" in text
    assert "models:/a/1" in text


def test_render_markdown_skips_budget_highlight_without_accuracy():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=10.0,
            latency_ms_gpu=None,
            p50=10.0,
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=10.0,
            latency_ms_cpu=5.0,
            latency_ms_gpu=None,
            p50=5.0,
        ),
    ]
    text = render_markdown(rows)
    assert "Fastest within accuracy budget:" not in text
    assert "Speed-up vs PyTorch:" not in text


def test_render_markdown_highlights_do_not_mix_model_uris():
    rows = [
        BenchmarkRow(
            experiment="shared",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="prod",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=10.0,
            latency_ms_gpu=None,
            p50=10.0,
            top1=0.80,
            delta_vs_pytorch=0.0,
            model_uri="models:/shared/1",
        ),
        BenchmarkRow(
            experiment="shared",
            model_type="efficientnet",
            variant="b0",
            artifact="model_int8.onnx",
            export_dir="prod",
            image_size=224,
            batch_size=1,
            size_mb=4.0,
            latency_ms_cpu=4.0,
            latency_ms_gpu=None,
            p50=4.0,
            top1=0.795,
            delta_vs_pytorch=-0.005,
            model_uri="models:/shared/1",
        ),
        BenchmarkRow(
            experiment="shared",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="smoke",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=11.0,
            latency_ms_gpu=None,
            p50=11.0,
            top1=0.40,
            delta_vs_pytorch=0.0,
            model_uri="models:/shared/2",
        ),
        BenchmarkRow(
            experiment="shared",
            model_type="efficientnet",
            variant="b0",
            artifact="model_int8.onnx",
            export_dir="smoke",
            image_size=224,
            batch_size=1,
            size_mb=4.0,
            latency_ms_cpu=3.0,
            latency_ms_gpu=None,
            p50=3.0,
            top1=0.20,
            delta_vs_pytorch=-0.20,
            model_uri="models:/shared/2",
        ),
    ]
    text = render_markdown(rows)
    assert "### shared / efficientnet b0 (models:/shared/1)" in text
    assert "### shared / efficientnet b0 (models:/shared/2)" in text
    prod, smoke = text.split("### shared / efficientnet b0 (models:/shared/2)")
    assert "Fastest within accuracy budget: `model_int8.onnx`" in prod
    assert "Fastest within accuracy budget: `pytorch`" in smoke
    assert "Fastest within accuracy budget: `model_int8.onnx`" not in smoke


def test_render_markdown_speedup_requires_same_highlight_batch():
    rows = [
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="pytorch",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=12.0,
            latency_ms_cpu=10.0,
            latency_ms_gpu=None,
            p50=10.0,
            top1=0.80,
            delta_vs_pytorch=0.0,
            model_uri="models:/a/1",
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model.onnx",
            export_dir="x",
            image_size=224,
            batch_size=1,
            size_mb=10.0,
            latency_ms_cpu=5.0,
            latency_ms_gpu=None,
            p50=5.0,
            top1=0.80,
            delta_vs_pytorch=0.0,
            model_uri="models:/a/1",
        ),
        BenchmarkRow(
            experiment="a",
            model_type="efficientnet",
            variant="b0",
            artifact="model_int8.onnx",
            export_dir="x",
            image_size=224,
            batch_size=8,
            size_mb=4.0,
            latency_ms_cpu=2.0,
            latency_ms_gpu=None,
            p50=2.0,
            top1=0.795,
            delta_vs_pytorch=-0.005,
            model_uri="models:/a/1",
        ),
    ]
    text = render_markdown(rows)
    assert "INT8 size vs FP32:" not in text
    assert "`model_int8.onnx` vs `pytorch`" not in text
    assert "Speed-up vs PyTorch: 2.00× (`model.onnx` vs `pytorch` at batch 1)" in text


def test_cli_main_no_runs(tmp_path: Path, capsys, mlflow_env: Path):
    code = main(["--output-dir", str(tmp_path / "out")])
    assert code == 0
    assert "No MLflow optimize metrics found" in capsys.readouterr().out


def test_cli_wires_write(tmp_path: Path):
    with patch(
        "models.benchmarks_report.write_benchmark_report",
        return_value={
            "rows": 0,
            "mlflow_optimize_runs": 0,
            "comparison_md": "benchmarks/comparison.md",
            "comparison_csv": "benchmarks/comparison.csv",
            "summary": "benchmarks/summary.json",
        },
    ) as mocked:
        code = main(["--output-dir", "benchmarks"])
    assert code == 0
    mocked.assert_called_once_with(output_dir="benchmarks")


def test_parse_args_defaults():
    args = parse_args([])
    assert args.output_dir == "benchmarks"
    assert not hasattr(args, "disk_only")
    assert not hasattr(args, "artifacts_root")
