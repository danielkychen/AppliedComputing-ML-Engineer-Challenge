"""Smoke runs of ``make load-test`` and the memory profiler (H3).

One Locust user for a few seconds per cache phase, against the tiny ONNX
bundles. These check that the tooling works end to end and that the cache
phases show the G10 cache effect; the real numbers come from the laptop.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts import run_load_test
from tests.performance.conftest import REPO_ROOT, SmokeApi, free_port

SMOKE_DURATION = "4s"


def _client_totals(phase: dict) -> tuple[int, int]:
    return run_load_test.cached_responses(phase["cache"])


def test_load_test_smoke_covers_endpoints_and_cache_phases(
    smoke_api: SmokeApi, tmp_path: Path
) -> None:
    results_dir = tmp_path / "load"

    exit_code = run_load_test.main(
        [
            "--users",
            "1",
            "--duration",
            SMOKE_DURATION,
            "--target-url",
            smoke_api.url,
            "--results-dir",
            str(results_dir),
            "--fail-on-errors",
        ]
    )

    assert exit_code == 0, (results_dir / "summary.md").read_text()
    summary = json.loads((results_dir / "summary.json").read_text())
    phases = {phase["phase"]: phase for phase in summary["phases"]}
    assert list(phases) == ["repeat", "unique"]
    for name, phase in phases.items():
        assert (results_dir / f"{name}_stats.csv").is_file()
        assert (results_dir / f"{name}.html").is_file()
        names = {row["name"] for row in phase["rows"]}
        # Models come from GET /api/v1/models, one row per endpoint and model.
        assert {
            "/api/v1/classify [tiny_classifier]",
            "/api/v1/detect [tiny_yolo]",
            "/api/v1/batch [tiny_classifier]",
            "Aggregated",
        } <= names, names
        aggregated = phase["rows"][-1]
        assert aggregated["name"] == "Aggregated"
        assert aggregated["requests"] > 0
        assert aggregated["failures"] == 0
        assert aggregated["p95_ms"] is not None

    repeat_cached, repeat_results = _client_totals(phases["repeat"])
    unique_cached, unique_results = _client_totals(phases["unique"])
    assert repeat_cached > 0
    assert unique_results > 0 and unique_cached == 0
    assert phases["repeat"]["cache"]["server"]["hit"] > 0
    assert phases["unique"]["cache"]["server"]["hit"] == 0
    assert phases["unique"]["cache"]["server"]["miss"] > 0
    assert repeat_results > 0
    # Batch items run without the result cache in both phases.
    batch = phases["repeat"]["cache"]["client"]["/api/v1/batch [tiny_classifier]"]
    assert batch["cached"] == 0
    assert "| repeat |" in (results_dir / "summary.md").read_text()
    assert summary["machine"]["logical_cpus"]


def test_profile_serve_smoke_records_memory_under_load(
    smoke_env: dict[str, str], tmp_path: Path
) -> None:
    output = tmp_path / "memory_serve.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/profile_api_memory.py",
            "serve",
            "--port",
            str(free_port()),
            "--users",
            "1",
            "--duration",
            "3s",
            "--phases",
            "repeat",
            "--top",
            "5",
            "--results-dir",
            str(tmp_path / "load"),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        env=smoke_env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(output.read_text())
    assert report["tracemalloc"] is True
    assert report["peak_rss_mib"] >= report["after_startup"]["rss_mib"] > 0
    assert report["timeline"]
    assert 0 < len(report["top_growth"]) <= 5
    load = report["load_summary"]
    assert [phase["phase"] for phase in load["phases"]] == ["repeat"]
    assert load["phases"][0]["rows"][-1]["failures"] == 0
