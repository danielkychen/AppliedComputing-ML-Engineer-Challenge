"""Smoke runs of ``make load-test`` and the memory profiler (H3).

One Locust user per cache phase, against the tiny ONNX bundles, in the
test-only ``LOAD_SEQUENTIAL`` mode (set by ``smoke_env``): a fixed sequence
of classify, detect, similar and batch requests over every model, repeated
``SMOKE_SEQUENCE_ROUNDS`` times, after which the run ends. Coverage and cache
hits are therefore exact, not left to random task picks. The real numbers
come from the laptop in the default weighted mode.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_load_test
from tests.conftest import free_port
from tests.performance.conftest import (
    REPO_ROOT,
    SMOKE_SEQUENCE_ROUNDS,
    SmokeApi,
)

# Upper bound only: the sequential plan ends each phase in about a second.
SMOKE_DURATION = "60s"
CLASSIFY = "/api/v1/classify [tiny_classifier]"
DETECT = "/api/v1/detect [tiny_yolo]"
SIMILAR = "/api/v1/similar [tiny_similarity]"
BATCH = "/api/v1/batch [tiny_classifier]"
BATCH_SIZE = 4  # load_support.DEFAULT_BATCH_SIZE


def _rows_by_name(phase: dict) -> dict[str, dict]:
    return {row["name"]: row for row in phase["rows"]}


def test_load_test_smoke_covers_endpoints_and_cache_phases(
    smoke_api: SmokeApi, tmp_path: Path
) -> None:
    results_dir = tmp_path / "load"
    rounds = SMOKE_SEQUENCE_ROUNDS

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
        rows = _rows_by_name(phase)
        # Models come from GET /api/v1/models; each gets ``rounds`` requests.
        assert set(rows) == {CLASSIFY, DETECT, SIMILAR, BATCH, "Aggregated"}, set(rows)
        for request in (CLASSIFY, DETECT, SIMILAR, BATCH):
            assert rows[request]["requests"] == rounds, (name, request)
        aggregated = rows["Aggregated"]
        assert aggregated["requests"] == 4 * rounds
        assert aggregated["failures"] == 0
        assert aggregated["p95_ms"] is not None

    # repeat: the first classify, detect and similar miss; every later one hits.
    repeat = phases["repeat"]["cache"]
    assert repeat["client"][CLASSIFY] == {
        "results": rounds,
        "cached": rounds - 1,
        "cached_rate": (rounds - 1) / rounds,
    }
    assert repeat["client"][DETECT]["cached"] == rounds - 1
    assert repeat["client"][SIMILAR]["cached"] == rounds - 1
    assert run_load_test.cached_responses(repeat) == (3 * (rounds - 1), 3 * rounds)
    assert repeat["server"] == {
        "hit": 3.0 * (rounds - 1),
        "miss": 3.0,
        "hit_rate": (rounds - 1) / rounds,
    }
    # Batch items run without the result cache.
    assert repeat["client"][BATCH] == {
        "results": rounds * BATCH_SIZE,
        "cached": 0,
        "cached_rate": 0.0,
    }

    # unique: every image's bytes differ, so nothing hits.
    unique = phases["unique"]["cache"]
    assert run_load_test.cached_responses(unique) == (0, 3 * rounds)
    assert unique["server"] == {"hit": 0.0, "miss": 3.0 * rounds, "hit_rate": 0.0}

    assert "| repeat |" in (results_dir / "summary.md").read_text()
    assert summary["machine"]["logical_cpus"]


def test_load_test_fails_when_models_cannot_be_discovered(
    smoke_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing listens on this port, so GET /api/v1/models fails. With no
    # LOAD_*_MODELS set the run must fail instead of testing one default model.
    monkeypatch.delenv("LOAD_CLASSIFY_MODELS", raising=False)
    monkeypatch.delenv("LOAD_DETECT_MODELS", raising=False)

    exit_code = run_load_test.main(
        [
            "--users",
            "1",
            "--duration",
            SMOKE_DURATION,
            "--target-url",
            f"http://127.0.0.1:{free_port()}",
            "--results-dir",
            str(tmp_path / "load"),
            "--phases",
            "repeat",
        ]
    )

    assert exit_code == 1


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
            SMOKE_DURATION,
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
    aggregated = _rows_by_name(load["phases"][0])["Aggregated"]
    assert aggregated["requests"] == 3 * SMOKE_SEQUENCE_ROUNDS
    assert aggregated["failures"] == 0
