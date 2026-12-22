"""Unit tests for the H3 load-test runner, Docker sampler and memory profiler."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from scripts import docker_peak_memory, profile_api_memory, run_load_test
from scripts.docker_peak_memory import (
    DockerMemorySampler,
    parse_mem_usage,
    parse_size,
)
from tests.api.bundle_fixtures import write_bundle

STATS_CSV = """\
Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,\
Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,\
50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%
POST,/api/v1/classify,90,0,12,13.5,5,40,300,9.0,0.0,12,13,14,15,18,22,30,35,40,40,40
POST,/api/v1/detect,10,1,30,31.0,20,80,500,1.0,0.1,30,31,32,33,40,60,80,80,80,80,80
,Aggregated,100,1,13,15.2,5,80,320,10.0,0.1,13,14,15,16,20,30,50,60,80,80,80
"""


# --- docker_peak_memory ------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("512B", 512),
        ("1.5kB", 1500),
        ("2KiB", 2048),
        ("412.5MiB", int(412.5 * 1024**2)),
        ("7.47GiB", int(7.47 * 1024**3)),
        (" 1GB ", 1000**3),
    ],
)
def test_parse_size_handles_docker_units(text: str, expected: int) -> None:
    assert parse_size(text) == expected


@pytest.mark.parametrize("text", ["", "12", "12 parsecs", "MiB"])
def test_parse_size_rejects_bad_values(text: str) -> None:
    with pytest.raises(ValueError):
        parse_size(text)


def test_parse_mem_usage_splits_used_and_limit() -> None:
    assert parse_mem_usage("100MiB / 2GiB") == (100 * 1024**2, 2 * 1024**3)
    with pytest.raises(ValueError):
        parse_mem_usage("100MiB")


def test_read_container_memory_parses_docker_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        line = json.dumps({"Name": "ml-api-load", "MemUsage": "256MiB / 1GiB"})
        return subprocess.CompletedProcess(command, 0, stdout=line + "\n", stderr="")

    monkeypatch.setattr(docker_peak_memory.subprocess, "run", fake_run)

    used, limit = docker_peak_memory.read_container_memory("ml-api-load")

    assert (used, limit) == (256 * 1024**2, 1024**3)
    assert calls[0][:3] == ["docker", "stats", "--no-stream"]
    assert calls[0][-1] == "ml-api-load"


def test_read_container_memory_raises_when_docker_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        docker_peak_memory.subprocess,
        "run",
        lambda command, **_k: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="No such container: nope"
        ),
    )
    with pytest.raises(RuntimeError, match="No such container"):
        docker_peak_memory.read_container_memory("nope")


def test_sampler_keeps_peak_and_records_errors() -> None:
    readings = iter(
        [
            (100 * 1024**2, 1024**3),
            RuntimeError("docker hiccup"),
            (300 * 1024**2, 1024**3),
        ]
    )

    def reader(_container: str) -> tuple[int, int]:
        value = next(readings, (200 * 1024**2, 1024**3))
        if isinstance(value, Exception):
            raise value
        return value

    sampler = DockerMemorySampler("api", interval=0.01, reader=reader)
    deadline = time.monotonic() + 5
    with sampler:
        while sampler.report.samples < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
    report = sampler.report.to_dict()

    assert report["peak_mib"] == 300.0
    assert report["limit_mib"] == 1024.0
    assert report["errors"] == ["docker hiccup"]
    assert report["samples"] >= 3


def test_docker_peak_memory_main_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        docker_peak_memory,
        "read_container_memory",
        lambda _c, **_k: (64 * 1024**2, 1024**3),
    )
    output = tmp_path / "docker.json"

    exit_code = docker_peak_memory.main(
        ["--container", "api", "--duration", "0", "--output", str(output)]
    )

    assert exit_code == 0
    assert json.loads(output.read_text())["peak_mib"] == 64.0


# --- run_load_test -------------------------------------------------------------


def test_parse_stats_csv_reads_latency_percentiles(tmp_path: Path) -> None:
    path = tmp_path / "repeat_stats.csv"
    path.write_text(STATS_CSV)

    rows = run_load_test.parse_stats_csv(path)

    assert [row["name"] for row in rows] == [
        "/api/v1/classify",
        "/api/v1/detect",
        "Aggregated",
    ]
    aggregated = rows[-1]
    assert aggregated["requests"] == 100
    assert aggregated["failures"] == 1
    assert aggregated["error_rate"] == pytest.approx(0.01)
    assert (aggregated["p50_ms"], aggregated["p95_ms"], aggregated["p99_ms"]) == (
        13.0,
        30.0,
        60.0,
    )
    assert aggregated["rps"] == 10.0


def test_locust_command_is_headless_with_csv_and_html(tmp_path: Path) -> None:
    command = run_load_test.locust_command(
        locustfile=Path("tests/performance/locustfile.py"),
        users=8,
        spawn_rate=2.0,
        duration="90s",
        target_url="http://api:8000",
        prefix=tmp_path / "unique",
    )

    assert command[1:3] == ["-m", "locust"]
    for flag, value in (
        ("--users", "8"),
        ("--spawn-rate", "2.0"),
        ("--run-time", "90s"),
        ("--host", "http://api:8000"),
        ("--csv", str(tmp_path / "unique")),
        ("--html", f"{tmp_path / 'unique'}.html"),
    ):
        assert command[command.index(flag) + 1] == value
    assert "--headless" in command


def test_parse_args_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOAD_TARGET_URL", "http://gateway:8080")

    args = run_load_test.parse_args(["--users", "3"])

    assert args.target_url == "http://gateway:8080"
    assert args.phases == ["repeat", "unique"]
    assert args.spawn_rate == 3.0
    with pytest.raises(SystemExit):
        run_load_test.parse_args(["--phases", "repeat,warm"])
    with pytest.raises(SystemExit):
        run_load_test.parse_args(["--users", "0"])


def test_cached_responses_leaves_batch_items_out() -> None:
    cache = {
        "client": {
            "/api/v1/classify [m]": {"results": 10, "cached": 9},
            "/api/v1/detect": {"results": 5, "cached": 4},
            "/api/v1/batch [m]": {"results": 40, "cached": 0},
        }
    }

    assert run_load_test.cached_responses(cache) == (13, 15)
    assert run_load_test.cached_responses(None) == (0, 0)


def test_render_markdown_tables_every_phase(tmp_path: Path) -> None:
    path = tmp_path / "stats.csv"
    path.write_text(STATS_CSV)
    rows = run_load_test.parse_stats_csv(path)
    summary = {
        "started_at": "2026-12-22T10:00:00+00:00",
        "target_url": "http://localhost:8000",
        "users": 4,
        "spawn_rate": 4.0,
        "duration": "60s",
        "machine": {
            "os": "Linux",
            "cpu": "Test CPU",
            "logical_cpus": 2,
            "ram_gib": 7.5,
            "python": "3.12",
        },
        "phases": [
            {
                "phase": "repeat",
                "rows": rows,
                "cache": {
                    "client": {"/api/v1/classify": {"results": 90, "cached": 89}},
                    "server": {"hit": 89.0, "miss": 1.0, "hit_rate": 89 / 90},
                },
                "docker": {"peak_mib": 812.4},
            },
            {"phase": "unique", "rows": rows, "cache": None, "docker": None},
        ],
    }

    markdown = run_load_test.render_markdown(summary)

    assert "2 logical CPUs, 7.5 GiB RAM" in markdown
    assert "| repeat | Aggregated | 100 | 10.00 | 13 | 30 | 60 | 1.00% |" in markdown
    assert "| repeat | 89/90 | 89 | 1 | 98.9% | 812.4 |" in markdown
    assert "| unique | 0/0 | n/a | n/a | n/a | n/a |" in markdown


def test_main_writes_summary_and_fails_on_errors_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run_phase(phase: str, *, results_dir: Path, **_kwargs):
        stats = results_dir / f"{phase}_stats.csv"
        stats.write_text(STATS_CSV)
        return run_load_test.PhaseResult(
            phase=phase, returncode=1, rows=run_load_test.parse_stats_csv(stats)
        )

    monkeypatch.setattr(run_load_test, "run_phase", fake_run_phase)
    argv = ["--results-dir", str(tmp_path), "--phases", "unique"]

    assert run_load_test.main(argv) == 0
    assert run_load_test.main([*argv, "--fail-on-errors"]) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert [phase["phase"] for phase in summary["phases"]] == ["unique"]
    assert (tmp_path / "summary.md").read_text().startswith("Run at ")


def test_main_fails_when_a_phase_wrote_no_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_load_test,
        "run_phase",
        lambda phase, **_k: run_load_test.PhaseResult(phase=phase, returncode=2),
    )

    assert run_load_test.main(["--results-dir", str(tmp_path)]) == 1


def test_machine_info_has_no_host_name() -> None:
    info = run_load_test.machine_info()

    assert set(info) == {"os", "cpu", "logical_cpus", "ram_gib", "python"}


# --- profile_api_memory ----------------------------------------------------------


@pytest.fixture
def tiny_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    models_dir = tmp_path / "serving" / "models"
    write_bundle(
        models_dir,
        name="tiny_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
    )
    write_bundle(
        models_dir,
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone"],
        image_size=32,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    # A pin for one model must not break loading the other on its own.
    monkeypatch.setenv("SERVING_VERSION_PINS", "tiny_classifier=1")
    return models_dir


def test_memory_readings_are_positive() -> None:
    reading = profile_api_memory.measure()

    assert reading["rss_mib"] > 0
    assert reading["peak_rss_mib"] >= reading["rss_mib"] * 0.5


def test_model_names_lists_models_with_bundles(tiny_models_dir: Path) -> None:
    (tiny_models_dir / "empty_model").mkdir()

    assert profile_api_memory.model_names(tiny_models_dir) == [
        "tiny_classifier",
        "tiny_yolo",
    ]
    assert profile_api_memory.model_names(tiny_models_dir / "missing") == []


def test_profile_load_reports_each_model_and_total(
    tiny_models_dir: Path, tmp_path: Path
) -> None:
    output = tmp_path / "memory_load.json"

    exit_code = profile_api_memory.main(
        ["load", "--warmup", "1", "--output", str(output)]
    )

    assert exit_code == 0
    report = json.loads(output.read_text())
    assert [row["model"] for row in report["models"]] == [
        "tiny_classifier",
        "tiny_yolo",
    ]
    for row in report["models"]:
        assert row["formats"] == ["fp32", "int8"]
        assert row["versions"] == ["1"]
        assert row["onnx_mib"] >= 0
        assert row["load_seconds"] >= 0
    assert report["total"]["process_rss_mib"] > 0
    assert set(report["machine"]) >= {"cpu", "logical_cpus"}
    table = profile_api_memory.render_load_table(report)
    assert "| tiny_yolo | fp32, int8 |" in table
    assert "**All models**" in table


def test_profile_load_fails_without_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SERVING_MODELS_DIR", str(tmp_path / "none"))

    assert (
        profile_api_memory.main(["load", "--output", str(tmp_path / "out.json")]) == 1
    )
