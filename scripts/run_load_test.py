"""Run the H3 Locust load test headless, once per cache phase.

``make load-test`` calls this script. For each phase it runs
``tests/performance/locustfile.py`` with a fixed user count and duration and
writes, under ``--results-dir`` (default ``benchmarks/load/``, gitignored):

* ``<phase>_stats.csv``, ``<phase>_stats_history.csv``, ``<phase>_failures.csv``
  and ``<phase>_exceptions.csv`` from Locust's ``--csv``;
* ``<phase>.html``, Locust's HTML report;
* ``<phase>_cache.json``, the client- and server-side cache counts;
* ``<phase>_docker.json``, the container's peak memory (with ``--container``);

and, for all phases, ``summary.json`` and ``summary.md`` with RPS, p50, p95
and p99 latency, error rate, cache hit rate, container peak memory and the
machine used. ``summary.md`` is ready to paste into
``benchmarks/api_load_test.md``.

Phases:

* ``repeat``: every request sends the same image, so after the first
  request per model the API answers from the Redis result cache.
* ``unique``: every image's bytes differ (same pixels), so every request
  misses the cache and runs inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.optimization.benchmark import collect_benchmark_environment  # noqa: E402
from scripts.docker_peak_memory import DockerMemorySampler  # noqa: E402
from tests.performance.load_support import (  # noqa: E402
    BATCH_PATH,
    DEFAULT_TARGET_URL,
    ENV_CACHE_SUMMARY,
    ENV_IMAGE_MODE,
    ENV_TARGET_URL,
    IMAGE_MODES,
)

DEFAULT_LOCUSTFILE = REPO_ROOT / "tests" / "performance" / "locustfile.py"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "load"
AGGREGATED = "Aggregated"
# Files one phase writes, as suffixes of ``results_dir / phase``.
PHASE_OUTPUT_SUFFIXES = (
    "_stats.csv",
    "_stats_history.csv",
    "_failures.csv",
    "_exceptions.csv",
    ".html",
    "_cache.json",
    "_docker.json",
)


@dataclass
class PhaseResult:
    """Outcome of one Locust run.

    Attributes:
        phase: Image mode (``repeat`` or ``unique``).
        returncode: Locust's exit code (1 means some requests failed).
        rows: Parsed ``<phase>_stats.csv`` rows, ``Aggregated`` last.
        cache: Contents of ``<phase>_cache.json``, if written.
        docker: Container memory report, with ``--container``.
    """

    phase: str
    returncode: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    cache: dict[str, Any] | None = None
    docker: dict[str, Any] | None = None

    @property
    def aggregated(self) -> dict[str, Any] | None:
        """Return the ``Aggregated`` row, or ``None`` if Locust wrote none."""
        for row in self.rows:
            if row["name"] == AGGREGATED:
                return row
        return None


def _number(value: str | None) -> float | None:
    """Parse a Locust CSV cell; ``N/A`` and blanks become ``None``."""
    if value is None or value.strip() in {"", "N/A"}:
        return None
    return float(value)


def parse_stats_csv(path: Path) -> list[dict[str, Any]]:
    """Read Locust's ``*_stats.csv`` into one dict per request name.

    Args:
        path: The ``<prefix>_stats.csv`` file.

    Returns:
        Rows with ``name``, ``requests``, ``failures``, ``error_rate``,
        ``rps``, ``avg_ms``, ``p50_ms``, ``p95_ms`` and ``p99_ms``.
    """
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            requests = int(record["Request Count"])
            failures = int(record["Failure Count"])
            rows.append(
                {
                    "name": record["Name"],
                    "requests": requests,
                    "failures": failures,
                    "error_rate": failures / requests if requests else 0.0,
                    "rps": _number(record["Requests/s"]),
                    "avg_ms": _number(record["Average Response Time"]),
                    "p50_ms": _number(record["50%"]),
                    "p95_ms": _number(record["95%"]),
                    "p99_ms": _number(record["99%"]),
                }
            )
    return rows


def _total_ram_bytes() -> int | None:
    """Return total physical RAM via ``sysconf``, else ``None`` (Windows)."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def machine_info() -> dict[str, Any]:
    """Describe the machine running the load test (no host name or user).

    CPU details come from
    :func:`models.optimization.benchmark.collect_benchmark_environment`, the
    same capture the Part 1 benchmark reports use, so the two compare.

    Returns:
        OS, CPU model, logical and physical core counts, AVX2 and VNNI
        support, ONNX Runtime version, total RAM and Python version.
    """
    environment = collect_benchmark_environment()
    total = _total_ram_bytes()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": environment["cpu_model"],
        "logical_cpus": os.cpu_count(),
        "physical_cores": environment["cpu_physical_cores"],
        "avx2": environment["avx2"],
        "vnni": environment["vnni"],
        "ort_version": environment["ort_version"],
        "ram_gib": round(total / 1024**3, 1) if total else None,
        "python": platform.python_version(),
    }


def locust_command(
    *,
    locustfile: Path,
    users: int,
    spawn_rate: float,
    duration: str,
    target_url: str,
    prefix: Path,
) -> list[str]:
    """Build the headless Locust command for one phase.

    Args:
        locustfile: Path to the Locust file.
        users: Concurrent simulated users.
        spawn_rate: Users started per second.
        duration: Run time in Locust syntax (``60s``, ``2m``).
        target_url: API base URL.
        prefix: Output prefix; CSVs get ``_stats.csv`` etc., HTML ``.html``.

    Returns:
        Arguments for :func:`subprocess.run`.
    """
    return [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(locustfile),
        "--headless",
        "--users",
        str(users),
        "--spawn-rate",
        str(spawn_rate),
        "--run-time",
        duration,
        "--host",
        target_url,
        "--csv",
        str(prefix),
        "--html",
        f"{prefix}.html",
        "--only-summary",
        "--stop-timeout",
        "10",
    ]


def phase_output_paths(results_dir: Path, phase: str) -> list[Path]:
    """Return every file a phase writes under ``results_dir``.

    Args:
        results_dir: Output folder.
        phase: ``repeat`` or ``unique``.

    Returns:
        Locust CSVs and HTML, the cache summary and the Docker report.
    """
    return [results_dir / f"{phase}{suffix}" for suffix in PHASE_OUTPUT_SUFFIXES]


def run_phase(
    phase: str,
    *,
    locustfile: Path,
    users: int,
    spawn_rate: float,
    duration: str,
    target_url: str,
    results_dir: Path,
    container: str | None = None,
) -> PhaseResult:
    """Run Locust for one image mode and collect its results.

    Args:
        phase: ``repeat`` or ``unique``.
        locustfile: Path to the Locust file.
        users: Concurrent simulated users.
        spawn_rate: Users started per second.
        duration: Run time in Locust syntax.
        target_url: API base URL.
        results_dir: Output folder.
        container: Container to sample with ``docker stats``, if any.

    Returns:
        The phase's parsed results. ``rows`` is empty when Locust wrote no
        stats, which :func:`main` reports as a failed phase.
    """
    prefix = results_dir / phase
    cache_path = results_dir / f"{phase}_cache.json"
    # A reused results folder must not leak an earlier run's numbers into
    # this one if Locust exits before writing its own files.
    for path in phase_output_paths(results_dir, phase):
        path.unlink(missing_ok=True)
    env = {
        **os.environ,
        ENV_IMAGE_MODE: phase,
        ENV_CACHE_SUMMARY: str(cache_path),
        ENV_TARGET_URL: target_url,
    }
    command = locust_command(
        locustfile=locustfile,
        users=users,
        spawn_rate=spawn_rate,
        duration=duration,
        target_url=target_url,
        prefix=prefix,
    )
    print(f"[load-test] phase {phase}: {users} users for {duration} -> {target_url}")
    sampler = DockerMemorySampler(container).start() if container else None
    try:
        completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
    finally:
        docker = sampler.stop().to_dict() if sampler else None
    if docker is not None:
        (results_dir / f"{phase}_docker.json").write_text(
            json.dumps(docker, indent=2) + "\n"
        )
    stats_path = Path(f"{prefix}_stats.csv")
    rows = parse_stats_csv(stats_path) if stats_path.is_file() else []
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else None
    return PhaseResult(
        phase=phase,
        returncode=completed.returncode,
        rows=rows,
        cache=cache,
        docker=docker,
    )


def _fmt(value: float | None, digits: int = 0) -> str:
    """Format a number for the Markdown table; ``None`` becomes ``n/a``."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def cached_responses(cache: dict[str, Any] | None) -> tuple[int, int]:
    """Return ``(cached, total)`` single-image responses from a cache summary.

    Batch items are left out: ``/api/v1/batch`` runs inference without the
    result cache, so counting its items would dilute the hit rate.

    Args:
        cache: Contents of ``<phase>_cache.json``, or ``None``.

    Returns:
        Cached and total ``/classify``, ``/detect`` and ``/similar`` responses.
    """
    client = (cache or {}).get("client") or {}
    single = {
        name: item for name, item in client.items() if not name.startswith(BATCH_PATH)
    }
    return (
        sum(item["cached"] for item in single.values()),
        sum(item["results"] for item in single.values()),
    )


def docker_peak_cell(docker: dict[str, Any] | None) -> str:
    """Format a phase's container peak for the summary table.

    Args:
        docker: The phase's ``docker stats`` report, or ``None`` when no
            container was sampled.

    Returns:
        The peak in MiB, ``n/a`` without a container, or ``unavailable``
        with the reason when every reading failed.
    """
    if docker is None:
        return "n/a"
    if docker.get("peak_mib") is None:
        reason = str(docker.get("error") or "no readings").replace("|", "/")
        reason = " ".join(reason.split())
        if len(reason) > 80:
            reason = reason[:77] + "..."
        return f"unavailable ({reason})"
    return _fmt(docker["peak_mib"], 1)


def render_markdown(summary: dict[str, Any]) -> str:
    """Render ``summary.json`` as Markdown tables for the report.

    Args:
        summary: The dict written to ``summary.json``.

    Returns:
        Markdown text.
    """
    machine = summary["machine"]
    lines = [
        f"Run at {summary['started_at']} against `{summary['target_url']}`: "
        f"{summary['users']} users, spawn rate {summary['spawn_rate']}/s, "
        f"{summary['duration']} per phase.",
        "",
        f"Machine: {machine['os']}, {machine['cpu']}, "
        f"{machine['logical_cpus']} logical CPUs, {machine['ram_gib']} GiB RAM, "
        f"AVX2 {'yes' if machine.get('avx2') else 'no'}, "
        f"ONNX Runtime {machine.get('ort_version') or 'unknown'}, "
        f"Python {machine['python']}.",
        "",
        "| Phase | Request | Requests | RPS | p50 ms | p95 ms | p99 ms | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase in summary["phases"]:
        for row in phase["rows"]:
            lines.append(
                f"| {phase['phase']} | {row['name']} | {row['requests']} | "
                f"{_fmt(row['rps'], 2)} | {_fmt(row['p50_ms'])} | "
                f"{_fmt(row['p95_ms'])} | {_fmt(row['p99_ms'])} | "
                f"{row['error_rate']:.2%} |"
            )
    lines += [
        "",
        "Batch items do not go through the result cache, so the client column",
        "counts `/classify`, `/detect` and `/similar` responses only.",
        "",
        "| Phase | Client cached responses | Server hits | Server misses | "
        "Server hit rate | Container peak MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase in summary["phases"]:
        cache = phase.get("cache") or {}
        cached, results = cached_responses(cache)
        server = cache.get("server") or {}
        docker = phase.get("docker")
        lines.append(
            f"| {phase['phase']} | {cached}/{results} | "
            f"{_fmt(server.get('hit'))} | {_fmt(server.get('miss'))} | "
            f"{_fmt(server['hit_rate'] * 100, 1) + '%' if server else 'n/a'} | "
            f"{docker_peak_cell(docker)} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument(
        "--spawn-rate",
        type=float,
        default=None,
        help="users started per second (default: all at once)",
    )
    parser.add_argument("--duration", default="60s", help="per phase, e.g. 60s or 2m")
    parser.add_argument(
        "--target-url",
        default=os.environ.get(ENV_TARGET_URL) or DEFAULT_TARGET_URL,
        help=f"API base URL (default ${ENV_TARGET_URL} or {DEFAULT_TARGET_URL})",
    )
    parser.add_argument(
        "--phases",
        default=",".join(IMAGE_MODES),
        help="comma-separated image modes to run, in order",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--locustfile", type=Path, default=DEFAULT_LOCUSTFILE)
    parser.add_argument(
        "--container", help="sample this container's memory with docker stats"
    )
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="exit 1 when any request failed (the smoke test uses this)",
    )
    args = parser.parse_args(argv)
    phases = [item.strip() for item in args.phases.split(",") if item.strip()]
    unknown = [item for item in phases if item not in IMAGE_MODES]
    if unknown or not phases:
        parser.error(f"--phases must be drawn from {IMAGE_MODES}, got {args.phases!r}")
    if args.users < 1:
        parser.error("--users must be >= 1")
    args.phases = phases
    if args.spawn_rate is None:
        args.spawn_rate = float(args.users)
    return args


def main(argv: list[str] | None = None) -> int:
    """Run every phase, write ``summary.json`` and ``summary.md``.

    Returns:
        0 when every phase ran (and, with ``--fail-on-errors``, no request
        failed); 1 otherwise.
    """
    args = parse_args(argv)
    # Absolute, because Locust runs with cwd=REPO_ROOT and must write where
    # this process reads.
    results_dir: Path = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    results = [
        run_phase(
            phase,
            locustfile=args.locustfile,
            users=args.users,
            spawn_rate=args.spawn_rate,
            duration=args.duration,
            target_url=args.target_url,
            results_dir=results_dir,
            container=args.container,
        )
        for phase in args.phases
    ]
    summary = {
        "started_at": started_at,
        "target_url": args.target_url,
        "users": args.users,
        "spawn_rate": args.spawn_rate,
        "duration": args.duration,
        "machine": machine_info(),
        "phases": [
            {
                "phase": result.phase,
                "returncode": result.returncode,
                "rows": result.rows,
                "cache": result.cache,
                "docker": result.docker,
            }
            for result in results
        ],
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    markdown = render_markdown(summary)
    (results_dir / "summary.md").write_text(markdown)
    print(markdown)

    ok = True
    for result in results:
        aggregated = result.aggregated
        if aggregated is None or result.returncode not in (0, 1):
            print(
                f"[load-test] phase {result.phase} produced no results "
                f"(Locust exit code {result.returncode})",
                file=sys.stderr,
            )
            ok = False
        elif args.fail_on_errors and aggregated["failures"]:
            print(
                f"[load-test] phase {result.phase}: "
                f"{aggregated['failures']} failed requests",
                file=sys.stderr,
            )
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
