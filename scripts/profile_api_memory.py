"""Profile the API's memory while bundles load and under load (H3).

Two subcommands, both reading the API settings (``SERVING_MODELS_DIR`` and
the rest) through :func:`api.settings.load_api_settings`:

``load``
    Loads every serving model one at a time with
    :class:`api.services.model_service.ModelService`, the same loader the API
    uses, then runs a few warm-up inferences per model. For each model it
    records the change in resident memory (RSS) and in Python allocations
    traced by ``tracemalloc``. RSS includes ONNX Runtime's native buffers;
    ``tracemalloc`` sees only Python objects, so most model memory shows up in
    RSS alone. Models stay loaded, so the rows add up to the total. The first
    model also pays for ONNX Runtime's one-off thread pools and arenas.

``serve``
    Starts ``api.main:app`` under Uvicorn in this process with ``tracemalloc``
    on, samples RSS and traced memory every ``--interval`` seconds, runs
    ``scripts/run_load_test.py`` against it, and reports peak RSS plus the
    Python allocations that grew most between startup and the end of the
    load. ``tracemalloc`` slows Python code down, so take latency and RPS
    from a plain ``make load-test`` run, not from this one.

For native allocations by call stack, run ``serve`` under memray
(``make profile-memory-native``) with ``--no-tracemalloc``.

Examples::

    uv run python scripts/profile_api_memory.py load
    uv run python scripts/profile_api_memory.py serve --port 8001 --users 4 \
        --duration 60s
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import tracemalloc
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image  # noqa: E402

from api.services.inference_service import run_classify, run_detect  # noqa: E402
from api.services.model_service import ModelService  # noqa: E402
from api.settings import load_api_settings  # noqa: E402
from models.serving_metadata import METADATA_NAME  # noqa: E402
from scripts import run_load_test  # noqa: E402
from tests.performance.load_support import base_image_bytes  # noqa: E402

_MIB = 1024**2
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "load"


def rss_bytes() -> int:
    """Return this process's current resident set size in bytes.

    Reads ``/proc/self/statm`` on Linux. Elsewhere it falls back to
    :func:`peak_rss_bytes`, which is the best the standard library offers.
    """
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return peak_rss_bytes()


def peak_rss_bytes() -> int:
    """Return this process's peak resident set size in bytes.

    Reads ``VmHWM`` from ``/proc/self/status`` on Linux. ``getrusage``'s
    ``ru_maxrss`` is only the fallback: Linux keeps it across ``exec``, so a
    process started from a large parent (pytest with torch loaded) would
    report the parent's peak. ``resource`` is imported here, not at module
    load, because Windows has no such module; there the function returns 0
    (memory unknown) instead of failing.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
    except ImportError:
        return 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux and bytes on macOS.
    return peak if sys.platform == "darwin" else peak * 1024


def measure() -> dict[str, float]:
    """Return current RSS, peak RSS and traced Python memory, in MiB."""
    current, peak = (
        tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
    )
    return {
        "rss_mib": round(rss_bytes() / _MIB, 1),
        "peak_rss_mib": round(peak_rss_bytes() / _MIB, 1),
        "traced_mib": round(current / _MIB, 2),
        "traced_peak_mib": round(peak / _MIB, 2),
    }


def _delta(after: dict[str, float], before: dict[str, float], key: str) -> float:
    """Return ``after[key] - before[key]`` rounded for the report."""
    return round(after[key] - before[key], 2)


def model_names(models_dir: Path) -> list[str]:
    """Return serving model names that have at least one bundle version.

    Args:
        models_dir: ``SERVING_MODELS_DIR``.

    Returns:
        Sorted model directory names.
    """
    if not models_dir.is_dir():
        return []
    return sorted(
        {path.parent.parent.name for path in models_dir.glob(f"*/*/{METADATA_NAME}")}
    )


def _link_or_copy(source: Path, target: Path) -> None:
    """Make ``target`` a symlink to the directory ``source``, else a copy.

    Symlinks need extra rights on Windows; copying keeps the profiler
    working there at the cost of disk space and time.
    """
    try:
        target.symlink_to(source, target_is_directory=True)
    except (OSError, NotImplementedError):
        shutil.copytree(source, target)


def onnx_disk_bytes(path: Path) -> int:
    """Return the size on disk of an ONNX graph and its external-data files.

    Large models keep their weights in sidecar files (for example
    ``model_fp32.onnx.data``) that the graph names in each tensor's
    ``external_data`` ``location``. Those files are counted once each.

    Args:
        path: The ``.onnx`` graph file.

    Returns:
        Bytes of the graph plus every external-data file it references.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    locations: set[str] = set()

    def visit(graph: onnx.GraphProto) -> None:
        tensors = list(graph.initializer)
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("t"):
                    tensors.append(attr.t)
                tensors.extend(attr.tensors)
                if attr.HasField("g"):
                    visit(attr.g)
                for subgraph in attr.graphs:
                    visit(subgraph)
        for tensor in tensors:
            if tensor.data_location != onnx.TensorProto.EXTERNAL:
                continue
            for entry in tensor.external_data:
                if entry.key == "location":
                    locations.add(entry.value)

    visit(model.graph)
    total = path.stat().st_size
    for location in sorted(locations):
        sidecar = path.parent / location
        if sidecar.is_file():
            total += sidecar.stat().st_size
    return total


def _warm_up(service: ModelService, image: Image.Image, runs: int) -> None:
    """Run ``runs`` inferences per loaded bundle with its default format."""
    for bundle in service.bundles:
        run = run_classify if bundle.task == "classification" else run_detect
        for _ in range(runs):
            run(bundle, image)


def profile_load(*, warmup: int = 3, image_side: int = 224) -> dict[str, Any]:
    """Load each serving model in turn and record its memory cost.

    Each model is loaded from a temporary folder that links (or, where
    symlinks fail, copies) only that model's directory, so
    :meth:`ModelService.load_all` (and its version pins and format
    overrides) runs unchanged. ONNX sizes on disk are read after every
    memory reading, so parsing the graphs cannot skew the RSS numbers.

    Args:
        warmup: Inferences per bundle after loading, so ONNX Runtime's
            arenas reach their working size.
        image_side: Side of the synthetic warm-up image.

    Returns:
        Report with a row per model and the total.
    """
    settings = load_api_settings()
    serving = settings.serving
    root = serving.models_dir.resolve()
    image = Image.open(io.BytesIO(base_image_bytes(image_side))).convert("RGB")
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    baseline = measure()
    keep_alive: list[ModelService] = []
    rows: list[dict[str, Any]] = []
    graph_paths: list[list[Path]] = []
    with tempfile.TemporaryDirectory(prefix="profile-models-") as view_root:
        for name in model_names(root):
            view = Path(view_root) / name
            view.mkdir()
            _link_or_copy(root / name, view / name)
            view_settings = replace(serving, models_dir=view)
            service = ModelService(view_settings)
            before = measure()
            started = time.perf_counter()
            service.load_all(view_settings)
            load_seconds = time.perf_counter() - started
            loaded = measure()
            _warm_up(service, image, warmup)
            warmed = measure()
            keep_alive.append(service)
            # Paths under the original models folder, which outlives the view.
            graph_paths.append(
                [
                    root / session.path.relative_to(view)
                    for bundle in service.bundles
                    for session in bundle.sessions.values()
                ]
            )
            rows.append(
                {
                    "model": name,
                    "versions": [bundle.version for bundle in service.bundles],
                    "formats": sorted(
                        {fmt for bundle in service.bundles for fmt in bundle.sessions}
                    ),
                    "load_seconds": round(load_seconds, 2),
                    "rss_load_mib": _delta(loaded, before, "rss_mib"),
                    "rss_after_warmup_mib": _delta(warmed, before, "rss_mib"),
                    "traced_mib": _delta(warmed, before, "traced_mib"),
                }
            )
    final = measure()
    for row, paths in zip(rows, graph_paths, strict=True):
        onnx_bytes = sum(onnx_disk_bytes(path) for path in paths)
        row["onnx_bytes"] = onnx_bytes
        row["onnx_mib"] = round(onnx_bytes / _MIB, 1)
    return {
        "kind": "load",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models_dir": str(serving.models_dir),
        "intra_op_num_threads": serving.intra_op_num_threads,
        "warmup_runs": warmup,
        "machine": run_load_test.machine_info(),
        "baseline": baseline,
        "models": rows,
        "total": {
            "rss_mib": _delta(final, baseline, "rss_mib"),
            "traced_mib": _delta(final, baseline, "traced_mib"),
            "process_rss_mib": final["rss_mib"],
            "process_peak_rss_mib": final["peak_rss_mib"],
        },
    }


class MemorySampler:
    """Record :func:`measure` on a background thread.

    Args:
        interval: Seconds between samples.
    """

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.timeline: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = measure()
            sample["t"] = round(time.monotonic() - self._started, 1)
            self.timeline.append(sample)
            self._stop.wait(self.interval)

    def start(self) -> MemorySampler:
        """Start sampling."""
        self._thread.start()
        return self

    def stop(self) -> list[dict[str, float]]:
        """Stop sampling and return the timeline."""
        self._stop.set()
        self._thread.join()
        return self.timeline


def _top_growth(
    before: tracemalloc.Snapshot, after: tracemalloc.Snapshot, limit: int
) -> list[dict[str, Any]]:
    """Return the source lines whose traced memory grew most.

    Import machinery and tracemalloc's own frames are filtered out, so the
    list shows the API's allocations rather than lazily imported modules.
    """
    filters = [
        tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
        tracemalloc.Filter(False, "<frozen importlib._bootstrap_external>"),
        tracemalloc.Filter(False, "<frozen abc>"),
        tracemalloc.Filter(False, tracemalloc.__file__),
    ]
    stats = after.filter_traces(filters).compare_to(
        before.filter_traces(filters), "lineno"
    )
    return [
        {
            "where": str(stat.traceback[0]),
            "size_mib": round(stat.size / _MIB, 3),
            "growth_mib": round(stat.size_diff / _MIB, 3),
            "count": stat.count,
        }
        for stat in stats[:limit]
    ]


def profile_serve(args: argparse.Namespace) -> dict[str, Any]:
    """Run the API in-process under load and record its memory.

    Args:
        args: Parsed ``serve`` options.

    Returns:
        Report with startup and end-of-load memory, peak RSS, the sample
        timeline, the top growing allocations and the load summary.

    Raises:
        RuntimeError: The server did not start within ``--startup-timeout``.
    """
    import uvicorn

    use_tracemalloc = not args.no_tracemalloc
    if use_tracemalloc:
        tracemalloc.start()
    from api.main import app

    before_start = measure()
    server = uvicorn.Server(
        uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + args.startup_timeout
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("API server did not start; see the log above")
        time.sleep(0.2)
    startup = measure()
    startup_snapshot = tracemalloc.take_snapshot() if use_tracemalloc else None
    sampler = MemorySampler(args.interval).start()
    target_url = f"http://{args.host}:{args.port}"
    load_argv = [
        "--users",
        str(args.users),
        "--duration",
        args.duration,
        "--target-url",
        target_url,
        "--phases",
        args.phases,
        "--results-dir",
        str(args.results_dir / "serve"),
    ]
    try:
        load_exit = run_load_test.main(load_argv)
    finally:
        timeline = sampler.stop()
        after = measure()
        end_snapshot = tracemalloc.take_snapshot() if use_tracemalloc else None
        server.should_exit = True
        thread.join(timeout=30)
    summary_path = args.results_dir / "serve" / "summary.json"
    return {
        "kind": "serve",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tracemalloc": use_tracemalloc,
        "machine": run_load_test.machine_info(),
        "before_startup": before_start,
        "after_startup": startup,
        "after_load": after,
        "peak_rss_mib": max(
            [after["peak_rss_mib"], *(sample["rss_mib"] for sample in timeline)]
        ),
        "startup_rss_mib": round(startup["rss_mib"] - before_start["rss_mib"], 1),
        "load_growth_rss_mib": round(after["rss_mib"] - startup["rss_mib"], 1),
        "top_growth": (
            _top_growth(startup_snapshot, end_snapshot, args.top)
            if startup_snapshot and end_snapshot
            else []
        ),
        "timeline": timeline,
        "load_exit_code": load_exit,
        "load_summary": (
            json.loads(summary_path.read_text()) if summary_path.is_file() else None
        ),
    }


def _write(report: dict[str, Any], output: Path) -> None:
    """Write ``report`` as JSON, creating parent folders."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[profile-memory] wrote {output}")


def render_load_table(report: dict[str, Any]) -> str:
    """Render the ``load`` report's per-model rows as a Markdown table."""
    lines = [
        "| Model | Formats | ONNX MiB | RSS after load MiB | "
        "RSS after warm-up MiB | Python traced MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["models"]:
        lines.append(
            f"| {row['model']} | {', '.join(row['formats'])} | {row['onnx_mib']} | "
            f"{row['rss_load_mib']} | {row['rss_after_warmup_mib']} | "
            f"{row['traced_mib']} |"
        )
    total = report["total"]
    lines.append(
        f"| **All models** | | | | {total['rss_mib']} | {total['traced_mib']} |"
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    load = sub.add_parser("load", help="memory per model while bundles load")
    load.add_argument("--warmup", type=int, default=3)
    load.add_argument(
        "--output", type=Path, default=DEFAULT_RESULTS_DIR / "memory_load.json"
    )

    serve = sub.add_parser("serve", help="memory of the API process under load")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8001)
    serve.add_argument("--users", type=int, default=4)
    serve.add_argument("--duration", default="60s", help="per load phase")
    serve.add_argument("--phases", default="repeat,unique")
    serve.add_argument("--interval", type=float, default=1.0, help="sample seconds")
    serve.add_argument("--top", type=int, default=15, help="allocation lines to list")
    serve.add_argument("--startup-timeout", type=float, default=300.0)
    serve.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    serve.add_argument(
        "--no-tracemalloc",
        action="store_true",
        help="skip tracemalloc (use under memray, which traces natively)",
    )
    serve.add_argument(
        "--output", type=Path, default=DEFAULT_RESULTS_DIR / "memory_serve.json"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the chosen profile and write its JSON report."""
    args = parse_args(argv)
    if args.command == "load":
        report = profile_load(warmup=args.warmup)
        _write(report, args.output)
        print(render_load_table(report))
        return 0 if report["models"] else 1
    report = profile_serve(args)
    _write(report, args.output)
    print(
        f"[profile-memory] startup +{report['startup_rss_mib']} MiB RSS, "
        f"load +{report['load_growth_rss_mib']} MiB, peak {report['peak_rss_mib']} MiB"
    )
    return report["load_exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
