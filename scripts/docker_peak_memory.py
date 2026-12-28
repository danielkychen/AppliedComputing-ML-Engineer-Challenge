"""Record a container's peak memory from ``docker stats`` during a load test.

``docker stats`` reports the cgroup memory use of a running container, which
includes ONNX Runtime's native allocations that ``tracemalloc`` cannot see.
This helper polls it at a fixed interval and keeps the peak.

Standalone use (stops after ``--duration`` seconds or on Ctrl-C)::

    uv run python scripts/docker_peak_memory.py --container ml-api-load \
        --duration 120 --output benchmarks/load/docker_stats.json

``scripts/run_load_test.py --container NAME`` runs the same sampler around
each load phase.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}
_SIZE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]+)\s*$")
_MIB = 1024**2


def parse_size(text: str) -> int:
    """Convert a ``docker stats`` size such as ``512.3MiB`` to bytes.

    Args:
        text: Size with a unit (``B``, ``kB``, ``MB``, ``KiB``, ``MiB``...).

    Returns:
        Size in bytes, rounded down.

    Raises:
        ValueError: The text is not a size with a known unit.
    """
    match = _SIZE.match(text)
    if not match:
        raise ValueError(f"not a docker size: {text!r}")
    number, unit = match.groups()
    factor = _UNITS.get(unit.lower())
    if factor is None:
        raise ValueError(f"unknown size unit in {text!r}")
    return int(float(number) * factor)


def parse_mem_usage(text: str) -> tuple[int, int]:
    """Parse the ``MemUsage`` column, ``"<used> / <limit>"``, into bytes.

    Args:
        text: For example ``"412.5MiB / 7.47GiB"``.

    Returns:
        ``(used_bytes, limit_bytes)``.

    Raises:
        ValueError: The text has no ``/`` separator or a bad size.
    """
    used, sep, limit = text.partition("/")
    if not sep:
        raise ValueError(f"not a docker MemUsage value: {text!r}")
    return parse_size(used), parse_size(limit)


def read_container_memory(container: str, *, timeout: float = 15.0) -> tuple[int, int]:
    """Return ``(used_bytes, limit_bytes)`` for ``container`` right now.

    Args:
        container: Container name or id.
        timeout: Seconds to wait for ``docker stats``.

    Returns:
        Current memory use and limit in bytes.

    Raises:
        RuntimeError: ``docker stats`` failed or printed nothing.
        ValueError: The output could not be parsed.
    """
    result = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{json .}}", container],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    line = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if result.returncode != 0 or not line:
        raise RuntimeError(
            f"docker stats {container} failed: {result.stderr.strip() or 'no output'}"
        )
    return parse_mem_usage(json.loads(line)["MemUsage"])


@dataclass
class MemoryReport:
    """Peak and samples of a container's memory use.

    Attributes:
        container: Container name or id.
        samples: Number of successful readings.
        peak_bytes: Highest memory use seen, or ``None`` when no reading
            succeeded (the peak is unknown, not zero).
        limit_bytes: Memory limit from the last reading, or ``None``.
        errors: Messages from readings that failed.
        timeline_mib: ``(seconds since start, MiB used)`` per reading.
    """

    container: str
    samples: int = 0
    peak_bytes: int | None = None
    limit_bytes: int | None = None
    errors: list[str] = field(default_factory=list)
    timeline_mib: list[tuple[float, float]] = field(default_factory=list)

    @property
    def peak_mib(self) -> float | None:
        """Return the peak in MiB, or ``None`` when no reading succeeded."""
        return None if self.peak_bytes is None else self.peak_bytes / _MIB

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with ``peak_mib`` and ``limit_mib``.

        With no successful reading, ``peak_mib`` and ``limit_mib`` are
        ``None`` and ``error`` holds the last failure, so a failed sampler
        is never reported as a measured peak of zero.
        """
        payload = asdict(self)
        peak = self.peak_mib
        payload["peak_mib"] = None if peak is None else round(peak, 1)
        payload["limit_mib"] = (
            None if self.limit_bytes is None else round(self.limit_bytes / _MIB, 1)
        )
        payload["error"] = (
            (self.errors[-1] if self.errors else "no readings")
            if peak is None
            else None
        )
        payload["errors"] = self.errors[:20]
        return payload


class PeriodicSampler:
    """Run ``sample`` every ``interval`` seconds between start and stop.

    Args:
        sample: Takes one reading; gets the seconds since the start.
        interval: Seconds to wait between readings.
    """

    def __init__(self, sample: Callable[[float], None], interval: float) -> None:
        self._sample = sample
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._started = 0.0

    @property
    def elapsed(self) -> float:
        """Seconds since :meth:`start`."""
        return time.monotonic() - self._started

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample(self.elapsed)
            self._stop.wait(self._interval)

    def start(self) -> None:
        """Start sampling on a daemon thread."""
        self._started = time.monotonic()
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling and wait for the last reading to finish."""
        self._stop.set()
        self._thread.join()


class DockerMemorySampler:
    """Poll ``docker stats`` on a background thread and keep the peak.

    Use as a context manager around the work to measure.

    Args:
        container: Container name or id.
        interval: Seconds between readings (``docker stats`` itself takes
            about a second).
        reader: Function returning ``(used, limit)`` for a container;
            defaults to :func:`read_container_memory`.
    """

    def __init__(
        self,
        container: str,
        *,
        interval: float = 1.0,
        reader: Callable[[str], tuple[int, int]] | None = None,
    ) -> None:
        self.report = MemoryReport(container=container)
        self._reader = reader
        self._sampler = PeriodicSampler(self._sample, interval)

    def _sample(self, elapsed: float) -> None:
        """Take one reading and fold it into the report."""
        reader = self._reader or read_container_memory
        try:
            used, limit = reader(self.report.container)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            self.report.errors.append(str(exc))
            return
        report = self.report
        report.samples += 1
        report.peak_bytes = max(report.peak_bytes or 0, used)
        report.limit_bytes = limit
        report.timeline_mib.append((round(elapsed, 1), round(used / _MIB, 1)))

    def start(self) -> DockerMemorySampler:
        """Start sampling on a daemon thread."""
        self._sampler.start()
        return self

    def stop(self) -> MemoryReport:
        """Stop sampling, take a final reading and return the report."""
        self._sampler.stop()
        self._sample(self._sampler.elapsed)
        return self.report

    def __enter__(self) -> DockerMemorySampler:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    """Sample a container for a while and write the report as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--container", required=True, help="container name or id")
    parser.add_argument("--duration", type=float, default=60.0, help="seconds")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds")
    parser.add_argument("--output", type=Path, help="JSON report path")
    args = parser.parse_args(argv)

    sampler = DockerMemorySampler(args.container, interval=args.interval).start()
    try:
        time.sleep(args.duration)
    except KeyboardInterrupt:
        pass
    report = sampler.stop()
    text = json.dumps(report.to_dict(), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if report.peak_mib is None:
        print(f"{args.container}: peak unavailable ({report.to_dict()['error']})")
    else:
        print(
            f"{args.container}: peak {report.peak_mib:.1f} MiB "
            f"over {report.samples} samples"
        )
    return 0 if report.samples else 1


if __name__ == "__main__":
    raise SystemExit(main())
