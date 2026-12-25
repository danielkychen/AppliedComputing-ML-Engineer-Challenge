"""Inference latency helpers for exported ONNX and TensorRT artifacts."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from models.optimization.formats import artifact_size_mb, file_size_mb

_DEFAULT_WARMUP = 10
_DEFAULT_RUNS = 100
_DEFAULT_INTRA_OP_THREADS = 0
_CUDA_NOT_AVAILABLE = "CUDA not available"
_TRTEXEC_MEDIAN_RE = re.compile(
    r"GPU Compute Time:.*?median\s*=\s*([\d.]+)\s*ms",
    re.IGNORECASE | re.DOTALL,
)
_TRTEXEC_MEAN_RE = re.compile(
    r"GPU Compute Time:.*?mean\s*=\s*([\d.]+)\s*ms",
    re.IGNORECASE | re.DOTALL,
)


def latency_stats(samples_ms: list[float], *, batch_size: int) -> dict[str, float]:
    """Summarize timed latencies as percentiles, mean, std and throughput.

    Args:
        samples_ms: Per-run latencies in milliseconds.
        batch_size: Images processed in each timed run.

    Returns:
        Dict with ``p50``, ``p90``, ``p99``, ``mean``, ``std`` and
        ``throughput_ips`` (images per second at p50).

    Raises:
        ValueError: If ``samples_ms`` is empty or ``batch_size`` is not positive.
    """
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    values = np.asarray(samples_ms, dtype=np.float64)
    p50 = float(np.percentile(values, 50))
    throughput = (float(batch_size) * 1000.0 / p50) if p50 > 0 else 0.0
    return {
        "p50": p50,
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "throughput_ips": throughput,
    }


def _cpuinfo_text() -> str:
    path = Path("/proc/cpuinfo")
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        import cpuinfo  # type: ignore[import-not-found]
    except ImportError:
        return ""
    info = cpuinfo.get_cpu_info()
    flags = " ".join(str(flag) for flag in info.get("flags") or [])
    model = str(info.get("brand_raw") or info.get("brand") or "")
    cores = info.get("count")
    lines = [f"model name\t: {model}", f"flags\t\t: {flags}"]
    if cores is not None:
        lines.append(f"cpu cores\t: {cores}")
    return "\n".join(lines)


def _parse_cpuinfo(text: str) -> tuple[str, int, set[str]]:
    model = ""
    flags: set[str] = set()
    physical_ids: set[tuple[str, str]] = set()
    cpu_cores: int | None = None
    physical_id = "0"
    core_id: str | None = None

    def _flush_core() -> None:
        nonlocal core_id
        if core_id is not None:
            physical_ids.add((physical_id, core_id))
            core_id = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_core()
            physical_id = "0"
            continue
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key_l = key.lower()
        if key_l in {"model name", "cpu model", "hardware"} and not model:
            model = value
        elif key_l == "flags" or key_l == "features":
            flags.update(value.lower().split())
        elif key_l == "physical id":
            physical_id = value
        elif key_l == "core id":
            core_id = value
        elif key_l == "cpu cores" and cpu_cores is None:
            try:
                cpu_cores = int(value)
            except ValueError:
                pass
    _flush_core()

    if physical_ids:
        cores = len(physical_ids)
    elif cpu_cores is not None:
        cores = cpu_cores
    else:
        cores = os.cpu_count() or 1
    if not model:
        model = platform.processor() or platform.machine() or "unknown"
    return model, cores, flags


def collect_benchmark_environment() -> dict[str, Any]:
    """Collect CPU, ISA and ONNX Runtime metadata for a benchmark run.

    Returns:
        Mapping with CPU model, physical core count, AVX2 / AVX-512 / VNNI
        flags, ORT version and available execution providers.
    """
    model, cores, flags = _parse_cpuinfo(_cpuinfo_text())
    vnni = bool(
        flags
        & {
            "avx512_vnni",
            "avx512vnni",
            "avx_vnni",
            "avxvnni",
        }
    )
    avx512 = any(flag.startswith("avx512") for flag in flags)
    environment: dict[str, Any] = {
        "cpu_model": model,
        "cpu_physical_cores": cores,
        "avx2": "avx2" in flags,
        "avx512": avx512,
        "vnni": vnni,
        "ort_version": None,
        "ort_providers": [],
    }
    try:
        import onnxruntime as ort
    except ImportError:
        return environment
    environment["ort_version"] = getattr(ort, "__version__", None)
    environment["ort_providers"] = list(ort.get_available_providers())
    return environment


def environment_mlflow_params(environment: dict[str, Any]) -> dict[str, str]:
    """Flatten an environment block into string MLflow params.

    Args:
        environment: Mapping from :func:`collect_benchmark_environment`.

    Returns:
        ``env_*`` params suitable for ``log_optimize_run``.
    """
    providers = environment.get("ort_providers") or []
    if isinstance(providers, (list, tuple)):
        providers_txt = ",".join(str(item) for item in providers)
    else:
        providers_txt = str(providers)
    return {
        "env_cpu_model": str(environment.get("cpu_model") or ""),
        "env_cpu_physical_cores": str(environment.get("cpu_physical_cores") or ""),
        "env_avx2": str(bool(environment.get("avx2"))).lower(),
        "env_avx512": str(bool(environment.get("avx512"))).lower(),
        "env_vnni": str(bool(environment.get("vnni"))).lower(),
        "env_ort_version": str(environment.get("ort_version") or ""),
        "env_ort_providers": providers_txt,
    }


def environment_from_mlflow_params(params: dict[str, Any]) -> dict[str, Any] | None:
    """Rebuild an environment block from MLflow optimize params.

    Args:
        params: Run params that may include ``env_*`` keys.

    Returns:
        Environment mapping, or ``None`` when no CPU model was logged.
    """
    model = params.get("env_cpu_model")
    if not model:
        return None

    def _flag(key: str) -> bool:
        return str(params.get(key, "")).lower() in {"1", "true", "yes"}

    cores_raw = params.get("env_cpu_physical_cores")
    try:
        cores = int(cores_raw) if cores_raw not in (None, "") else None
    except (TypeError, ValueError):
        cores = None
    providers_raw = str(params.get("env_ort_providers") or "")
    providers = [item for item in providers_raw.split(",") if item]
    return {
        "cpu_model": str(model),
        "cpu_physical_cores": cores,
        "avx2": _flag("env_avx2"),
        "avx512": _flag("env_avx512"),
        "vnni": _flag("env_vnni"),
        "ort_version": params.get("env_ort_version") or None,
        "ort_providers": providers,
    }


def _median_ms(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def _physical_core_count() -> int:
    """Return the number of physical CPU cores."""
    _model, cores, _flags = _parse_cpuinfo(_cpuinfo_text())
    return cores


def _session_options(*, intra_op_threads: int) -> Any:
    """Build ORT options; ``0`` threads means one per physical core.

    ORT's own default uses as many threads but pins its workers to cores. The
    calling thread isn't pinned, so it can share a core with a worker for a
    whole run, which made runs up to 1.8x slower on a 2-core CPU. ORT doesn't
    pin workers when the thread count is set explicitly.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = int(intra_op_threads) or _physical_core_count()
    return options


def _make_ort_session(
    onnx_path: Path,
    *,
    providers: list[str],
    intra_op_threads: int,
) -> Any:
    import onnxruntime as ort

    return ort.InferenceSession(
        str(onnx_path),
        sess_options=_session_options(intra_op_threads=intra_op_threads),
        providers=providers,
    )


def _resolve_onnx_feed(
    session: Any, *, image_size: int, batch_size: int
) -> dict[str, np.ndarray]:
    """Build a float32 feed dict from the first ONNX input."""
    inp = session.get_inputs()[0]
    name = inp.name
    shape = list(inp.shape)
    resolved: list[int] = []
    for idx, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        elif idx == 0:
            resolved.append(batch_size)
        elif idx == 1:
            resolved.append(3)
        else:
            resolved.append(image_size)
    if len(resolved) != 4:
        resolved = [batch_size, 3, image_size, image_size]
    return {name: np.random.randn(*resolved).astype(np.float32)}


def _time_ort_session(
    session: Any,
    feed: dict[str, np.ndarray],
    *,
    warmup: int,
    runs: int,
    batch_size: int,
) -> dict[str, float]:
    for _ in range(warmup):
        session.run(None, feed)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000.0)
    return latency_stats(times, batch_size=batch_size)


def _is_cuda_unavailable(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "cudaexecutionprovider is not available" in text
        or "cuda not available" in text
        or "cuda is not available" in text
    )


def _store_latency_stats(
    metrics: dict[str, Any],
    *,
    device: str,
    stats: dict[str, float],
) -> None:
    metrics[f"latency_{device}"] = dict(stats)
    metrics[f"latency_ms_{device}"] = float(stats["p50"])


def benchmark_onnx(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
    providers: list[str] | None = None,
) -> dict[str, float]:
    """Return ORT latency stats for ``providers``.

    Args:
        onnx_path: Exported ONNX graph.
        image_size: Spatial size used when an input dim is dynamic.
        batch_size: Batch size used when the leading dim is dynamic.
        warmup: Untimed warmup iterations.
        runs: Timed iterations.
        intra_op_threads: ORT intra-op thread count (``0`` = physical cores).
        providers: Execution providers; defaults to CPU.

    Returns:
        Stats dict from :func:`latency_stats`.
    """
    session = _make_ort_session(
        onnx_path,
        providers=providers or ["CPUExecutionProvider"],
        intra_op_threads=intra_op_threads,
    )
    feed = _resolve_onnx_feed(session, image_size=image_size, batch_size=batch_size)
    return _time_ort_session(
        session, feed, warmup=warmup, runs=runs, batch_size=batch_size
    )


def benchmark_onnx_cpu(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    runs: int = _DEFAULT_RUNS,
    warmup: int = _DEFAULT_WARMUP,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, float]:
    """Return CPU ORT latency stats."""
    return benchmark_onnx(
        onnx_path,
        image_size=image_size,
        batch_size=batch_size,
        warmup=warmup,
        runs=runs,
        intra_op_threads=intra_op_threads,
        providers=["CPUExecutionProvider"],
    )


def benchmark_onnx_gpu(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    runs: int = _DEFAULT_RUNS,
    warmup: int = _DEFAULT_WARMUP,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, float]:
    """Return CUDA ORT latency stats, or raise if CUDA EP is unavailable."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDAExecutionProvider is not available in onnxruntime")

    session = _make_ort_session(
        onnx_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        intra_op_threads=intra_op_threads,
    )
    active = list(session.get_providers())
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError(
            "CUDAExecutionProvider was requested but the ORT session fell back "
            f"to {active}"
        )
    feed = _resolve_onnx_feed(session, image_size=image_size, batch_size=batch_size)
    return _time_ort_session(
        session, feed, warmup=warmup, runs=runs, batch_size=batch_size
    )


def _parse_trtexec_latency_ms(output: str) -> float:
    match = _TRTEXEC_MEDIAN_RE.search(output) or _TRTEXEC_MEAN_RE.search(output)
    if not match:
        raise RuntimeError(
            f"Could not parse GPU Compute Time from trtexec output:\n{output[-2000:]}"
        )
    return float(match.group(1))


def benchmark_engine_trtexec(
    engine_path: Path,
    *,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
) -> float:
    """Return TensorRT engine latency (ms) via ``trtexec --loadEngine``."""
    binary = trtexec_path or shutil.which("trtexec")
    if not binary:
        raise RuntimeError("trtexec not found on PATH")
    if not engine_path.exists():
        raise FileNotFoundError(f"Engine not found: {engine_path}")

    cmd = [
        binary,
        f"--loadEngine={engine_path}",
        f"--warmUp={warmup_ms}",
        "--duration=0",
        f"--iterations={runs}",
    ]
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    output = f"{completed.stdout}\n{completed.stderr}"
    if completed.returncode != 0:
        raise RuntimeError(
            f"trtexec benchmark failed:\ncmd: {' '.join(cmd)}\n{output[-4000:]}"
        )
    return _parse_trtexec_latency_ms(output)


def benchmark_engine_ultralytics(
    engine_path: Path,
    *,
    image_size: int,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
) -> float:
    """Time a YOLO TensorRT engine via Ultralytics ``predict``.

    Used when engines were built without ``trtexec`` on PATH (Ultralytics /
    tensorrt Python package path).
    """
    from ultralytics import YOLO

    if not engine_path.exists():
        raise FileNotFoundError(f"Engine not found: {engine_path}")

    model = YOLO(str(engine_path))
    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(image, verbose=False)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(image, verbose=False)
        times.append((time.perf_counter() - start) * 1000.0)
    return _median_ms(times)


def benchmark_engine(
    engine_path: Path,
    *,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
    image_size: int | None = None,
    warmup: int = _DEFAULT_WARMUP,
) -> float:
    """Return engine GPU latency, preferring ``trtexec`` then Ultralytics."""
    errors: list[str] = []

    try:
        return benchmark_engine_trtexec(
            engine_path,
            runs=runs,
            warmup_ms=warmup_ms,
            trtexec_path=trtexec_path,
        )
    except Exception as exc:  # noqa: BLE001 — try fallback
        errors.append(f"trtexec: {exc}")

    if image_size is not None:
        try:
            return benchmark_engine_ultralytics(
                engine_path,
                image_size=image_size,
                warmup=warmup,
                runs=runs,
            )
        except Exception as exc:  # noqa: BLE001 — report all failures
            errors.append(f"ultralytics: {exc}")
    else:
        errors.append(
            "ultralytics: skipped (image_size required for YOLO engine fallback)"
        )

    raise RuntimeError("; ".join(errors))


def onnx_file_metrics(
    path: Path,
    *,
    image_size: int,
    batch_size: int,
    benchmark: bool = True,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, Any]:
    """Size (+ optional CPU/GPU ORT latency stats) metrics for an ONNX file."""
    metrics: dict[str, Any] = {"size_mb": artifact_size_mb(path)}
    if not benchmark:
        return metrics

    errors: list[str] = []
    skipped: dict[str, str] = {}
    try:
        cpu_stats = benchmark_onnx_cpu(
            path,
            image_size=image_size,
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
            intra_op_threads=intra_op_threads,
        )
        _store_latency_stats(metrics, device="cpu", stats=cpu_stats)
    except Exception as exc:  # noqa: BLE001 — keep export successful
        errors.append(f"cpu: {exc}")

    try:
        gpu_stats = benchmark_onnx_gpu(
            path,
            image_size=image_size,
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
            intra_op_threads=intra_op_threads,
        )
        _store_latency_stats(metrics, device="gpu", stats=gpu_stats)
    except Exception as exc:  # noqa: BLE001 — GPU is optional
        if _is_cuda_unavailable(exc):
            skipped["gpu"] = _CUDA_NOT_AVAILABLE
        else:
            errors.append(f"gpu: {exc}")

    if skipped:
        metrics["skipped"] = skipped
    if errors:
        metrics["latency_error"] = "; ".join(errors)
    return metrics


@contextmanager
def _torch_thread_limit(intra_op_threads: int):
    """Temporarily match PyTorch intra-op threads to the ORT setting."""
    import torch

    previous: int | None = None
    if intra_op_threads > 0:
        previous = int(torch.get_num_threads())
        torch.set_num_threads(int(intra_op_threads))
    try:
        yield
    finally:
        if previous is not None:
            torch.set_num_threads(previous)


def _resolve_benchmark_module(model: Any) -> Any:
    """Return the torch module timed for the PyTorch eager baseline."""
    if hasattr(model, "backbone"):
        return model.backbone
    if hasattr(model, "nn_module"):
        return model.nn_module
    return model


def benchmark_pytorch(
    model: Any,
    *,
    image_size: int,
    batch_size: int,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, float]:
    """Return CPU eager latency stats for a loaded checkpoint.

    Args:
        model: Classifier wrapper, YOLO wrapper, or ``nn.Module``.
        image_size: Spatial size of the dummy NCHW input.
        batch_size: Leading dimension of the dummy input.
        warmup: Untimed warmup iterations.
        runs: Timed iterations.
        intra_op_threads: Torch thread count (``0`` = runtime default).

    Returns:
        Stats dict from :func:`latency_stats`.
    """
    import torch

    module = _resolve_benchmark_module(model)
    device = torch.device("cpu")
    if hasattr(module, "to"):
        module = module.to(device)
    if hasattr(module, "eval"):
        module.eval()
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)
    with _torch_thread_limit(intra_op_threads), torch.inference_mode():
        for _ in range(warmup):
            module(dummy)
        times: list[float] = []
        for _ in range(runs):
            start = time.perf_counter()
            module(dummy)
            times.append((time.perf_counter() - start) * 1000.0)
    return latency_stats(times, batch_size=batch_size)


def pytorch_file_metrics(
    model: Any,
    *,
    weights_path: str | Path | None,
    image_size: int,
    batch_size: int,
    benchmark: bool = True,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, Any]:
    """Size (+ optional CPU eager latency stats) metrics for a checkpoint.

    Args:
        model: Loaded classifier, YOLO wrapper, or ``nn.Module``.
        weights_path: Checkpoint file used for ``size_mb``.
        image_size: Spatial size of the dummy input.
        batch_size: Batch size for the timed forward pass.
        benchmark: When false, record size only.
        warmup: Untimed warmup iterations.
        runs: Timed iterations.
        intra_op_threads: Torch thread count (``0`` = runtime default).

    Returns:
        Metrics mapping with ``size_mb`` and optional CPU latency stats.
    """
    size_mb = 0.0
    if weights_path is not None:
        path = Path(weights_path)
        if path.is_file():
            size_mb = file_size_mb(path)
    metrics: dict[str, Any] = {"size_mb": size_mb, "batch_size": int(batch_size)}
    if not benchmark:
        return metrics
    try:
        cpu_stats = benchmark_pytorch(
            model,
            image_size=image_size,
            batch_size=batch_size,
            warmup=warmup,
            runs=runs,
            intra_op_threads=intra_op_threads,
        )
        _store_latency_stats(metrics, device="cpu", stats=cpu_stats)
    except Exception as exc:  # noqa: BLE001 — keep export successful
        metrics["latency_error"] = f"cpu: {exc}"
    return metrics


def _attach_batch_metrics(
    primary: dict[str, Any],
    *,
    batch_sizes: Sequence[int],
    measure: Callable[[int], dict[str, Any]],
) -> dict[str, Any]:
    """Keep the first batch at the top level and nest a sweep under ``batches``."""
    sizes = [int(size) for size in batch_sizes] or [1]
    metrics = dict(primary)
    metrics["batch_size"] = sizes[0]
    if len(sizes) == 1:
        return metrics
    batches: dict[str, Any] = {str(sizes[0]): dict(primary)}
    batches[str(sizes[0])]["batch_size"] = sizes[0]
    for size in sizes[1:]:
        entry = dict(measure(size))
        entry["batch_size"] = size
        batches[str(size)] = entry
    metrics["batches"] = batches
    return metrics


def sweep_onnx_file_metrics(
    path: Path,
    *,
    image_size: int,
    batch_sizes: Sequence[int],
    benchmark: bool = True,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
    measure: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run :func:`onnx_file_metrics` for each requested batch size.

    Args:
        path: Exported ONNX graph.
        image_size: Spatial size used when an input dim is dynamic.
        batch_sizes: Batch sizes to time; the first is the primary result.
        benchmark: When false, record size only.
        warmup: Untimed warmup iterations.
        runs: Timed iterations.
        intra_op_threads: ORT intra-op thread count (``0`` = physical cores).
        measure: Optional metrics function with the ``onnx_file_metrics``
            signature. Defaults to :func:`onnx_file_metrics`.

    Returns:
        Primary-batch metrics, plus a ``batches`` map when sweeping.
    """
    metric_fn = measure or onnx_file_metrics
    sizes = [int(size) for size in batch_sizes] or [1]

    def _measure(batch_size: int) -> dict[str, Any]:
        return metric_fn(
            path,
            image_size=image_size,
            batch_size=batch_size,
            benchmark=benchmark,
            warmup=warmup,
            runs=runs,
            intra_op_threads=intra_op_threads,
        )

    return _attach_batch_metrics(
        _measure(sizes[0]),
        batch_sizes=sizes,
        measure=_measure,
    )


def sweep_pytorch_file_metrics(
    model: Any,
    *,
    weights_path: str | Path | None,
    image_size: int,
    batch_sizes: Sequence[int],
    benchmark: bool = True,
    warmup: int = _DEFAULT_WARMUP,
    runs: int = _DEFAULT_RUNS,
    intra_op_threads: int = _DEFAULT_INTRA_OP_THREADS,
) -> dict[str, Any]:
    """Run :func:`pytorch_file_metrics` for each requested batch size.

    Args:
        model: Loaded classifier, YOLO wrapper, or ``nn.Module``.
        weights_path: Checkpoint file used for ``size_mb``.
        image_size: Spatial size of the dummy input.
        batch_sizes: Batch sizes to time; the first is the primary result.
        benchmark: When false, record size only.
        warmup: Untimed warmup iterations.
        runs: Timed iterations.
        intra_op_threads: Torch thread count (``0`` = runtime default).

    Returns:
        Primary-batch metrics, plus a ``batches`` map when sweeping.
    """
    sizes = [int(size) for size in batch_sizes] or [1]

    def _measure(batch_size: int) -> dict[str, Any]:
        return pytorch_file_metrics(
            model,
            weights_path=weights_path,
            image_size=image_size,
            batch_size=batch_size,
            benchmark=benchmark,
            warmup=warmup,
            runs=runs,
            intra_op_threads=intra_op_threads,
        )

    return _attach_batch_metrics(
        _measure(sizes[0]),
        batch_sizes=sizes,
        measure=_measure,
    )


def engine_file_metrics(
    path: Path,
    *,
    benchmark: bool = True,
    runs: int = _DEFAULT_RUNS,
    warmup_ms: int = 200,
    trtexec_path: str | None = None,
    image_size: int | None = None,
) -> dict[str, Any]:
    """Size (+ optional TensorRT GPU latency) metrics for an engine file."""
    metrics: dict[str, Any] = {"size_mb": file_size_mb(path)}
    if not benchmark:
        return metrics
    try:
        metrics["latency_ms_gpu"] = benchmark_engine(
            path,
            runs=runs,
            warmup_ms=warmup_ms,
            trtexec_path=trtexec_path,
            image_size=image_size,
        )
    except Exception as exc:  # noqa: BLE001 — keep export successful
        metrics["latency_error"] = str(exc)
    return metrics


def _cpu_p50_ms(entry: dict[str, Any]) -> float | None:
    stats = entry.get("latency_cpu")
    if isinstance(stats, dict) and stats.get("p50") is not None:
        return float(stats["p50"])
    if "latency_ms_cpu" in entry:
        return float(entry["latency_ms_cpu"])
    return None


def format_benchmark_report(metrics: dict[str, Any]) -> str:
    """Pretty-print per-file size / latency metrics for the terminal."""
    files = metrics.get("files") or {}
    if not files:
        return "Benchmark results: (no artifacts)"

    lines = ["Benchmark results:"]
    for name, entry in files.items():
        batches = (
            entry.get("batches") if isinstance(entry.get("batches"), dict) else None
        )
        if batches:
            for batch_key, batch_entry in batches.items():
                if not isinstance(batch_entry, dict):
                    continue
                label = f"{name} batch={batch_key}"
                lines.append(
                    "  " + label + ": " + ", ".join(_format_metric_parts(batch_entry))
                )
            continue
        parts = _format_metric_parts(entry)
        batch_size = entry.get("batch_size")
        label = f"{name} batch={batch_size}" if batch_size is not None else name
        lines.append(f"  {label}: " + ", ".join(parts))
    return "\n".join(lines)


def _format_metric_parts(entry: dict[str, Any]) -> list[str]:
    """Format size / latency fragments for one benchmark metrics entry."""
    parts = [f"size={float(entry.get('size_mb', 0.0)):.3f} MB"]
    cpu_p50 = _cpu_p50_ms(entry)
    raw_stats = entry.get("latency_cpu")
    stats = raw_stats if isinstance(raw_stats, dict) else {}
    if cpu_p50 is not None:
        parts.append(f"cpu={cpu_p50:.3f} ms")
        if stats.get("p90") is not None:
            parts.append(f"p90={float(stats['p90']):.3f} ms")
        if stats.get("throughput_ips") is not None:
            parts.append(f"{float(stats['throughput_ips']):.2f} img/s")
    gpu_stats = (
        entry.get("latency_gpu") if isinstance(entry.get("latency_gpu"), dict) else {}
    )
    if "latency_ms_gpu" in entry:
        parts.append(f"gpu={float(entry['latency_ms_gpu']):.3f} ms")
    elif gpu_stats.get("p50") is not None:
        parts.append(f"gpu={float(gpu_stats['p50']):.3f} ms")
    skipped = entry.get("skipped") if isinstance(entry.get("skipped"), dict) else {}
    if skipped.get("gpu") and "latency_ms_gpu" not in entry:
        parts.append("gpu=n/a")
    if "latency_error" in entry and (cpu_p50 is None and "latency_ms_gpu" not in entry):
        parts.append(f"latency skipped ({entry['latency_error']})")
    elif "latency_error" in entry and "latency_ms_gpu" not in entry:
        # CPU succeeded but GPU failed — only note GPU skip briefly.
        parts.append("gpu=n/a")
    return parts
