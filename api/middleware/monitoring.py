"""Prometheus metrics middleware, registry helpers and scrape endpoint.

Defines the HTTP request series plus the inference, fallback, cache,
rate-limit, batch-queue and dependency series. Other modules record them
through the helpers below.

When ``PROMETHEUS_MULTIPROC_DIR`` is set (several Uvicorn workers), the
scrape handler merges per-process metric files via
``MultiProcessCollector``. Call :func:`mark_worker_dead` on shutdown so
dead worker files are dropped from the merge.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Coroutine, Iterable
from typing import TYPE_CHECKING, Any

import redis
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.models.examples import METRICS_TEXT

if TYPE_CHECKING:
    # Services import this module, so a runtime import would be circular.
    from api.services.batch_service import BatchJobStore
    from api.services.health_service import DependencyProbe

# Longest a scrape waits for the queue depth; Prometheus gives up after 10 s.
QUEUE_DEPTH_TIMEOUT_SECONDS = 1.0

# Paths that must stay open for probes/scrapers and should not inflate traffic.
_SKIP_PATHS = frozenset({"/api/v1/metrics", "/metrics"})

# HTTP traffic (middleware).
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by the API.",
    labelnames=("method", "route", "status"),
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds.",
    labelnames=("method", "route", "status"),
)

# Inference latency: model / version / export format.
INFERENCE_DURATION_SECONDS = Histogram(
    "inference_duration_seconds",
    "Model inference latency in seconds.",
    labelnames=("model", "version", "format"),
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    ),
)

# Fallback when a preferred format fails.
FALLBACK_TOTAL = Counter(
    "model_fallback_total",
    "Count of inference fallbacks to an alternate format.",
    labelnames=("model", "version", "from_format", "to_format"),
)

# Circuit breaker per model version and format: 1 while open or
# half-open, 0 once a run succeeds. livemax so any worker's open breaker shows.
MODEL_BREAKER_OPEN = Gauge(
    "model_breaker_open",
    "Whether the circuit breaker for a model version and format is open.",
    labelnames=("model", "version", "format"),
    multiprocess_mode="livemax",
)

# Model version with no format serving in this worker: 1 when every
# format the version can use has an open breaker or failed to load. Decided
# per worker, then merged with livemax: 1 if any live worker cannot serve it.
MODEL_VERSION_UNAVAILABLE = Gauge(
    "model_version_unavailable",
    "Whether a model version has no format that can serve in a worker.",
    labelnames=("model", "version"),
    multiprocess_mode="livemax",
)

# Best-effort prediction log writes that failed: inference still answered.
PREDICTION_LOG_FAILURES_TOTAL = Counter(
    "prediction_log_failures_total",
    "Inference results that could not be written to the predictions table.",
    labelnames=("model",),
)

# Result / metadata cache.
CACHE_REQUESTS_TOTAL = Counter(
    "cache_requests_total",
    "Cache lookups by cache and outcome.",
    labelnames=("cache", "result"),  # cache: result | models; result: hit | miss
)

# Tiered rate limiting.
RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "rate_limit_rejections_total",
    "Requests rejected by the tiered rate limiter.",
    labelnames=("tier",),
)

# Batch job queue depth, read from Redis on every scrape. Every API
# process reads the same count, so the multiprocess merge keeps the latest
# value instead of a sum. NaN means the depth is unknown (Redis is down).
BATCH_QUEUE_DEPTH = Gauge(
    "batch_queue_depth",
    "Depth of the batch job queue.",
    labelnames=("queue",),
    multiprocess_mode="livemostrecent",
)

# Whether this API instance can reach a dependency, checked on every scrape.
# Only the process that answers the scrape checks, so the multiprocess merge
# keeps the latest value. A disabled dependency has no series.
DEPENDENCY_UP = Gauge(
    "dependency_up",
    "Whether the API can reach a dependency (1) or not (0).",
    labelnames=("dependency",),  # database | redis, as in /health
    multiprocess_mode="livemostrecent",
)


def observe_inference_duration(
    *,
    model: str,
    version: str,
    format: str,
    duration_seconds: float,
) -> None:
    """Record one inference latency sample.

    Args:
        model: Serving model family name.
        version: Bundle / registry version string.
        format: Export format label (for example ``onnx`` or ``onnx_int8``).
        duration_seconds: Wall time spent in inference.
    """
    INFERENCE_DURATION_SECONDS.labels(
        model=model,
        version=version,
        format=format,
    ).observe(duration_seconds)


def inc_fallback(
    *,
    model: str,
    version: str,
    from_format: str,
    to_format: str,
) -> None:
    """Increment the fallback counter when a format fails over.

    Args:
        model: Serving model family name.
        version: Bundle / registry version string.
        from_format: Format that failed.
        to_format: Format used after fallback.
    """
    FALLBACK_TOTAL.labels(
        model=model,
        version=version,
        from_format=from_format,
        to_format=to_format,
    ).inc()


def set_breaker_open(*, model: str, version: str, format: str, is_open: bool) -> None:
    """Publish one circuit breaker's state.

    Args:
        model: Serving model family name.
        version: Bundle / registry version string.
        format: Model format the breaker guards (``fp32`` or ``int8``).
        is_open: ``True`` while the breaker is open or half-open.
    """
    MODEL_BREAKER_OPEN.labels(model=model, version=version, format=format).set(
        1 if is_open else 0
    )


def set_model_version_unavailable(
    *, model: str, version: str, unavailable: bool
) -> None:
    """Publish whether a model version can serve in this worker.

    Args:
        model: Serving model family name.
        version: Bundle / registry version string.
        unavailable: ``True`` when no format of the version can serve.
    """
    MODEL_VERSION_UNAVAILABLE.labels(model=model, version=version).set(
        1 if unavailable else 0
    )


def inc_prediction_log_failure(*, model: str) -> None:
    """Count a prediction log write that failed while inference succeeded.

    Args:
        model: Serving model family name.
    """
    PREDICTION_LOG_FAILURES_TOTAL.labels(model=model).inc()


def init_prediction_log_failures(models: Iterable[str]) -> None:
    """Export the failure counter at 0 for each model.

    Prometheus only sees an increase between two samples, so without a
    starting 0 it would miss a model's first failure.

    Args:
        models: Names of the loaded models.
    """
    for model in models:
        PREDICTION_LOG_FAILURES_TOTAL.labels(model=model)


def record_cache_hit(*, cache: str = "result") -> None:
    """Record a cache hit for the result or metadata cache.

    Args:
        cache: ``result`` for inference results, ``models`` for the
            ``GET /api/v1/models`` list.
    """
    CACHE_REQUESTS_TOTAL.labels(cache=cache, result="hit").inc()


def record_cache_miss(*, cache: str = "result") -> None:
    """Record a cache miss for the result or metadata cache.

    Args:
        cache: ``result`` for inference results, ``models`` for the
            ``GET /api/v1/models`` list.
    """
    CACHE_REQUESTS_TOTAL.labels(cache=cache, result="miss").inc()


def inc_rate_limit_rejection(*, tier: str) -> None:
    """Increment when a request is rejected for exceeding its tier.

    Args:
        tier: API key tier (for example ``free``, ``pro``, ``internal``).
    """
    RATE_LIMIT_REJECTIONS_TOTAL.labels(tier=tier).inc()


def set_batch_queue_depth(*, depth: int | float, queue: str = "default") -> None:
    """Set the observed batch queue depth.

    Args:
        depth: Current queue length, or NaN when it is unknown.
        queue: Queue name when more than one queue is used.
    """
    BATCH_QUEUE_DEPTH.labels(queue=queue).set(depth)


def set_dependency_up(*, dependency: str, up: bool) -> None:
    """Publish whether this API instance can reach a dependency.

    Args:
        dependency: ``database`` or ``redis``.
        up: ``True`` when the dependency answered.
    """
    DEPENDENCY_UP.labels(dependency=dependency).set(1 if up else 0)


def mark_worker_dead() -> None:
    """Drop this process from the multiprocess scrape merge on shutdown."""
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not multiproc_dir:
        return
    multiprocess.mark_process_dead(os.getpid(), path=multiproc_dir)


def render_metrics() -> tuple[bytes, str]:
    """Render the current registry as Prometheus text.

    Returns:
        ``(body, content_type)`` suitable for an HTTP response. Uses
        multiprocess aggregation when ``PROMETHEUS_MULTIPROC_DIR`` is set.
    """
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=multiproc_dir)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST


async def _refresh_batch_queue_depth(store: BatchJobStore) -> None:
    """Set ``batch_queue_depth`` from Redis, or to NaN if Redis fails.

    A stale count would mislead the backlog alert, and prometheus_client
    cannot remove a sample in multiprocess mode. NaN shows as a gap and never
    satisfies an alert threshold. The Redis client is synchronous, so it runs
    in a worker thread, outside the pool that serves inference requests.
    """
    try:
        depth: float = await asyncio.wait_for(
            asyncio.to_thread(store.queue_depth), timeout=QUEUE_DEPTH_TIMEOUT_SECONDS
        )
    except (redis.RedisError, TimeoutError):
        depth = math.nan
    set_batch_queue_depth(depth=depth)


async def metrics_endpoint(request: Request) -> Response:
    """Serve Prometheus scrape output at ``GET /api/v1/metrics``.

    Needs no API key. The gateway answers 403 on this path, so only services
    inside the Compose network (Prometheus) can scrape it.
    """
    store: BatchJobStore | None = getattr(request.app.state, "batch_store", None)
    probe: DependencyProbe | None = getattr(request.app.state, "dependency_probe", None)
    refreshes: list[Coroutine[Any, Any, None]] = []
    if store is not None:
        refreshes.append(_refresh_batch_queue_depth(store))
    if probe is not None:
        refreshes.append(probe.refresh())
    # All at once, each with its own timeout, so an outage delays the scrape by
    # about a second at most.
    await asyncio.gather(*refreshes)
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


def _route_label(scope: Scope) -> str:
    """Return a low-cardinality route template for the matched request.

    FastAPI ``include_router`` keeps ``route.path`` without the mount prefix
    (for example ``/classify`` instead of ``/api/v1/classify``). Recover the
    prefix from the request path, then use the route template so path
    parameters become ``{name}`` placeholders instead of raw IDs.
    """
    route = scope.get("route")
    if route is None:
        return "unmatched"
    path = scope.get("path")
    if not isinstance(path, str) or not path:
        return "unmatched"
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    if not isinstance(template, str) or not template:
        return path

    path_parts = [part for part in path.split("/") if part]
    template_parts = [part for part in template.split("/") if part]
    if len(template_parts) > len(path_parts):
        return path
    prefix = path_parts[: len(path_parts) - len(template_parts)]
    tail = path_parts[len(prefix) :]
    for request_part, template_part in zip(tail, template_parts, strict=True):
        if template_part.startswith("{") and template_part.endswith("}"):
            continue
        if request_part != template_part:
            return path
    label_parts = prefix + template_parts
    label = "/" + "/".join(label_parts) if label_parts else "/"
    if path.endswith("/") and label != "/":
        return label + "/"
    return label


class PrometheusMiddleware:
    """ASGI middleware that records HTTP request count and latency."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app`` with request metrics collection.

        Args:
            app: Next ASGI application in the stack.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Measure one HTTP request and forward all other ASGI message types."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path in _SKIP_PATHS:
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        status_code = 500
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - started
            route = _route_label(scope)
            status = str(status_code)
            HTTP_REQUESTS_TOTAL.labels(
                method=method,
                route=route,
                status=status,
            ).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=method,
                route=route,
                status=status,
            ).observe(elapsed)


def attach_metrics(app: Any, *, path: str = "/api/v1/metrics") -> None:
    """Register middleware and the scrape route on ``app``.

    Keeps ``api.main`` to a one-liner so parallel G-series PRs only touch a
    small registration block.

    Args:
        app: FastAPI application instance.
        path: Scrape path (default ``/api/v1/metrics``).
    """
    app.add_middleware(PrometheusMiddleware)
    app.add_api_route(
        path,
        metrics_endpoint,
        methods=["GET"],
        include_in_schema=True,
        tags=["monitoring"],
        name="metrics",
        # No media type on the class: the 200 declares text/plain below, and
        # the app-wide JSON 500 keeps application/json.
        response_class=Response,
        responses={
            200: {
                "description": "Prometheus text exposition format",
                "content": {
                    "text/plain": {
                        "schema": {"type": "string"},
                        "example": METRICS_TEXT,
                    }
                },
            },
            403: {
                "description": (
                    "Sent by the gateway: the path is blocked from outside; "
                    "Prometheus scrapes ml-api directly inside the Compose network"
                )
            },
        },
    )


# Explicit re-export list for ``from api.middleware.monitoring import *`` users.
__all__ = [
    "BATCH_QUEUE_DEPTH",
    "CACHE_REQUESTS_TOTAL",
    "DEPENDENCY_UP",
    "FALLBACK_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "INFERENCE_DURATION_SECONDS",
    "MODEL_BREAKER_OPEN",
    "MODEL_VERSION_UNAVAILABLE",
    "PREDICTION_LOG_FAILURES_TOTAL",
    "PrometheusMiddleware",
    "RATE_LIMIT_REJECTIONS_TOTAL",
    "attach_metrics",
    "inc_fallback",
    "inc_prediction_log_failure",
    "inc_rate_limit_rejection",
    "init_prediction_log_failures",
    "mark_worker_dead",
    "metrics_endpoint",
    "observe_inference_duration",
    "record_cache_hit",
    "record_cache_miss",
    "render_metrics",
    "set_batch_queue_depth",
    "set_breaker_open",
    "set_dependency_up",
    "set_model_version_unavailable",
]
