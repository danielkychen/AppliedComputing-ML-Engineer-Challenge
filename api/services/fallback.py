"""Run ONNX sessions with the INT8 → FP32 fallback and circuit breakers (G5).

Each model version tries the formats of :meth:`LoadedBundle.fallback_chain`
in order: its default format, then FP32 if the default is INT8. A format is
skipped when its graph failed to load or its circuit breaker is open. A run
served by a format other than the default is *degraded*. When no format is
left, :class:`~api.exceptions.ModelUnavailable` carries ``Retry-After``.

Fallback stays within one version: a request that names a version is never
answered by another.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from api.exceptions import ModelUnavailable
from api.middleware.monitoring import (
    inc_fallback,
    observe_inference_duration,
    set_breaker_open,
    set_model_version_unavailable,
)
from api.services.model_service import BundleSession, LoadedBundle, ModelFormat

logger = logging.getLogger(__name__)

ServingStatus = Literal["ok", "degraded", "unavailable"]


@dataclass(frozen=True)
class SessionRun:
    """Outputs of one successful ONNX Runtime run.

    Attributes:
        outputs: ``session.run`` outputs.
        session: The session that answered; its ``format`` is the format used.
        latency_ms: Run time in milliseconds.
        degraded: Whether a fallback format answered instead of the default.
    """

    outputs: list[Any]
    session: BundleSession
    latency_ms: float
    degraded: bool


@dataclass(frozen=True)
class BundleStatus:
    """Serving status of one model version, for health and access logs.

    Attributes:
        status: ``ok`` when the default format serves, ``degraded`` when a
            fallback format would serve, ``unavailable`` when none can.
        format: Format the next request would use, or ``None``.
        retry_after_seconds: Seconds until a breaker turns half-open, when
            the version is unavailable.
        reasons: Why formats in the fallback chain are skipped.
    """

    status: ServingStatus
    format: ModelFormat | None
    retry_after_seconds: int | None
    reasons: list[str]


def bundle_status(bundle: LoadedBundle) -> BundleStatus:
    """Return whether ``bundle`` serves its default format, a fallback, or nothing.

    Args:
        bundle: Loaded serving bundle.

    Returns:
        Status, the format the next request would use, and the reasons any
        format is skipped.
    """
    reasons: list[str] = []
    retry_after: list[int] = []
    for fmt in bundle.fallback_chain():
        if fmt not in bundle.sessions:
            error = bundle.load_errors.get(fmt, "not in bundle")
            reasons.append(f"{fmt} failed to load: {error}")
            continue
        breaker = bundle.breaker_for(fmt)
        if not breaker.available:
            seconds = breaker.retry_after_seconds()
            retry_after.append(seconds)
            if breaker.state == "open":
                reasons.append(f"{fmt} circuit breaker open for {seconds}s")
            else:
                reasons.append(f"{fmt} circuit breaker half-open, probe in flight")
            continue
        status: ServingStatus = "ok" if fmt == bundle.default_format else "degraded"
        return BundleStatus(
            status=status, format=fmt, retry_after_seconds=None, reasons=reasons
        )
    return BundleStatus(
        status="unavailable",
        format=None,
        retry_after_seconds=min(retry_after) if retry_after else None,
        reasons=reasons,
    )


def serving_format(bundle: LoadedBundle) -> ModelFormat:
    """Return the format the next request to ``bundle`` would use.

    Falls back to the default format when no format can serve, so access
    logs still name one.

    Args:
        bundle: Loaded serving bundle.

    Returns:
        The expected serving format.
    """
    return bundle_status(bundle).format or bundle.default_format


def run_with_fallback(bundle: LoadedBundle, tensor: np.ndarray) -> SessionRun:
    """Run ``tensor`` through the first format of ``bundle`` that can serve.

    A run that raises counts a failure on that format's breaker and moves on
    to the next format. Every successful run records the inference latency
    with the format used; a run by a fallback format also counts
    ``model_fallback_total``.

    Args:
        bundle: Loaded serving bundle.
        tensor: Preprocessed NCHW float32 input.

    Returns:
        The outputs, the session that produced them, latency and whether the
        result is degraded.

    Raises:
        ModelUnavailable: Every format failed to load, has an open breaker,
            or raised on this request. ``Retry-After`` gives the seconds until
            the first breaker turns half-open (1 when none is open).
    """
    for fmt in bundle.fallback_chain():
        session_wrap = bundle.sessions.get(fmt)
        if session_wrap is None:
            continue
        breaker = bundle.breaker_for(fmt)
        ticket = breaker.acquire()
        if ticket is None:
            continue
        started = time.perf_counter()
        try:
            outputs = session_wrap.session.run(None, {session_wrap.input_name: tensor})
        except Exception as exc:  # noqa: BLE001 — any ORT failure trips the breaker
            breaker.record_failure(ticket)
            _publish_breaker(bundle, fmt)
            logger.warning(
                "ONNX Runtime run failed for %s/%s %s (breaker %s): %s",
                bundle.name,
                bundle.version,
                fmt,
                breaker.state,
                exc,
            )
            continue
        latency_ms = (time.perf_counter() - started) * 1000.0
        breaker.record_success(ticket)
        _publish_breaker(bundle, fmt)
        publish_version_state(bundle)
        observe_inference_duration(
            model=bundle.name,
            version=bundle.version,
            format=fmt,
            duration_seconds=latency_ms / 1000.0,
        )
        degraded = fmt != bundle.default_format
        if degraded:
            inc_fallback(
                model=bundle.name,
                version=bundle.version,
                from_format=bundle.default_format,
                to_format=fmt,
            )
        return SessionRun(
            outputs=list(outputs),
            session=session_wrap,
            latency_ms=latency_ms,
            degraded=degraded,
        )

    status = publish_version_state(bundle)
    retry_after = status.retry_after_seconds or 1
    detail = "; ".join(status.reasons) or "every format failed on this request"
    raise ModelUnavailable(
        f"{bundle.name}/{bundle.version} cannot serve right now ({detail})",
        headers={"Retry-After": str(retry_after)},
    )


def publish_version_state(bundle: LoadedBundle) -> BundleStatus:
    """Set ``model_version_unavailable`` for ``bundle`` from this worker's breakers.

    Availability is decided here, inside the worker, because breakers are
    per process: merging per-format gauges across workers could show a
    version as down when each worker still has a format that serves.

    Args:
        bundle: Loaded serving bundle.

    Returns:
        The bundle's current status.
    """
    status = bundle_status(bundle)
    set_model_version_unavailable(
        model=bundle.name,
        version=bundle.version,
        unavailable=status.status == "unavailable",
    )
    return status


def _publish_breaker(bundle: LoadedBundle, fmt: ModelFormat) -> None:
    """Set ``model_breaker_open`` for one version and format."""
    set_breaker_open(
        model=bundle.name,
        version=bundle.version,
        format=fmt,
        is_open=bundle.breaker_for(fmt).state != "closed",
    )
