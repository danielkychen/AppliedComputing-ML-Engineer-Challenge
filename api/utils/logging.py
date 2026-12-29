"""Structured JSON logging and request-id context for the API.

The Celery worker and prediction logging read the active request id via
:func:`get_request_id` rather than parsing headers again. Access-log extras
that routes set on ``request.state`` (model, version, format, cache hit,
user tier) are merged into the JSON line when present.

Never put image bytes or API keys into log records or extras.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final

REQUEST_ID_HEADER: Final[str] = "X-Request-ID"
ACCESS_LOGGER_NAME: Final[str] = "api.access"
# Matches ``predictions.request_id`` / ``predictions.correlation_id`` VARCHAR(128).
MAX_REQUEST_ID_LENGTH: Final[int] = 128

# Shared with the batch worker and prediction writers; default None outside a request.
request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

# Keys that must never appear in structured log payloads.
_REDACTED_EXTRA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "x_api_key",
        "authorization",
        "password",
        "token",
        "secret",
        "image",
        "image_bytes",
        "raw_image",
        "content",
        "body",
        "file",
        "files",
    }
)

# Optional fields the access middleware includes when routes set them.
ACCESS_LOG_FIELD_NAMES: Final[tuple[str, ...]] = (
    "model",
    "version",
    "format",
    "degraded",
    "cache_hit",
    "user_tier",
)


def get_request_id() -> str | None:
    """Return the request id for the current context, if any."""
    return request_id_ctx.get()


def normalize_incoming_request_id(raw: str | None) -> str | None:
    """Return a usable incoming request id, or ``None`` when it should be replaced.

    Empty values and ids longer than :data:`MAX_REQUEST_ID_LENGTH` are treated as
    missing so the middleware can generate a UUID that fits the catalog columns.

    Args:
        raw: Header value from ``X-Request-ID``, if any.

    Returns:
        Stripped id when it is non-empty and within the length limit.
    """
    value = (raw or "").strip()
    if not value or len(value) > MAX_REQUEST_ID_LENGTH:
        return None
    return value


class RequestIdFilter(logging.Filter):
    """Attach the active request id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Set ``record.request_id`` from the context variable.

        Args:
            record: Log record being emitted.

        Returns:
            Always ``True`` so the record continues through the chain.
        """
        record.request_id = getattr(record, "request_id", None) or get_request_id()
        return True


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects on stdout."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` to a JSON string.

        Args:
            record: Log record to format.

        Returns:
            One JSON object per line, suitable for log aggregators.
        """
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id(),
        }

        # Only known structured fields — never dump headers, bodies, or secrets.
        for name in (
            "method",
            "path",
            "status",
            "latency_ms",
            *ACCESS_LOG_FIELD_NAMES,
        ):
            if name in _REDACTED_EXTRA_KEYS:
                continue
            if hasattr(record, name):
                value = getattr(record, name)
                if value is not None:
                    payload[name] = value

        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, separators=(",", ":"))


class _CurrentStdoutHandler(logging.StreamHandler):
    """``StreamHandler`` that always writes to the live ``sys.stdout``.

    Pytest (and some containers) replace ``sys.stdout`` after handlers are
    installed. Binding the stream once would keep writing to a closed or
    stale capture object; re-resolve on every emit instead.
    """

    def __init__(self) -> None:
        """Create a handler that targets the current stdout."""
        super().__init__(stream=sys.stdout)

    def emit(self, record: logging.LogRecord) -> None:
        """Write ``record`` to the current ``sys.stdout``.

        Args:
            record: Log record to emit.
        """
        self.stream = sys.stdout
        super().emit(record)


# Uvicorn installs its own non-propagating handlers under ``uvicorn api.main:app``.
# Route those loggers through the root JSON handler so every line carries
# ``request_id`` when a request context is active.
_UVICORN_LOGGER_NAMES: Final[tuple[str, ...]] = (
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
)


def setup_logging(*, level: int = logging.INFO) -> None:
    """Configure process-wide JSON logging to stdout.

    Idempotent for the root logger: replaces existing handlers with one
    JSON stream handler and a request-id filter. Safe to call from the
    FastAPI lifespan (after migrations) and again in tests.

    Also clears Uvicorn's default handlers so ``uvicorn.access`` /
    ``uvicorn.error`` propagate through the same JSON formatter.

    Args:
        level: Root logger level (default ``INFO``).
    """
    root = logging.getLogger()
    root.disabled = False
    root.handlers.clear()
    handler = _CurrentStdoutHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    root.addHandler(handler)
    root.setLevel(level)

    # Ensure the access logger propagates through the root JSON handler.
    # Alembic's ``fileConfig`` can leave existing loggers disabled; clear that.
    access = logging.getLogger(ACCESS_LOGGER_NAME)
    access.disabled = False
    access.handlers.clear()
    access.setLevel(level)
    access.propagate = True

    # Do not call setLevel here: preserve uvicorn ``--log-level`` (and any
    # prior logger-specific level). NOTSET loggers inherit the root level.
    for name in _UVICORN_LOGGER_NAMES:
        logger = logging.getLogger(name)
        logger.disabled = False
        logger.handlers.clear()
        logger.propagate = True
