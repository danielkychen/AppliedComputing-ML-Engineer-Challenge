"""Request-id and access-log ASGI middleware.

Uses a pure ASGI wrapper (not ``BaseHTTPMiddleware``) so the request-id
:class:`~contextvars.ContextVar` stays visible to route handlers and later
Celery enqueue code on the same task.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import MutableMapping
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.exceptions import error_body
from api.utils.logging import (
    ACCESS_LOG_FIELD_NAMES,
    ACCESS_LOGGER_NAME,
    REQUEST_ID_HEADER,
    normalize_incoming_request_id,
    request_id_ctx,
)

_access_logger = logging.getLogger(ACCESS_LOGGER_NAME)


def _read_state_mapping(scope: Scope) -> MutableMapping[str, Any]:
    """Return a mutable mapping for ``scope['state']`` when present."""
    state = scope.get("state")
    if state is None:
        return {}
    if isinstance(state, MutableMapping):
        return state
    inner = getattr(state, "_state", None)
    if isinstance(inner, MutableMapping):
        return inner
    return {}


def _access_log_fields(scope: Scope) -> dict[str, Any]:
    """Collect optional access-log fields set on request state by later PRs."""
    state = _read_state_mapping(scope)
    fields: dict[str, Any] = {}
    bundled = state.get("access_log")
    if isinstance(bundled, dict):
        for name in ACCESS_LOG_FIELD_NAMES:
            if name in bundled:
                fields[name] = bundled[name]
    for name in ACCESS_LOG_FIELD_NAMES:
        if name in fields:
            continue
        if name in state:
            fields[name] = state[name]
    return fields


class RequestLoggingMiddleware:
    """Assign a correlation id, echo it on the response, and emit one access log.

    Reads ``X-Request-ID`` when present; otherwise generates a UUID4. Stores the
    id in :data:`api.utils.logging.request_id_ctx` for the duration of the
    request. Logs method, path, status, latency, and optional model metadata
    without headers, bodies, image bytes, or API keys.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app`` with request-id and access logging.

        Args:
            app: Next ASGI application in the stack.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI message cycle.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        incoming = normalize_incoming_request_id(headers.get(REQUEST_ID_HEADER))
        request_id = incoming or str(uuid.uuid4())
        token = request_id_ctx.set(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                response_headers = MutableHeaders(scope=message)
                response_headers[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # Starlette's ServerErrorMiddleware sits outside this stack and
            # would send a 500 through the original ``send``, dropping the
            # correlation header. Emit the canonical JSON 500 here while the
            # id is still set (this also runs before G7's Exception handler).
            logging.getLogger("api").exception("unhandled request error")
            if response_started:
                raise
            body = json.dumps(
                error_body(
                    code="internal_error",
                    message="An unexpected error occurred",
                    request_id=request_id,
                )
            ).encode("utf-8")
            await send_with_request_id(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (
                            b"content-length",
                            str(len(body)).encode("ascii"),
                        ),
                    ],
                }
            )
            await send_with_request_id(
                {
                    "type": "http.response.body",
                    "body": body,
                }
            )
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            _emit_access_log(
                scope,
                request_id=request_id,
                status_code=status_code,
                latency_ms=latency_ms,
            )
            request_id_ctx.reset(token)


def _emit_access_log(
    scope: Scope,
    *,
    request_id: str,
    status_code: int,
    latency_ms: float,
) -> None:
    """Write one structured access log line for the completed request."""
    extras: dict[str, Any] = {
        "request_id": request_id,
        "method": scope.get("method"),
        "path": scope.get("path"),
        "status": status_code,
        "latency_ms": latency_ms,
    }
    extras.update(_access_log_fields(scope))
    # Explicit extras only — never dump headers or bodies.
    _access_logger.info("request completed", extra=extras)
