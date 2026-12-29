"""Custom API exceptions and a single JSON error response shape.

Every error response uses::

    {"error": {"code": "...", "message": "...", "request_id": "..."}}

Handlers also rewrite FastAPI ``HTTPException`` and request validation errors
into this shape so existing ``raise HTTPException(...)`` sites keep working.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"

# Map common HTTP statuses to stable machine-readable codes for HTTPException.
_STATUS_TO_CODE: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: "bad_request",
    status.HTTP_401_UNAUTHORIZED: "unauthorized",
    status.HTTP_403_FORBIDDEN: "forbidden",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_405_METHOD_NOT_ALLOWED: "method_not_allowed",
    status.HTTP_408_REQUEST_TIMEOUT: "request_timeout",
    status.HTTP_409_CONFLICT: "conflict",
    status.HTTP_413_CONTENT_TOO_LARGE: "payload_too_large",
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: "unsupported_media_type",
    status.HTTP_422_UNPROCESSABLE_CONTENT: "validation_error",
    status.HTTP_429_TOO_MANY_REQUESTS: "rate_limited",
    status.HTTP_500_INTERNAL_SERVER_ERROR: "internal_error",
    status.HTTP_501_NOT_IMPLEMENTED: "not_implemented",
    status.HTTP_502_BAD_GATEWAY: "bad_gateway",
    status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
    status.HTTP_504_GATEWAY_TIMEOUT: "gateway_timeout",
}


class APIError(Exception):
    """Base class for typed API failures with a stable error code."""

    code: str = "api_error"
    status_code: int = status.HTTP_400_BAD_REQUEST

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Create an API error.

        Args:
            message: User-facing explanation of the failure.
            code: Machine-readable code; defaults to the class ``code``.
            status_code: HTTP status; defaults to the class ``status_code``.
            headers: Extra response headers, for example ``Retry-After``.
        """
        super().__init__(message)
        self.message = message
        self.headers = dict(headers) if headers else None
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class ModelNotFound(APIError):
    """Raised when a requested model id, name or alias does not exist."""

    code = "model_not_found"
    status_code = status.HTTP_404_NOT_FOUND


class InvalidImage(APIError):
    """Raised when an uploaded image fails validation or decoding."""

    code = "invalid_image"
    status_code = status.HTTP_400_BAD_REQUEST


class InvalidRequest(APIError):
    """Raised when an inference request is ambiguous or otherwise invalid."""

    code = "validation_error"
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT


class Forbidden(APIError):
    """Raised when a valid API key lacks the role a route needs."""

    code = "forbidden"
    status_code = status.HTTP_403_FORBIDDEN


class RateLimited(APIError):
    """Raised when a client exceeds its allowed request rate."""

    code = "rate_limited"
    status_code = status.HTTP_429_TOO_MANY_REQUESTS


class ModelUnavailable(APIError):
    """Raised when a model exists but cannot serve right now."""

    code = "model_unavailable"
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class JobNotFound(APIError):
    """Raised when a batch job id is unknown or its results have expired."""

    code = "job_not_found"
    status_code = status.HTTP_404_NOT_FOUND


class BatchUnavailable(APIError):
    """Raised when the batch job store or queue (Redis, Celery) is unreachable."""

    code = "batch_unavailable"
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class ErrorDetail(BaseModel):
    """The ``error`` object inside every error response."""

    code: str = Field(description="Stable machine-readable error code")
    message: str = Field(description="User-facing explanation, no stack trace")
    request_id: str | None = Field(
        description="Correlation id, also sent in the X-Request-ID header"
    )


class ErrorResponse(BaseModel):
    """Body of every error response: ``{"error": {...}}``."""

    error: ErrorDetail


def error_body(
    *,
    code: str,
    message: str,
    request_id: str | None,
) -> dict[str, Any]:
    """Build the canonical error JSON envelope.

    Args:
        code: Stable machine-readable error code.
        message: User-facing message (no stack traces).
        request_id: Correlation id from the logging context or ``X-Request-ID``.

    Returns:
        Body shaped as ``{"error": {"code", "message", "request_id"}}``,
        the JSON form of :class:`ErrorResponse`.
    """
    detail = ErrorDetail(code=code, message=message, request_id=request_id)
    return ErrorResponse(error=detail).model_dump()


def resolve_request_id(request: Request) -> str | None:
    """Return the correlation id from the logging context, else the request header.

    Prefers :func:`api.utils.logging.get_request_id` when a request is in
    flight; otherwise falls back to the ``X-Request-ID`` header.

    Args:
        request: Current ASGI request.

    Returns:
        Correlation id string, or ``None`` when neither source has one.
    """
    from api.utils.logging import get_request_id

    value = get_request_id()
    if value:
        return str(value)

    header = request.headers.get(REQUEST_ID_HEADER)
    if header is None:
        return None
    stripped = header.strip()
    return stripped or None


def detail_to_message(detail: Any) -> str:
    """Flatten an ``HTTPException.detail`` value into a string message.

    Args:
        detail: FastAPI/Starlette detail (str, dict, list, or other).

    Returns:
        User-facing message string. Dict/list details are JSON-encoded so
        structured payloads (for example health degradation) stay readable.
    """
    if detail is None:
        return "An error occurred"
    if isinstance(detail, str):
        return detail
    if isinstance(detail, (dict, list)):
        return json.dumps(detail, default=str)
    return str(detail)


def status_to_code(status_code: int) -> str:
    """Map an HTTP status to a stable error code.

    Args:
        status_code: HTTP response status.

    Returns:
        Known code from the status table, or ``http_error`` when unmapped.
    """
    return _STATUS_TO_CODE.get(status_code, "http_error")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers that emit the canonical error envelope.

    Args:
        app: FastAPI application to register handlers on.
    """

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        """Convert typed ``APIError`` subclasses to the canonical body."""
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(
                code=exc.code,
                message=exc.message,
                request_id=resolve_request_id(request),
            ),
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        """Rewrite Starlette/FastAPI ``HTTPException`` to the canonical body."""
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(
                code=status_to_code(exc.status_code),
                message=detail_to_message(exc.detail),
                request_id=resolve_request_id(request),
            ),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Rewrite request validation failures to the canonical body."""
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=error_body(
                code="validation_error",
                message=detail_to_message(exc.errors()),
                request_id=resolve_request_id(request),
            ),
        )

    # Kept for apps that register these handlers without
    # RequestLoggingMiddleware (unit tests). On the production app the
    # middleware catches unhandled errors first and emits this same body.
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """Return a 500 without a stack trace; log the full traceback."""
        request_id = resolve_request_id(request)
        logger.exception(
            "Unhandled API error (request_id=%s)",
            request_id,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=error_body(
                code="internal_error",
                message="An unexpected error occurred",
                request_id=request_id,
            ),
        )
