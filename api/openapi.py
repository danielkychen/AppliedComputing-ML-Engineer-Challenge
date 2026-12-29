"""OpenAPI metadata and shared response examples.

Routes document their responses with FastAPI's own ``responses=`` argument:

* :func:`json_example` and :func:`json_examples` attach success examples
  from :mod:`api.models.examples`;
* :func:`error_responses` attaches error examples. Each one is an
  :class:`ErrorExample` built from an API exception class (or, for errors still
  raised as ``HTTPException``, from the status-to-code table), and rendered
  with :func:`api.exceptions.error_body`, so the docs show exactly the body
  the handlers send.

``make openapi`` writes the resulting spec to ``docs/api/openapi.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import status

from api.exceptions import (
    APIError,
    BatchUnavailable,
    ErrorResponse,
    Forbidden,
    InvalidImage,
    InvalidRequest,
    JobNotFound,
    ModelNotFound,
    ModelUnavailable,
    RateLimited,
    error_body,
    status_to_code,
)
from api.models.examples import CLASSIFIER_NAME, REQUEST_ID, SIMILARITY_NAME

API_TITLE = "Applied Computing ML Catalog API"
API_VERSION = "0.1.0"
API_DESCRIPTION = """\
Image classification, object detection and image similarity search on ONNX
Runtime, with batch jobs, model versions, a model catalog and a prediction log.

* **Auth:** send `X-API-Key` on routes marked with a lock. The catalog and the
  prediction log need a key with the `admin` role. The serving model list and
  the health check need no key.
* **Errors:** every error has the body
  `{"error": {"code", "message", "request_id"}}`.
* **Guide:** `docs/api/README.md` covers key roles, tiers and rate limits, the batch
  flow, caching, fallbacks and model versions, with `curl` examples.
"""

API_KEY_SCHEME_NAME = "ApiKey"
API_KEY_DESCRIPTION = (
    "Plaintext API key. The server stores SHA-256 hashes, each with a tier "
    "(free, pro or internal) that sets the rate limit and a role (inference "
    "or admin) that sets the routes it may call."
)

# Tag order sets the section order in /docs and the folder order in Postman.
TAGS_METADATA: list[dict[str, str]] = [
    {"name": "health", "description": "Model, database and Redis health."},
    {"name": "models", "description": "Serving models, versions and formats."},
    {
        "name": "inference",
        "description": (
            "Classify one image, detect objects in it, or find the most similar "
            "catalog images."
        ),
    },
    {
        "name": "batch",
        "description": (
            "Many images through one model: small batches inline, larger ones "
            "on the Celery worker."
        ),
    },
    {
        "name": "datasets",
        "description": "Datasets in the operational catalog. Needs an admin key.",
    },
    {
        "name": "catalog models",
        "description": "Model records in the catalog. Needs an admin key.",
    },
    {"name": "predictions", "description": "The prediction log. Needs an admin key."},
    {
        "name": "monitoring",
        "description": (
            "Prometheus metrics. The gateway blocks this path; Prometheus "
            "scrapes ml-api inside the Compose network."
        ),
    },
]


@dataclass(frozen=True)
class ErrorExample:
    """One documented error response.

    Attributes:
        name: Key in the OpenAPI ``examples`` map; unique per status.
        status_code: HTTP status of the response.
        code: Machine-readable ``error.code``.
        summary: One-line label shown in ``/docs``.
        message: Example ``error.message``.
    """

    name: str
    status_code: int
    code: str
    summary: str
    message: str

    @classmethod
    def of(
        cls,
        error: type[APIError],
        *,
        summary: str,
        message: str,
        name: str | None = None,
        status_code: int | None = None,
    ) -> ErrorExample:
        """Build an example from a typed API exception.

        Args:
            error: Exception class that supplies the code and status.
            summary: One-line label shown in ``/docs``.
            message: Example ``error.message``.
            name: Example key; defaults to the error code.
            status_code: Status override, for errors raised with a non-default
                status. The code then follows the status table, as
                :mod:`api.utils.validators` does.

        Returns:
            The example.
        """
        if status_code is None:
            status_code, code = error.status_code, error.code
        else:
            code = status_to_code(status_code)
        return cls(name or code, status_code, code, summary, message)

    @classmethod
    def http(
        cls, status_code: int, *, summary: str, message: str, name: str | None = None
    ) -> ErrorExample:
        """Build an example for an ``HTTPException``, coded by its status.

        Args:
            status_code: HTTP status.
            summary: One-line label shown in ``/docs``.
            message: Example ``error.message``.
            name: Example key; defaults to the error code.

        Returns:
            The example.
        """
        code = status_to_code(status_code)
        return cls(name or code, status_code, code, summary, message)

    def body(self) -> dict[str, Any]:
        """Return the response body, as the exception handlers render it."""
        return error_body(code=self.code, message=self.message, request_id=REQUEST_ID)


# --- Errors that many routes share -------------------------------------------

UNAUTHORIZED = ErrorExample.http(
    status.HTTP_401_UNAUTHORIZED,
    summary="X-API-Key is missing or unknown",
    message="Invalid or missing X-API-Key",
)
FORBIDDEN = ErrorExample.of(
    Forbidden,
    summary="The key is valid but does not have the admin role",
    message="This route needs an API key with the admin role",
)
API_KEYS_NOT_CONFIGURED = ErrorExample.http(
    status.HTTP_503_SERVICE_UNAVAILABLE,
    name="api_keys_not_configured",
    summary="The server has no API keys configured",
    message=(
        "API_KEY is not configured; authenticated routes "
        "(inference, batch, catalog, prediction log) are disabled"
    ),
)
RATE_LIMITED = ErrorExample.of(
    RateLimited,
    summary="The key's tier limit is used up; wait Retry-After seconds",
    message="Rate limit exceeded",
)
VALIDATION_ERROR = ErrorExample.of(
    InvalidRequest,
    summary="A parameter is missing or out of range",
    message=(
        '[{"type": "missing", "loc": ["body", "file"], '
        '"msg": "Field required", "input": null}]'
    ),
)
INTERNAL_ERROR = ErrorExample.http(
    status.HTTP_500_INTERNAL_SERVER_ERROR,
    summary="Unexpected error; the trace is in the API log under request_id",
    message="An unexpected error occurred",
)
DATABASE_DISABLED = ErrorExample.http(
    status.HTTP_503_SERVICE_UNAVAILABLE,
    name="database_disabled",
    summary="The catalog database is turned off (DATABASE_ENABLED=false)",
    message="database.enabled is false; catalog API disabled",
)

# --- Inference and batch -----------------------------------------------------

MODEL_NOT_FOUND = ErrorExample.of(
    ModelNotFound,
    summary="No loaded model or version matches the request",
    message=(
        f"No loaded classification bundle named 'resnet18'; "
        f"available=['{CLASSIFIER_NAME}', 'resnet50_cifar100']"
    ),
)
AMBIGUOUS_MODEL = ErrorExample.of(
    InvalidRequest,
    name="ambiguous_model",
    summary="Several models fit; pass model (and version)",
    message=(
        "Multiple classification bundles loaded "
        f"(['{CLASSIFIER_NAME}', 'resnet50_cifar100']); pass name or model_id"
    ),
)
MODEL_UNAVAILABLE = ErrorExample.of(
    ModelUnavailable,
    summary="Every format of the version failed; wait Retry-After seconds",
    message=(
        "yolov8n_detection/1 cannot serve right now "
        "(int8 circuit breaker open for 30s; fp32 circuit breaker open for 30s)"
    ),
)
INVALID_IMAGE = ErrorExample.of(
    InvalidImage,
    summary="The upload is not a decodable image within the size limits",
    message="Image too small (8x8); minimum side is 16px",
)
UNSUPPORTED_MEDIA_TYPE = ErrorExample.of(
    InvalidImage,
    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    summary="The content type or real format is not JPEG, PNG, WebP or BMP",
    message="Content type 'image/jpeg' does not match image format 'PNG'",
)
IMAGE_TOO_LARGE = ErrorExample.of(
    InvalidImage,
    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
    summary="The image is larger than API_MAX_IMAGE_BYTES",
    message="Image exceeds max size of 5242880 bytes",
)
BATCH_TOO_LARGE = ErrorExample.of(
    InvalidRequest,
    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
    name="batch_too_large",
    summary="The batch is larger than API_MAX_BATCH_BYTES",
    message="Batch exceeds max total size of 52428800 bytes",
)
BATCH_COUNT = ErrorExample.of(
    InvalidRequest,
    status_code=status.HTTP_400_BAD_REQUEST,
    name="batch_count",
    summary="No images, or more than API_MAX_BATCH_IMAGES",
    message="Batch includes 101 images; max is 100",
)
BAD_ZIP = ErrorExample.of(
    InvalidImage,
    name="bad_zip",
    summary="A zip upload cannot be read",
    message="Upload is not a readable zip archive: File is not a zip file",
)
JOB_NOT_FOUND = ErrorExample.of(
    JobNotFound,
    summary="Unknown job id, or its results expired",
    message=f"Batch job '{REQUEST_ID}' was not found or has expired",
)
BATCH_UNAVAILABLE = ErrorExample.of(
    BatchUnavailable,
    summary="Redis or the Celery broker is unreachable",
    message="Batch queue is unavailable",
)

SIMILARITY_INDEX_NOT_FOUND = ErrorExample.of(
    ModelNotFound,
    summary="No similarity index is loaded, or none matches model and version",
    message="No loaded similarity serving bundles",
)
AMBIGUOUS_SIMILARITY_INDEX = ErrorExample.of(
    InvalidRequest,
    name="ambiguous_model",
    summary="Several similarity indexes are loaded; pass model",
    message=(
        f"Multiple similarity bundles loaded (['{SIMILARITY_NAME}', "
        "'resnet50_cifar100_similarity']); pass model"
    ),
)

# Errors every keyed route can return. 429 applies to any request that
# carries a valid key, so open routes list RATE_LIMITED as well.
KEYED_ERRORS: tuple[ErrorExample, ...] = (
    UNAUTHORIZED,
    RATE_LIMITED,
    API_KEYS_NOT_CONFIGURED,
)
# Errors every catalog and prediction-log route can return.
CATALOG_ERRORS: tuple[ErrorExample, ...] = (
    *KEYED_ERRORS,
    FORBIDDEN,
    VALIDATION_ERROR,
    DATABASE_DISABLED,
)
INFERENCE_ERRORS: tuple[ErrorExample, ...] = (
    *KEYED_ERRORS,
    INVALID_IMAGE,
    IMAGE_TOO_LARGE,
    UNSUPPORTED_MEDIA_TYPE,
    MODEL_NOT_FOUND,
    VALIDATION_ERROR,
    AMBIGUOUS_MODEL,
    MODEL_UNAVAILABLE,
    DATABASE_DISABLED,
)
# ``/similar`` uses no catalog database, so it never answers database_disabled.
SIMILARITY_ERRORS: tuple[ErrorExample, ...] = (
    *KEYED_ERRORS,
    INVALID_IMAGE,
    IMAGE_TOO_LARGE,
    UNSUPPORTED_MEDIA_TYPE,
    SIMILARITY_INDEX_NOT_FOUND,
    VALIDATION_ERROR,
    AMBIGUOUS_SIMILARITY_INDEX,
    MODEL_UNAVAILABLE,
)


def error_responses(*examples: ErrorExample) -> dict[int | str, dict[str, Any]]:
    """Build a ``responses=`` mapping for the given error examples.

    Examples with the same status share one response entry with named
    examples, all on the :class:`~api.exceptions.ErrorResponse` schema.

    Args:
        *examples: Errors the route can return.

    Returns:
        Mapping of status code to an OpenAPI response object.

    Raises:
        ValueError: Two examples share a status and a name.
    """
    grouped: dict[int, dict[str, Any]] = {}
    for example in examples:
        named = grouped.setdefault(example.status_code, {})
        if example.name in named:
            raise ValueError(
                f"Duplicate error example {example.name!r} for {example.status_code}"
            )
        named[example.name] = {"summary": example.summary, "value": example.body()}
    return {
        status_code: {
            "model": ErrorResponse,
            "content": {"application/json": {"examples": named}},
        }
        for status_code, named in sorted(grouped.items())
    }


def json_example(value: Any, *, description: str | None = None) -> dict[str, Any]:
    """Return a response object with one JSON example.

    Args:
        value: Example body.
        description: Optional response description.

    Returns:
        A ``responses=`` value for one status code.
    """
    response: dict[str, Any] = {"content": {"application/json": {"example": value}}}
    if description is not None:
        response["description"] = description
    return response


def json_examples(
    examples: dict[str, tuple[str, Any]], *, description: str | None = None
) -> dict[str, Any]:
    """Return a response object with several named JSON examples.

    Args:
        examples: Example key mapped to ``(summary, body)``.
        description: Optional response description.

    Returns:
        A ``responses=`` value for one status code.
    """
    named = {
        key: {"summary": summary, "value": value}
        for key, (summary, value) in examples.items()
    }
    response: dict[str, Any] = {"content": {"application/json": {"examples": named}}}
    if description is not None:
        response["description"] = description
    return response
