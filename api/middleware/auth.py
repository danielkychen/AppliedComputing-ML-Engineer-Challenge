"""API key authentication with SHA-256 hashes, tiers and roles.

Keys are stored as SHA-256 hex digests mapped to a tier (``free``, ``pro``,
or ``internal``), which sets the rate limit, and a role (``inference`` or
``admin``), which sets the routes the key may call. Sources, highest priority
first when merging:

1. ``API_KEYS_FILE`` — one ``<sha256>:<tier>[:<role>]`` entry per line (``#``
   comments and blank lines allowed). The role defaults to ``inference``.
2. ``API_KEYS`` — the same entries, comma- or newline-separated.
3. ``API_KEY`` — a single plaintext key kept for backwards compatibility; it
   is hashed when settings load and assigned ``API_KEY_DEFAULT_TIER`` (default
   ``free``) and ``API_KEY_DEFAULT_ROLE`` (default ``admin``) only when that
   hash is not already listed in 1 or 2.

Clients send the plaintext key in the ``X-API-Key`` header. Inference and
batch routes depend on :func:`require_api_key`; the catalog and the prediction
log depend on :func:`require_admin`. Both answer 503 when no key source is
configured and 401 when the header is missing or does not match a configured
key. :func:`require_admin` also answers 403 when the key is not an admin key.
Upload routes use :class:`ApiKeyFirstRoute`, which checks the key before the
request body is read.
Health and the serving model list stay open.

Key sources are read once with the rest of the API settings. Changing a key
file requires a process restart.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request, Response, Security, status
from fastapi.routing import APIRoute
from fastapi.security import APIKeyHeader

from api.deps import get_settings
from api.exceptions import Forbidden
from api.openapi import API_KEY_DESCRIPTION, API_KEY_SCHEME_NAME
from api.settings import ApiKeyGrant, ApiKeyRole, ApiSettings, hash_api_key

API_KEY_HEADER = "X-API-Key"

# FastAPI's security scheme reads the header and adds ``securitySchemes`` to
# the OpenAPI spec, so ``/docs`` and the Postman collection know which routes
# need the key. ``auto_error=False`` leaves the 401 and 503 to
# ``require_api_key`` below.
api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    scheme_name=API_KEY_SCHEME_NAME,
    description=API_KEY_DESCRIPTION,
    auto_error=False,
)

__all__ = [
    "API_KEY_HEADER",
    "ApiKeyFirstRoute",
    "ApiKeyIdentity",
    "api_key_header",
    "hash_api_key",
    "require_admin",
    "require_api_key",
    "resolve_api_key",
]


@dataclass(frozen=True)
class ApiKeyIdentity:
    """Resolved API key after a successful header check.

    Attributes:
        key_hash: SHA-256 hex digest of the presented plaintext key.
        tier: Rate-limit tier name (``free``, ``pro``, or ``internal``).
        role: Routes the key may call.
    """

    key_hash: str
    tier: str
    role: ApiKeyRole


def resolve_api_key(
    raw_key: str | None,
    store: Mapping[str, ApiKeyGrant],
) -> ApiKeyIdentity | None:
    """Resolve a plaintext header value to a hashed identity.

    Args:
        raw_key: Value from the ``X-API-Key`` header.
        store: ``sha256_hex -> grant`` map from ``ApiSettings.api_key_store``.

    Returns:
        ``ApiKeyIdentity`` when the key matches a configured hash, else
        ``None``.
    """
    provided = (raw_key or "").strip()
    if not provided:
        return None
    digest = hash_api_key(provided)
    grant = store.get(digest)
    if grant is None:
        return None
    return ApiKeyIdentity(key_hash=digest, tier=grant.tier, role=grant.role)


def require_api_key(
    settings: Annotated[ApiSettings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Security(api_key_header)] = None,
) -> ApiKeyIdentity:
    """Reject protected requests unless ``X-API-Key`` matches a configured key.

    Args:
        settings: API settings loaded at startup.
        x_api_key: Value from the ``X-API-Key`` header.

    Returns:
        The identity of the matching key.

    Raises:
        HTTPException: 503 when no keys are configured; 401 when the header
            is missing or does not match.
    """
    return _authenticate(settings, x_api_key)


def _authenticate(settings: ApiSettings, x_api_key: str | None) -> ApiKeyIdentity:
    """Return the identity of ``x_api_key``, or raise 503 or 401.

    Keep this free of side effects: an upload runs it twice, once before the
    body is read and once as the route's dependency.
    """
    store = settings.api_key_store
    if not store:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "API_KEY is not configured; authenticated routes "
                "(inference, batch, catalog, prediction log) are disabled"
            ),
        )
    identity = resolve_api_key(x_api_key, store)
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return identity


def require_admin(
    identity: Annotated[ApiKeyIdentity, Depends(require_api_key)],
) -> ApiKeyIdentity:
    """Reject requests whose valid API key does not have the ``admin`` role.

    Args:
        identity: Key identity from :func:`require_api_key`, which has already
            answered 401 or 503 for a request without a valid key.

    Returns:
        The identity of the admin key.

    Raises:
        Forbidden: The key has another role.
    """
    if identity.role is not ApiKeyRole.ADMIN:
        raise Forbidden("This route needs an API key with the admin role")
    return identity


class ApiKeyFirstRoute(APIRoute):
    """Route that checks ``X-API-Key`` before FastAPI reads the request body.

    FastAPI parses a body before it runs dependencies, so without this an
    upload from a caller with no valid key would be read in full first. The
    check raises the same 401 and 503 as :func:`require_api_key`, which still
    runs as the route's dependency and declares the OpenAPI security scheme.
    Routes without a body are left as they are.

    ``get_settings`` overrides apply here too. When ``require_api_key`` or
    ``api_key_header`` is overridden, the early check is skipped and FastAPI
    resolves the override as usual.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Return the route handler with the key check in front of it."""
        handler = super().get_route_handler()
        if self.body_field is None:
            return handler

        async def check_key_first(request: Request) -> Response:
            # ``self.dependency_overrides_provider`` is unset on routes of an
            # included router, so read the overrides from the serving app.
            overrides = getattr(request.app, "dependency_overrides", {})
            if require_api_key not in overrides and api_key_header not in overrides:
                _authenticate(get_settings(request), await api_key_header(request))
            return await handler(request)

        return check_key_first
