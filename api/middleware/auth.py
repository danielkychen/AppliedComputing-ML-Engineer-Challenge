"""API key authentication with SHA-256 hashes and tiers.

Keys are stored as SHA-256 hex digests mapped to a tier (``free``, ``pro``,
or ``internal``). Sources, highest priority first when merging:

1. ``API_KEYS_FILE`` — one ``<sha256>:<tier>`` entry per line (``#`` comments
   and blank lines allowed).
2. ``API_KEYS`` — the same entries, comma- or newline-separated.
3. ``API_KEY`` — a single plaintext key kept for backwards compatibility; it
   is hashed at lookup time and assigned ``API_KEY_DEFAULT_TIER`` (default
   ``free``) only when that hash is not already listed in 1 or 2.

Clients still send the plaintext key in the ``X-API-Key`` header. Catalog
writes, classify, detect and prediction-log reads return 503 when no key
source is configured, and 401 when the header is missing or does not match a
configured key. Dataset and model listings stay open.

Key sources are read once with the rest of the API settings. Changing a key
file requires a process restart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from api.deps import get_settings
from api.openapi import API_KEY_DESCRIPTION, API_KEY_SCHEME_NAME
from api.settings import ApiSettings, hash_api_key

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
    "ApiKeyIdentity",
    "api_key_header",
    "hash_api_key",
    "require_api_key",
    "resolve_api_key",
]


@dataclass(frozen=True)
class ApiKeyIdentity:
    """Resolved API key after a successful header check.

    Attributes:
        key_hash: SHA-256 hex digest of the presented plaintext key.
        tier: Rate-limit tier name (``free``, ``pro``, or ``internal``).
    """

    key_hash: str
    tier: str


def resolve_api_key(
    raw_key: str | None,
    store: Mapping[str, str],
) -> ApiKeyIdentity | None:
    """Resolve a plaintext header value to a hashed identity.

    Args:
        raw_key: Value from the ``X-API-Key`` header.
        store: ``sha256_hex -> tier`` map from ``ApiSettings.api_key_store``.

    Returns:
        ``ApiKeyIdentity`` when the key matches a configured hash, else
        ``None``.
    """
    provided = (raw_key or "").strip()
    if not provided:
        return None
    digest = hash_api_key(provided)
    tier = store.get(digest)
    if tier is None:
        return None
    return ApiKeyIdentity(key_hash=digest, tier=tier)


def require_api_key(
    settings: Annotated[ApiSettings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Security(api_key_header)] = None,
) -> ApiKeyIdentity:
    """Reject protected requests unless ``X-API-Key`` matches a configured key.

    Args:
        settings: API settings loaded at startup.
        x_api_key: Value from the ``X-API-Key`` header.

    Raises:
        HTTPException: 503 when no keys are configured; 401 when the header
            is missing or does not match.
    """
    store = settings.api_key_store
    if not store:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "API_KEY is not configured; authenticated routes "
                "(catalog writes, prediction reads, classify, detect) are disabled"
            ),
        )
    identity = resolve_api_key(x_api_key, store)
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return identity
