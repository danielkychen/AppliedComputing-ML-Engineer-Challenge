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

import hashlib
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from api.deps import get_settings
from api.openapi import API_KEY_DESCRIPTION, API_KEY_SCHEME_NAME
from api.settings import (
    DEFAULT_TIER,
    ENV_API_KEY,
    ENV_API_KEY_DEFAULT_TIER,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    KNOWN_TIERS,
    ApiSettings,
    load_api_settings,
)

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
    "DEFAULT_TIER",
    "ENV_API_KEY",
    "ENV_API_KEY_DEFAULT_TIER",
    "ENV_API_KEYS",
    "ENV_API_KEYS_FILE",
    "KNOWN_TIERS",
    "ApiKeyIdentity",
    "api_key_header",
    "api_keys_configured",
    "clear_api_key_store_cache",
    "configured_api_key",
    "hash_api_key",
    "load_api_key_store",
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


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a plaintext API key.

    Args:
        raw_key: Plaintext key from the client or ``API_KEY`` env var.

    Returns:
        Lowercase hex SHA-256 digest.
    """
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _settings_or_load(settings: ApiSettings | None) -> ApiSettings:
    """Return ``settings`` or load a fresh copy from the environment."""
    return settings if settings is not None else load_api_settings()


def configured_api_key(settings: ApiSettings | None = None) -> str | None:
    """Return the legacy plaintext ``API_KEY``, or ``None`` when unset/blank.

    Args:
        settings: Optional preloaded API settings.
    """
    return _settings_or_load(settings).legacy_api_key


def clear_api_key_store_cache() -> None:
    """No-op kept for tests; key sources are loaded with API settings."""
    return None


def load_api_key_store(settings: ApiSettings | None = None) -> dict[str, str]:
    """Return ``sha256_hex -> tier`` mappings from loaded API settings.

    Args:
        settings: Optional preloaded API settings.

    Returns:
        Mapping of key hashes to tier names. Empty when nothing is configured.
    """
    return dict(_settings_or_load(settings).api_key_store)


def api_keys_configured(settings: ApiSettings | None = None) -> bool:
    """Return whether at least one API key source is configured.

    Args:
        settings: Optional preloaded API settings.
    """
    return bool(load_api_key_store(settings))


def resolve_api_key(
    raw_key: str | None,
    store: Mapping[str, str] | None = None,
) -> ApiKeyIdentity | None:
    """Resolve a plaintext header value to a hashed identity.

    Args:
        raw_key: Value from the ``X-API-Key`` header.
        store: Optional preloaded key map. Defaults to the current settings.

    Returns:
        ``ApiKeyIdentity`` when the key matches a configured hash, else
        ``None``.
    """
    provided = (raw_key or "").strip()
    if not provided:
        return None
    digest = hash_api_key(provided)
    mapping = store if store is not None else load_api_key_store()
    tier = mapping.get(digest)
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
        # Keep constant-time failure when a legacy plaintext key is set, so a
        # timing oracle cannot distinguish "missing store entry" from a bad
        # plaintext compare against API_KEY.
        legacy = settings.legacy_api_key
        provided = (x_api_key or "").strip()
        if legacy is not None and provided:
            secrets.compare_digest(provided, legacy)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return identity
