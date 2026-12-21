"""API key authentication with SHA-256 hashes and tiers.

Keys are stored as SHA-256 hex digests mapped to a tier (``free``, ``pro``,
or ``internal``). Sources, highest priority first when merging:

1. ``API_KEYS_FILE`` — one ``<sha256>:<tier>`` entry per line (``#`` comments
   and blank lines allowed).
2. ``API_KEYS`` — the same entries, comma- or newline-separated.
3. ``API_KEY`` — a single plaintext key kept for backwards compatibility; it
   is hashed at lookup time and assigned ``API_KEY_DEFAULT_TIER`` (default
   ``free``) only when that hash is not already listed in 1 or 2.

Clients still send the plaintext key in the ``X-API-Key`` header. Mutating
routes return 503 when no key source is configured, and 401 when the header
is missing or does not match a configured key.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Header, HTTPException, status

ENV_API_KEY = "API_KEY"
ENV_API_KEYS = "API_KEYS"
ENV_API_KEYS_FILE = "API_KEYS_FILE"
ENV_API_KEY_DEFAULT_TIER = "API_KEY_DEFAULT_TIER"
API_KEY_HEADER = "X-API-Key"

DEFAULT_TIER = "free"
KNOWN_TIERS = frozenset({"free", "pro", "internal"})

_key_store_cache: dict[str, str] | None = None
_key_store_fingerprint: str | None = None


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


def configured_api_key() -> str | None:
    """Return the legacy plaintext ``API_KEY``, or ``None`` when unset/blank."""
    value = os.environ.get(ENV_API_KEY)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _default_tier() -> str:
    """Return the tier assigned to the legacy ``API_KEY``."""
    raw = (os.environ.get(ENV_API_KEY_DEFAULT_TIER) or DEFAULT_TIER).strip().lower()
    if raw not in KNOWN_TIERS:
        raise ValueError(
            f"Invalid {ENV_API_KEY_DEFAULT_TIER}={raw!r}; "
            f"expected one of {sorted(KNOWN_TIERS)}"
        )
    return raw


def _parse_key_entry(entry: str, *, source: str) -> tuple[str, str]:
    """Parse a single ``<sha256>:<tier>`` mapping.

    Args:
        entry: One key mapping string.
        source: Label used in validation errors.

    Returns:
        ``(sha256_hex, tier)``.

    Raises:
        ValueError: When the entry shape or tier is invalid.
    """
    text = entry.strip()
    if not text or ":" not in text:
        raise ValueError(f"Invalid API key entry in {source}: {entry!r}")
    digest, _, tier = text.partition(":")
    digest = digest.strip().lower()
    tier = tier.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(
            f"API key hash in {source} must be a 64-char SHA-256 hex digest"
        )
    if tier not in KNOWN_TIERS:
        raise ValueError(
            f"Unknown API key tier {tier!r} in {source}; "
            f"expected one of {sorted(KNOWN_TIERS)}"
        )
    return digest, tier


def _entries_from_text(text: str, *, source: str) -> dict[str, str]:
    """Parse ``hash:tier`` entries from a multi-line or comma-separated blob."""
    mapping: dict[str, str] = {}
    normalized = text.replace(",", "\n")
    for line_no, raw_line in enumerate(normalized.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        digest, tier = _parse_key_entry(line, source=f"{source}:{line_no}")
        mapping[digest] = tier
    return mapping


def _fingerprint_key_sources() -> str:
    """Build a cache key from the env vars that define the key store."""
    file_path = (os.environ.get(ENV_API_KEYS_FILE) or "").strip()
    file_mtime = ""
    if file_path:
        path = Path(file_path)
        if path.is_file():
            file_mtime = str(path.stat().st_mtime_ns)
    return "|".join(
        [
            (os.environ.get(ENV_API_KEY) or "").strip(),
            (os.environ.get(ENV_API_KEYS) or "").strip(),
            file_path,
            file_mtime,
            (os.environ.get(ENV_API_KEY_DEFAULT_TIER) or "").strip(),
        ]
    )


def clear_api_key_store_cache() -> None:
    """Drop the cached key map so the next lookup reloads from the environment."""
    global _key_store_cache, _key_store_fingerprint
    _key_store_cache = None
    _key_store_fingerprint = None


def load_api_key_store() -> dict[str, str]:
    """Load ``sha256_hex -> tier`` mappings from env and optional key file.

    Returns:
        Mapping of key hashes to tier names. Empty when nothing is configured.

    Raises:
        ValueError: When a configured entry is malformed.
        FileNotFoundError: When ``API_KEYS_FILE`` is set but missing.
    """
    global _key_store_cache, _key_store_fingerprint
    fingerprint = _fingerprint_key_sources()
    if _key_store_cache is not None and _key_store_fingerprint == fingerprint:
        return _key_store_cache

    mapping: dict[str, str] = {}

    keys_blob = os.environ.get(ENV_API_KEYS)
    if keys_blob and keys_blob.strip():
        mapping.update(_entries_from_text(keys_blob, source=ENV_API_KEYS))

    keys_file = (os.environ.get(ENV_API_KEYS_FILE) or "").strip()
    if keys_file:
        path = Path(keys_file)
        if not path.is_file():
            raise FileNotFoundError(f"API_KEYS_FILE not found: {path}")
        mapping.update(_entries_from_text(path.read_text(), source=str(path)))

    legacy = configured_api_key()
    if legacy is not None:
        # Keep an explicit hashed tier when the same key is also in API_KEYS /
        # API_KEYS_FILE; legacy only fills a missing entry.
        mapping.setdefault(hash_api_key(legacy), _default_tier())

    _key_store_cache = mapping
    _key_store_fingerprint = fingerprint
    return mapping


def api_keys_configured() -> bool:
    """Return whether at least one API key source is configured."""
    return bool(load_api_key_store())


def resolve_api_key(raw_key: str | None) -> ApiKeyIdentity | None:
    """Resolve a plaintext header value to a hashed identity.

    Args:
        raw_key: Value from the ``X-API-Key`` header.

    Returns:
        ``ApiKeyIdentity`` when the key matches a configured hash, else
        ``None``.
    """
    provided = (raw_key or "").strip()
    if not provided:
        return None
    digest = hash_api_key(provided)
    tier = load_api_key_store().get(digest)
    if tier is None:
        return None
    return ApiKeyIdentity(key_hash=digest, tier=tier)


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
) -> ApiKeyIdentity:
    """Reject mutating requests unless ``X-API-Key`` matches a configured key.

    Raises:
        HTTPException: 503 when no keys are configured; 401 when the header
            is missing or does not match.
    """
    try:
        store = load_api_key_store()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"API key configuration error: {exc}",
        ) from exc
    if not store:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "API_KEY is not configured; authenticated routes "
                "(catalog writes, classify, detect) are disabled"
            ),
        )
    identity = resolve_api_key(x_api_key)
    if identity is None:
        # Keep constant-time failure when a legacy plaintext key is set, so a
        # timing oracle cannot distinguish "missing store entry" from a bad
        # plaintext compare against API_KEY.
        legacy = configured_api_key()
        provided = (x_api_key or "").strip()
        if legacy is not None and provided:
            secrets.compare_digest(provided, legacy)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return identity
