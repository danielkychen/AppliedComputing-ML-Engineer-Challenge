"""Tiered sliding-window rate limiting with Redis and an in-memory fallback.

Limits are per API key (SHA-256 of the plaintext ``X-API-Key``). When Redis is
unreachable, the process falls back to a process-local sliding window so the
API keeps serving. ``/health`` and ``/metrics`` (root and ``/api/v1``) are
exempt so probes and scrapers stay open.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

from redis.exceptions import WatchError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from api.exceptions import error_body, resolve_request_id
from api.middleware.auth import (
    API_KEY_HEADER,
    DEFAULT_TIER,
    KNOWN_TIERS,
    clear_api_key_store_cache,
    resolve_api_key,
)

ENV_REDIS_URL = "REDIS_URL"
ENV_RATE_LIMIT_WINDOW_SECONDS = "RATE_LIMIT_WINDOW_SECONDS"
ENV_RATE_LIMIT_TIERS = "RATE_LIMIT_TIERS"

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_WINDOW_SECONDS = 60
DEFAULT_TIER_LIMITS: dict[str, int] = {
    "free": 60,
    "pro": 600,
    "internal": 6000,
}

EXEMPT_PATHS = frozenset(
    {
        "/health",
        "/api/v1/health",
        "/metrics",
        "/api/v1/metrics",
    }
)

_REDIS_KEY_PREFIX = "ratelimit:"
_REDIS_WATCH_RETRIES = 16
_HEADER_LIMIT = "X-RateLimit-Limit"
_HEADER_REMAINING = "X-RateLimit-Remaining"
_HEADER_RESET = "X-RateLimit-Reset"

_REDIS_RETRY_SECONDS = 5.0
_redis_override: Any | None = None
_redis_client_cache: Any | None = None
_redis_retry_at: float | None = None
_memory_buckets: dict[str, deque[float]] = defaultdict(deque)
_memory_lock = threading.Lock()
_settings_cache: RateLimitSettings | None = None
_settings_fingerprint: str | None = None


@dataclass(frozen=True)
class RateLimitSettings:
    """Resolved rate-limit configuration from the environment.

    Attributes:
        window_seconds: Sliding window length in seconds.
        tier_limits: Max requests per window keyed by tier name.
        redis_url: Redis connection URL used when no client override is set.
    """

    window_seconds: int
    tier_limits: dict[str, int]
    redis_url: str


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of one rate-limit check.

    Attributes:
        allowed: Whether the request may proceed.
        limit: Configured max requests in the window.
        remaining: Requests left in the window after this check.
        reset_at: Unix timestamp when the oldest counted request exits the
            window (or now + window when empty).
        retry_after: Seconds until the client should retry when denied.
        backend: ``redis`` or ``memory``.
    """

    allowed: bool
    limit: int
    remaining: int
    reset_at: int
    retry_after: int
    backend: str


def clear_rate_limit_state() -> None:
    """Reset cached settings, Redis override, and in-memory buckets."""
    global _redis_override, _redis_client_cache, _redis_retry_at
    global _settings_cache, _settings_fingerprint
    _redis_override = None
    _redis_client_cache = None
    _redis_retry_at = None
    _settings_cache = None
    _settings_fingerprint = None
    with _memory_lock:
        _memory_buckets.clear()
    clear_api_key_store_cache()


def set_redis_client(client: Any | None) -> None:
    """Install a Redis client override (tests) or clear it with ``None``.

    Args:
        client: Redis-like client with sorted-set helpers, or ``None``.
    """
    global _redis_override, _redis_client_cache, _redis_retry_at
    _redis_override = client
    _redis_client_cache = None
    _redis_retry_at = None


def mark_redis_unavailable() -> None:
    """Drop a cached Redis client and retry the connection after a short delay."""
    global _redis_client_cache, _redis_retry_at
    _redis_client_cache = None
    _redis_retry_at = time.monotonic() + _REDIS_RETRY_SECONDS


def get_redis_client() -> Any | None:
    """Return the overridden Redis client, or one built from ``REDIS_URL``.

    A failed connect is remembered only for ``_REDIS_RETRY_SECONDS`` so a Redis
    restart or a slow first ping does not pin the process to the memory window.

    Returns:
        Connected client, or ``None`` when Redis cannot be reached.
    """
    global _redis_client_cache, _redis_retry_at
    if _redis_override is not None:
        return _redis_override
    if _redis_client_cache is not None:
        return _redis_client_cache
    if _redis_retry_at is not None and time.monotonic() < _redis_retry_at:
        return None
    try:
        import redis
    except ImportError:
        mark_redis_unavailable()
        return None
    settings = load_rate_limit_settings()
    try:
        client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.25,
            socket_timeout=0.25,
        )
        client.ping()
    except Exception:  # noqa: BLE001 — any Redis failure falls back to memory
        mark_redis_unavailable()
        return None
    _redis_client_cache = client
    _redis_retry_at = None
    return client


def _settings_env_fingerprint() -> str:
    return "|".join(
        [
            (os.environ.get(ENV_RATE_LIMIT_WINDOW_SECONDS) or "").strip(),
            (os.environ.get(ENV_RATE_LIMIT_TIERS) or "").strip(),
            (os.environ.get(ENV_REDIS_URL) or "").strip(),
        ]
    )


def load_rate_limit_settings() -> RateLimitSettings:
    """Load window length, per-tier limits, and Redis URL from the environment.

    Returns:
        Resolved ``RateLimitSettings``.

    Raises:
        ValueError: When a configured value is invalid.
    """
    global _settings_cache, _settings_fingerprint
    fingerprint = _settings_env_fingerprint()
    if _settings_cache is not None and _settings_fingerprint == fingerprint:
        return _settings_cache

    window_raw = os.environ.get(ENV_RATE_LIMIT_WINDOW_SECONDS)
    window_seconds = (
        DEFAULT_WINDOW_SECONDS
        if window_raw is None or not str(window_raw).strip()
        else int(str(window_raw).strip())
    )
    if window_seconds <= 0:
        raise ValueError(f"{ENV_RATE_LIMIT_WINDOW_SECONDS} must be positive")

    tier_limits = dict(DEFAULT_TIER_LIMITS)
    tiers_blob = os.environ.get(ENV_RATE_LIMIT_TIERS)
    if tiers_blob and tiers_blob.strip():
        for part in tiers_blob.replace("\n", ",").split(","):
            item = part.strip()
            if not item:
                continue
            if ":" not in item:
                raise ValueError(
                    f"Invalid {ENV_RATE_LIMIT_TIERS} entry {item!r}; "
                    "expected tier:limit"
                )
            tier, _, limit_text = item.partition(":")
            tier = tier.strip().lower()
            if tier not in KNOWN_TIERS:
                raise ValueError(
                    f"Unknown rate-limit tier {tier!r}; "
                    f"expected one of {sorted(KNOWN_TIERS)}"
                )
            limit = int(limit_text.strip())
            if limit <= 0:
                raise ValueError(f"Rate-limit for tier {tier!r} must be positive")
            tier_limits[tier] = limit

    redis_url = (os.environ.get(ENV_REDIS_URL) or DEFAULT_REDIS_URL).strip()
    settings = RateLimitSettings(
        window_seconds=window_seconds,
        tier_limits=tier_limits,
        redis_url=redis_url,
    )
    _settings_cache = settings
    _settings_fingerprint = fingerprint
    return settings


def limit_for_tier(tier: str, settings: RateLimitSettings | None = None) -> int:
    """Return the request limit for ``tier``.

    Args:
        tier: Tier name from the key store.
        settings: Optional preloaded settings.

    Returns:
        Max requests in the configured window.
    """
    cfg = settings or load_rate_limit_settings()
    return cfg.tier_limits.get(tier, cfg.tier_limits[DEFAULT_TIER])


def _memory_check(
    bucket_key: str, *, limit: int, window_seconds: int, now: float
) -> RateLimitDecision:
    """Apply a process-local sliding-window check."""
    window_start = now - window_seconds
    with _memory_lock:
        bucket = _memory_buckets[bucket_key]
        while bucket and bucket[0] <= window_start:
            bucket.popleft()
        if len(bucket) >= limit:
            reset_at = int(bucket[0] + window_seconds)
            retry_after = max(1, reset_at - int(now))
            return RateLimitDecision(
                allowed=False,
                limit=limit,
                remaining=0,
                reset_at=reset_at,
                retry_after=retry_after,
                backend="memory",
            )
        bucket.append(now)
        remaining = max(0, limit - len(bucket))
        oldest = bucket[0]
        reset_at = int(oldest + window_seconds)
    return RateLimitDecision(
        allowed=True,
        limit=limit,
        remaining=remaining,
        reset_at=reset_at,
        retry_after=0,
        backend="memory",
    )


def _redis_check(
    client: Any,
    bucket_key: str,
    *,
    limit: int,
    window_seconds: int,
    now: float,
) -> RateLimitDecision:
    """Apply a Redis sorted-set sliding-window check.

    Args:
        client: Redis client.
        bucket_key: Stable per-key identifier (key hash).
        limit: Max requests in the window.
        window_seconds: Window length.
        now: Current unix time.

    Returns:
        Decision for this request.

    Raises:
        Exception: Propagates Redis errors so the caller can fall back.
    """
    redis_key = f"{_REDIS_KEY_PREFIX}{bucket_key}"
    window_start = now - window_seconds
    # Read the live window under WATCH with ZCOUNT (no writes before MULTI).
    # Pruning happens inside the transaction so it cannot dirty the watch.
    # Unique members keep same-timestamp requests from collapsing. fakeredis
    # supports WATCH without a Lua engine.
    for _ in range(_REDIS_WATCH_RETRIES):
        pipe = client.pipeline()
        try:
            pipe.watch(redis_key)
            count = int(pipe.zcount(redis_key, window_start, "+inf"))
            oldest_members = pipe.zrangebyscore(
                redis_key,
                window_start,
                "+inf",
                start=0,
                num=1,
                withscores=True,
            )
            if oldest_members:
                reset_at = int(float(oldest_members[0][1]) + window_seconds)
            else:
                reset_at = int(now + window_seconds)
            if count >= limit:
                pipe.unwatch()
                retry_after = max(1, reset_at - int(now))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_at=reset_at,
                    retry_after=retry_after,
                    backend="redis",
                )
            member = uuid.uuid4().hex
            pipe.multi()
            pipe.zremrangebyscore(redis_key, 0, window_start)
            pipe.zadd(redis_key, {member: now})
            pipe.expire(redis_key, window_seconds + 1)
            try:
                pipe.execute()
            except WatchError:
                continue
            remaining = max(0, limit - (count + 1))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_at=reset_at,
                retry_after=0,
                backend="redis",
            )
        finally:
            pipe.reset()
    # Fail closed under contention. Redis is still up; do not fall back to the
    # process-local window or mark the shared client unavailable.
    return RateLimitDecision(
        allowed=False,
        limit=limit,
        remaining=0,
        reset_at=int(now + window_seconds),
        retry_after=1,
        backend="redis",
    )


def check_rate_limit(
    key_hash: str,
    tier: str,
    *,
    now: float | None = None,
    redis_client: Any | None = None,
) -> RateLimitDecision:
    """Check and record one request against the key's tier limit.

    Tries Redis first when a client is available; on any Redis failure, uses
    the in-memory sliding window.

    Args:
        key_hash: SHA-256 hex digest identifying the API key.
        tier: Tier name used to select the limit.
        now: Optional unix timestamp override for tests.
        redis_client: Optional explicit Redis client (overrides the global one).

    Returns:
        ``RateLimitDecision`` describing allow/deny and response headers.
    """
    settings = load_rate_limit_settings()
    limit = limit_for_tier(tier, settings)
    current = time.time() if now is None else now
    client = redis_client if redis_client is not None else get_redis_client()
    if client is not None:
        try:
            return _redis_check(
                client,
                key_hash,
                limit=limit,
                window_seconds=settings.window_seconds,
                now=current,
            )
        except Exception:  # noqa: BLE001 — fall back when Redis errors mid-check
            if redis_client is None:
                mark_redis_unavailable()
    return _memory_check(
        key_hash,
        limit=limit,
        window_seconds=settings.window_seconds,
        now=current,
    )


def _apply_headers(response: Response, decision: RateLimitDecision) -> None:
    response.headers[_HEADER_LIMIT] = str(decision.limit)
    response.headers[_HEADER_REMAINING] = str(decision.remaining)
    response.headers[_HEADER_RESET] = str(decision.reset_at)


def _denied_response(
    decision: RateLimitDecision,
    *,
    request_id: str | None = None,
) -> JSONResponse:
    """Build a 429 using the canonical G7 error envelope."""
    response = JSONResponse(
        status_code=429,
        content=error_body(
            code="rate_limited",
            message="Rate limit exceeded",
            request_id=request_id,
        ),
    )
    response.headers["Retry-After"] = str(decision.retry_after)
    _apply_headers(response, decision)
    return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce per-key sliding-window limits on non-exempt routes.

    Valid ``X-API-Key`` values consume quota. Missing or unknown keys are not
    rate-limited here; route dependencies still return 401/503 as before.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        redis_client: Any | None = None,
        clock: Callable[[], float] | None = None,
        exempt_paths: frozenset[str] | None = None,
    ) -> None:
        """Create middleware.

        Args:
            app: Downstream ASGI app.
            redis_client: Optional Redis client shared across app instances.
            clock: Optional time source for deterministic tests.
            exempt_paths: Paths that skip rate limiting.
        """
        super().__init__(app)
        self._redis_client = redis_client
        self._clock = clock or time.time
        self._exempt_paths = exempt_paths if exempt_paths is not None else EXEMPT_PATHS

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        """Apply rate limits then forward the request.

        Args:
            request: Incoming HTTP request.
            call_next: Downstream handler.

        Returns:
            Downstream response, or 429 when the key is over its limit.
        """
        if request.url.path in self._exempt_paths:
            return await call_next(request)

        raw_key = request.headers.get(API_KEY_HEADER)
        try:
            identity = resolve_api_key(raw_key)
        except (ValueError, FileNotFoundError):
            identity = None
        if identity is None:
            return await call_next(request)

        request.state.api_key = identity
        decision = check_rate_limit(
            identity.key_hash,
            identity.tier,
            now=self._clock(),
            redis_client=self._redis_client,
        )
        if not decision.allowed:
            return _denied_response(
                decision,
                request_id=resolve_request_id(request),
            )

        response = await call_next(request)
        _apply_headers(response, decision)
        return response


def rate_limit_headers(decision: RateLimitDecision) -> MutableMapping[str, str]:
    """Return rate-limit headers for a decision (test helper).

    Args:
        decision: Result of ``check_rate_limit``.

    Returns:
        Mapping of header names to string values.
    """
    headers: dict[str, str] = {
        _HEADER_LIMIT: str(decision.limit),
        _HEADER_REMAINING: str(decision.remaining),
        _HEADER_RESET: str(decision.reset_at),
    }
    if not decision.allowed:
        headers["Retry-After"] = str(decision.retry_after)
    return headers
