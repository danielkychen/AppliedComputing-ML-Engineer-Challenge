"""Tiered moving-window rate limits on the ``limits`` library.

Each valid API key (SHA-256 of the plaintext ``X-API-Key``, see
:mod:`api.middleware.auth`) gets its tier's limit per window. Counts live in
Redis through ``limits``' async moving window on the redis-py asyncio client,
so a slow Redis never blocks the event loop. When Redis is unreachable, the
limiter logs one warning per outage, counts in process memory, and retries
Redis every ``REDIS_RETRY_SECONDS``. The Redis connections come from the
pool on ``app.state.redis_pool`` (:mod:`api.services.redis_pool`), which the
result cache (G10) shares.

The in-memory fallback is per process: with N Uvicorn workers each worker
counts separately, so a key can make up to N times its limit until Redis is
back. ``/health`` and ``/metrics`` (root and ``/api/v1``) are exempt.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

from limits import RateLimitItem, RateLimitItemPerSecond
from limits.aio.storage import MemoryStorage, RedisStorage, Storage
from limits.aio.strategies import MovingWindowRateLimiter
from limits.errors import StorageError

# limits imports redis-py lazily; importing it here also makes an image
# without it fail at startup rather than on the first keyed request.
from redis.asyncio import ConnectionPool
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api.deps import resolve_api_settings
from api.exceptions import error_body, resolve_request_id
from api.middleware.auth import API_KEY_HEADER, resolve_api_key
from api.middleware.monitoring import inc_rate_limit_rejection
from api.services.redis_pool import REDIS_RETRY_SECONDS, REDIS_TIMEOUT_SECONDS
from api.settings import RateLimitSettings

EXEMPT_PATHS = frozenset({"/health", "/api/v1/health", "/metrics", "/api/v1/metrics"})

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of one rate-limit check.

    Attributes:
        allowed: Whether the request may proceed.
        limit: Requests allowed per window for the key's tier.
        remaining: Requests left in the window after this check.
        reset_at: Unix time when the oldest counted request leaves the window.
        retry_after: Seconds the client should wait when denied, else 0.
        backend: ``redis`` or ``memory``.
    """

    allowed: bool
    limit: int
    remaining: int
    reset_at: int
    retry_after: int
    backend: str

    def headers(self) -> dict[str, str]:
        """Return the ``X-RateLimit-*`` headers, plus ``Retry-After`` if denied."""
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_at),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.retry_after)
        return headers


class TieredRateLimiter:
    """Moving-window limiter on Redis with an in-memory fallback.

    Args:
        settings: Rate-limit settings from :mod:`api.settings`.
        storage: Storage to use instead of Redis at ``settings.redis_url``.
        connection_pool: Shared async Redis pool from
            :func:`api.services.redis_pool.create_redis_pool`. Without one,
            the storage opens its own connections to ``settings.redis_url``.

    Attributes:
        settings: The settings this limiter was built from.
        connection_pool: The shared pool passed in, if any.
        redis_available: ``False`` while Redis is failing. The middleware
            stores the limiter on ``app.state.rate_limiter`` so G5's health
            check can report this.
    """

    def __init__(
        self,
        settings: RateLimitSettings,
        storage: Storage | None = None,
        *,
        connection_pool: ConnectionPool | None = None,
    ):
        """Build the Redis (or ``storage``) and in-memory limiters."""
        if storage is None and connection_pool is not None:
            storage = RedisStorage(
                f"async+{settings.redis_url}",
                implementation="redispy",
                wrap_exceptions=True,
                connection_pool=connection_pool,
            )
        elif storage is None:
            storage = RedisStorage(
                f"async+{settings.redis_url}",
                implementation="redispy",
                wrap_exceptions=True,
                socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
                socket_timeout=REDIS_TIMEOUT_SECONDS,
            )
        self.settings = settings
        self.connection_pool = connection_pool
        self.redis_available = True
        self._retry_at = 0.0
        self._redis = MovingWindowRateLimiter(storage)
        self._memory = MovingWindowRateLimiter(MemoryStorage())
        self._items: dict[str, RateLimitItem] = {
            tier: RateLimitItemPerSecond(limit, settings.window_seconds)
            for tier, limit in settings.tier_limits.items()
        }

    async def check(self, key_hash: str, tier: str) -> RateLimitDecision:
        """Count one request for ``key_hash`` against its tier's limit.

        Args:
            key_hash: SHA-256 hex digest of the API key.
            tier: Tier name; unknown tiers use the ``free`` limit.

        Returns:
            The decision, from Redis when it answers, else from memory.
        """
        item = self._items.get(tier, self._items["free"])
        if time.monotonic() >= self._retry_at:
            try:
                decision = await self._decide(self._redis, item, key_hash, "redis")
            except StorageError as exc:
                self._retry_at = time.monotonic() + REDIS_RETRY_SECONDS
                if self.redis_available:
                    self.redis_available = False
                    _logger.warning(
                        "rate limit Redis unreachable (%s); counting per worker "
                        "in memory until it recovers",
                        type(exc.storage_error).__name__,
                    )
            else:
                if not self.redis_available:
                    self.redis_available = True
                    _logger.info("rate limit Redis reachable again")
                return decision
        return await self._decide(self._memory, item, key_hash, "memory")

    @staticmethod
    async def _decide(
        limiter: MovingWindowRateLimiter, item: RateLimitItem, key: str, backend: str
    ) -> RateLimitDecision:
        """Hit ``limiter`` once, then read the window back for the headers."""
        allowed = await limiter.hit(item, key)
        stats = await limiter.get_window_stats(item, key)
        reset_at = math.ceil(stats.reset_time)
        return RateLimitDecision(
            allowed=allowed,
            limit=item.amount,
            remaining=max(0, stats.remaining),
            reset_at=reset_at,
            retry_after=0 if allowed else max(1, math.ceil(reset_at - time.time())),
            backend=backend,
        )


class RateLimitMiddleware:
    """Enforce per-key limits on non-exempt routes as plain ASGI middleware.

    Requests with a valid ``X-API-Key`` consume quota, and their tier is set as
    ``request.state.user_tier`` for the access log. Missing or unknown keys
    pass through, so route dependencies still return 401 or 503.

    Args:
        app: Next ASGI application in the stack.
        storage: Optional ``limits`` storage in place of Redis (tests).
    """

    def __init__(self, app: ASGIApp, *, storage: Storage | None = None) -> None:
        """Wrap ``app``; the limiter is built on the first keyed request."""
        self.app = app
        self._storage = storage
        self._limiter: TieredRateLimiter | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the key's limit, then forward the request or answer 429.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        if scope["type"] != "http" or scope["path"] in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        settings = resolve_api_settings(scope["app"])
        identity = resolve_api_key(
            request.headers.get(API_KEY_HEADER), settings.api_key_store
        )
        if identity is None:
            await self.app(scope, receive, send)
            return
        # Settings and the Redis pool are created per lifespan; rebuild the
        # limiter when either changes.
        pool = getattr(scope["app"].state, "redis_pool", None)
        if (
            self._limiter is None
            or self._limiter.settings != settings.rate_limit
            or self._limiter.connection_pool is not pool
        ):
            self._limiter = TieredRateLimiter(
                settings.rate_limit, self._storage, connection_pool=pool
            )
            scope["app"].state.rate_limiter = self._limiter

        request.state.api_key = identity
        request.state.user_tier = identity.tier
        decision = await self._limiter.check(identity.key_hash, identity.tier)
        if not decision.allowed:
            inc_rate_limit_rejection(tier=identity.tier)
            body = error_body(
                code="rate_limited",
                message="Rate limit exceeded",
                request_id=resolve_request_id(request),
            )
            response = JSONResponse(body, status_code=429, headers=decision.headers())
            await response(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(decision.headers())
            await send(message)

        await self.app(scope, receive, send_with_headers)
