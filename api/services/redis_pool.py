"""One async Redis connection pool per API process.

The rate limiter (R4) and the result cache (G10) share this pool, so the
API opens one set of connections to ``REDIS_URL``. The lifespan in
``api.main`` creates it, stores it on ``app.state.redis_pool`` and
disconnects it on shutdown.

Both users treat Redis as optional: each keeps serving when Redis is down
and retries it every :data:`REDIS_RETRY_SECONDS`.
"""

from __future__ import annotations

import logging
import time

from redis.asyncio import ConnectionPool

REDIS_RETRY_SECONDS = 5.0
REDIS_TIMEOUT_SECONDS = 0.25


def create_redis_pool(redis_url: str) -> ConnectionPool:
    """Create the shared async connection pool for ``redis_url``.

    Connecting is lazy, so this succeeds while Redis is down. Short socket
    timeouts keep a slow or unreachable Redis from stalling requests.

    Args:
        redis_url: Redis URL from ``ApiSettings.redis_url``.

    Returns:
        A redis-py asyncio connection pool.
    """
    return ConnectionPool.from_url(
        redis_url,
        socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
        socket_timeout=REDIS_TIMEOUT_SECONDS,
    )


class RedisOutage:
    """Whether one user of Redis should call it or wait out an outage.

    Logs one warning when Redis starts failing and one line when it answers
    again.

    Args:
        logger: Logger of the module that uses Redis.
        user: What uses Redis, for the log lines, for example ``cache``.
        fallback: What happens meanwhile, for the warning.

    Attributes:
        available: ``False`` from a failed call until the next good one.
    """

    def __init__(self, logger: logging.Logger, *, user: str, fallback: str) -> None:
        """Start with Redis assumed to be available."""
        self.available = True
        self._logger = logger
        self._user = user
        self._fallback = fallback
        self._retry_at = 0.0

    def should_try(self) -> bool:
        """Return ``False`` within :data:`REDIS_RETRY_SECONDS` of a failure."""
        return time.monotonic() >= self._retry_at

    def failed(self, error: BaseException) -> None:
        """Record a failed call and start the wait."""
        self._retry_at = time.monotonic() + REDIS_RETRY_SECONDS
        if self.available:
            self.available = False
            self._logger.warning(
                "%s Redis unreachable (%s); %s until it recovers",
                self._user,
                type(error).__name__,
                self._fallback,
            )

    def succeeded(self) -> None:
        """Record a call that Redis answered."""
        if not self.available:
            self.available = True
            self._logger.info("%s Redis reachable again", self._user)
