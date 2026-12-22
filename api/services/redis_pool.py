"""One async Redis connection pool per API process.

The rate limiter (R4) and the result cache (G10) share this pool, so the
API opens one set of connections to ``REDIS_URL``. The lifespan in
``api.main`` creates it, stores it on ``app.state.redis_pool`` and
disconnects it on shutdown.

Both users treat Redis as optional: each keeps serving when Redis is down
and retries it every :data:`REDIS_RETRY_SECONDS`.
"""

from __future__ import annotations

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
