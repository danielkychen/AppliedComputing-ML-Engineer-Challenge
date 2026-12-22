"""Redis cache for inference results and the serving model list (G10).

**Results.** The key is the SHA-256 of the uploaded bytes plus the bundle's
model name, version and format and the request options (``top_k`` for
classify, ``conf`` and ``iou`` for detect)::

    ml-api:cache:result:v1:<model>:<version>:<format>:<image sha256>:<options sha256>

The value is the prediction payload, its confidence and the latency of the
inference that produced it. A hit skips inference; the route still logs a
prediction row and says ``"cached": true``. The format in the key is the
version's default format, and only results served in that format are stored:
a degraded G5 fallback (FP32 after INT8 failed) is never cached.

**Model list.** ``GET /api/v1/models`` is cached under a fingerprint of the
loaded bundles (``metadata.json``, loaded formats, default format, version
pins), so API processes with different bundles never share an entry.

Both expire after ``CACHE_TTL_SECONDS``. Redis is optional: when it is down
the cache logs one warning per outage, serves without caching, and retries
every :data:`~api.services.redis_pool.REDIS_RETRY_SECONDS`. Hit and miss
counts go to ``cache_requests_total`` only for lookups Redis answered.

The client is redis-py asyncio on the pool shared with the rate limiter. The
sync inference path reaches it through ``anyio.from_thread``; outside an
AnyIO worker thread (for example a G11 Celery batch task) caching is skipped.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, TypeVar

import anyio.from_thread
from pydantic import ValidationError
from redis.asyncio import ConnectionPool, Redis
from redis.exceptions import RedisError

from api.middleware.monitoring import record_cache_hit, record_cache_miss
from api.models.responses import ModelListResponse, model_list_response
from api.services.model_service import LoadedBundle, ModelService
from api.services.redis_pool import REDIS_RETRY_SECONDS
from api.settings import DEFAULT_CACHE_TTL_SECONDS, CacheSettings

KEY_PREFIX: Final[str] = "ml-api:cache"
# Bump when the cached value layout changes, so old entries are ignored.
KEY_SCHEMA_VERSION: Final[str] = "v1"
RESULT_CACHE: Final[str] = "result"
MODELS_CACHE: Final[str] = "models"

RunResult = tuple[dict[str, Any], float | None, float]
T = TypeVar("T")

_UNAVAILABLE: Final = object()
_logger = logging.getLogger(__name__)


def _sha256_json(value: Any) -> str:
    """Return the SHA-256 hex digest of ``value`` as canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def result_cache_key(
    *,
    image_sha256: str,
    model: str,
    version: str,
    fmt: str,
    options: Mapping[str, Any],
) -> str:
    """Return the Redis key for one inference result.

    Args:
        image_sha256: SHA-256 hex digest of the uploaded image bytes.
        model: Serving bundle name.
        version: Serving bundle version.
        fmt: The version's default format (for example ``fp32``).
        options: Request options passed to the runner.

    Returns:
        The cache key.
    """
    options_digest = _sha256_json(dict(options))
    return (
        f"{KEY_PREFIX}:{RESULT_CACHE}:{KEY_SCHEMA_VERSION}:"
        f"{model}:{version}:{fmt}:{image_sha256}:{options_digest}"
    )


def models_cache_key(service: ModelService) -> str:
    """Return the Redis key for ``service``'s ``GET /api/v1/models`` output.

    The fingerprint covers every input of the response: each bundle's
    ``metadata.json``, loaded and default formats, and the version pins.

    Args:
        service: Startup-loaded model registry.

    Returns:
        The cache key.
    """
    bundles = sorted(
        (
            [
                bundle.name,
                bundle.version,
                bundle.default_format,
                sorted(bundle.sessions),
                bundle.metadata,
            ]
            for bundle in service.bundles
        ),
        key=lambda item: (str(item[0]), str(item[1])),
    )
    fingerprint = _sha256_json(
        {"bundles": bundles, "pins": service.settings.version_pins}
    )
    return f"{KEY_PREFIX}:{MODELS_CACHE}:{KEY_SCHEMA_VERSION}:{fingerprint}"


def _decode_run_result(value: Any) -> RunResult | None:
    """Return a cached ``(prediction, confidence, latency_ms)``, or ``None``."""
    if not isinstance(value, dict):
        return None
    prediction = value.get("prediction")
    confidence = value.get("confidence")
    latency_ms = value.get("latency_ms")
    if not isinstance(prediction, dict) or not isinstance(latency_ms, int | float):
        return None
    if confidence is not None and not isinstance(confidence, int | float):
        return None
    return (
        prediction,
        None if confidence is None else float(confidence),
        float(latency_ms),
    )


def _cacheable(prediction: dict[str, Any], bundle: LoadedBundle) -> bool:
    """Return whether a fresh result may be stored under the bundle's key.

    G5 answers from FP32 when INT8 fails and marks the payload ``degraded``.
    Storing that under the INT8 key would serve an FP32 result as INT8 on
    every later hit, so only non-degraded results in the default format are
    stored.
    """
    if prediction.get("degraded"):
        return False
    return prediction.get("format", bundle.default_format) == bundle.default_format


def _decode_model_list(value: Any) -> ModelListResponse | None:
    """Return a cached model list marked ``cached``, or ``None`` if invalid."""
    if not isinstance(value, dict):
        return None
    try:
        return ModelListResponse.model_validate({**value, "cached": True})
    except ValidationError:
        return None


class ResultCache:
    """Result and model-list cache on Redis that never fails a request.

    Args:
        client: Async Redis client, or ``None`` for a disabled cache.
        ttl_seconds: Expiry for every cached entry.
        enabled: ``False`` turns every lookup into a pass-through.

    Attributes:
        ttl_seconds: Expiry for every cached entry, in seconds.
        enabled: Whether the cache reads and writes Redis at all.
        redis_available: ``False`` while Redis is failing. The lifespan
            stores the cache on ``app.state.result_cache`` so G5's health
            check can report this.
    """

    def __init__(
        self,
        client: Redis | None,
        *,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        enabled: bool = True,
    ) -> None:
        """Store the client and settings; no connection is opened here."""
        self._client = client
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled and client is not None
        self.redis_available = True
        self._retry_at = 0.0

    @classmethod
    def from_settings(
        cls, settings: CacheSettings, connection_pool: ConnectionPool
    ) -> ResultCache:
        """Build a cache on the shared Redis pool.

        Args:
            settings: Cache settings from ``ApiSettings.cache``.
            connection_pool: Pool from
                :func:`api.services.redis_pool.create_redis_pool`.

        Returns:
            A cache that uses ``connection_pool`` when enabled.
        """
        return cls(
            Redis(connection_pool=connection_pool),
            ttl_seconds=settings.ttl_seconds,
            enabled=settings.enabled,
        )

    @classmethod
    def disabled(cls) -> ResultCache:
        """Return a cache that never touches Redis."""
        return cls(None, enabled=False)

    def for_upload(
        self, image_bytes: bytes, *, options: Mapping[str, Any]
    ) -> InferenceCacheRequest:
        """Bind this cache to one uploaded image and its request options.

        Args:
            image_bytes: Raw uploaded file bytes.
            options: Keyword arguments the route passes to its runner.

        Returns:
            The request-scoped handle that ``run_inference`` uses.
        """
        return InferenceCacheRequest(
            cache=self,
            image_sha256=hashlib.sha256(image_bytes).hexdigest(),
            options=dict(options),
        )

    async def lookup(
        self, key: str, *, cache: str, decode: Callable[[Any], T | None]
    ) -> T | None:
        """Read and decode ``key``; count a hit or miss if Redis answered.

        Args:
            key: Redis key.
            cache: Metric label, ``result`` or ``models``.
            decode: Turns the JSON value into the caller's type, or
                ``None`` when it is not usable (counted as a miss).

        Returns:
            The decoded value, or ``None`` on a miss, when disabled, or
            when Redis fails.
        """
        raw = await self._call(lambda client: client.get(key))
        if raw is _UNAVAILABLE:
            return None
        value: T | None = None
        if raw is not None:
            try:
                value = decode(json.loads(raw))
            except (TypeError, ValueError):
                value = None
        if value is None:
            record_cache_miss(cache=cache)
        else:
            record_cache_hit(cache=cache)
        return value

    async def store(self, key: str, value: Any) -> None:
        """Write ``value`` as JSON under ``key`` with the configured TTL.

        Args:
            key: Redis key.
            value: JSON-serialisable value.
        """
        if not self.enabled:
            return
        try:
            payload = json.dumps(value, separators=(",", ":"))
        except (TypeError, ValueError):
            _logger.warning("cache value for %s is not JSON; not cached", key)
            return
        await self._call(lambda client: client.set(key, payload, ex=self.ttl_seconds))

    async def model_list(self, service: ModelService) -> ModelListResponse:
        """Return the ``GET /api/v1/models`` body, from the cache when possible.

        Args:
            service: Startup-loaded model registry.

        Returns:
            The model list; ``cached`` is ``True`` on a cache hit.
        """
        if not self.enabled:
            return model_list_response(service.list_models())
        key = models_cache_key(service)
        hit = await self.lookup(key, cache=MODELS_CACHE, decode=_decode_model_list)
        if hit is not None:
            return hit
        response = model_list_response(service.list_models())
        await self.store(key, response.model_dump(mode="json", exclude={"cached"}))
        return response

    def lookup_from_thread(
        self, key: str, *, cache: str, decode: Callable[[Any], T | None]
    ) -> T | None:
        """Run :meth:`lookup` on the event loop from a sync worker thread."""
        return self._from_thread(
            functools.partial(self.lookup, key, cache=cache, decode=decode)
        )

    def store_from_thread(self, key: str, value: Any) -> None:
        """Run :meth:`store` on the event loop from a sync worker thread."""
        self._from_thread(functools.partial(self.store, key, value))

    def _from_thread(self, func: Callable[[], Awaitable[T]]) -> T | None:
        """Call ``func`` on the loop that owns the Redis pool, or skip."""
        if not self.enabled:
            return None
        try:
            return anyio.from_thread.run(func)
        except RuntimeError:
            # Not in an AnyIO worker thread (for example a Celery task), so
            # the event loop that owns the async client is out of reach.
            _logger.debug("cache skipped outside an AnyIO worker thread")
            return None

    async def _call(self, command: Callable[[Redis], Awaitable[Any]]) -> Any:
        """Run one Redis command, or return ``_UNAVAILABLE`` and back off."""
        if self._client is None or not self.enabled:
            return _UNAVAILABLE
        if time.monotonic() < self._retry_at:
            return _UNAVAILABLE
        try:
            result = await command(self._client)
        except (RedisError, OSError) as exc:
            self._retry_at = time.monotonic() + REDIS_RETRY_SECONDS
            if self.redis_available:
                self.redis_available = False
                _logger.warning(
                    "cache Redis unreachable (%s); serving without the cache "
                    "until it recovers",
                    type(exc).__name__,
                )
            return _UNAVAILABLE
        if not self.redis_available:
            self.redis_available = True
            _logger.info("cache Redis reachable again")
        return result


@dataclass(frozen=True)
class InferenceCacheRequest:
    """The result cache bound to one upload and its request options.

    Attributes:
        cache: The process result cache.
        image_sha256: SHA-256 hex digest of the uploaded bytes.
        options: Request options that change the result.
    """

    cache: ResultCache
    image_sha256: str
    options: Mapping[str, Any]

    def key_for(self, bundle: LoadedBundle) -> str:
        """Return the result key for this upload on ``bundle``.

        Args:
            bundle: Bundle resolved for the request.

        Returns:
            The cache key, including the version's default format.
        """
        return result_cache_key(
            image_sha256=self.image_sha256,
            model=bundle.name,
            version=bundle.version,
            fmt=bundle.default_format,
            options=self.options,
        )

    def get_or_run(
        self, bundle: LoadedBundle, run: Callable[[], RunResult]
    ) -> tuple[RunResult, bool]:
        """Return a cached result, or call ``run`` and cache its result.

        Args:
            bundle: Bundle resolved for the request.
            run: Runs inference and returns
                ``(prediction, confidence, latency_ms)``.

        Returns:
            ``(result, cached)``; ``cached`` is ``True`` when ``run`` was
            skipped. A degraded result, or one served in a format other
            than the key's, is returned but not stored.
        """
        if not self.cache.enabled:
            return run(), False
        key = self.key_for(bundle)
        hit = self.cache.lookup_from_thread(
            key, cache=RESULT_CACHE, decode=_decode_run_result
        )
        if hit is not None:
            return hit, True
        result = run()
        prediction, confidence, latency_ms = result
        if not _cacheable(prediction, bundle):
            return result, False
        self.cache.store_from_thread(
            key,
            {
                "prediction": prediction,
                "confidence": confidence,
                "latency_ms": latency_ms,
            },
        )
        return result, False


def run_with_cache(
    cache: InferenceCacheRequest | None,
    bundle: LoadedBundle,
    run: Callable[[], RunResult],
) -> tuple[RunResult, bool]:
    """Run inference through the result cache when one is given.

    Args:
        cache: Request-scoped cache handle, or ``None`` to always run.
        bundle: Bundle resolved for the request.
        run: Runs inference and returns
            ``(prediction, confidence, latency_ms)``.

    Returns:
        ``(result, cached)``.
    """
    if cache is None:
        return run(), False
    return cache.get_or_run(bundle, run)
