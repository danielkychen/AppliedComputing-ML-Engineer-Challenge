"""Health report for ``/health``: models, catalog database and Redis.

:class:`DependencyProbe` runs the same database and Redis checks for the
``dependency_up`` gauge on each metrics scrape.

The overall status is:

- ``unavailable`` when models are loaded and none of them can serve;
- ``degraded`` when any model serves a fallback format or cannot serve, or
  the catalog database or Redis is unreachable;
- ``ok`` otherwise.

A disabled catalog database is a deployment choice, not a degradation.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal

import redis.asyncio as redis_asyncio
from redis.exceptions import RedisError

from api.middleware.monitoring import set_dependency_up
from api.services.fallback import ServingStatus, publish_version_state
from api.services.model_service import ModelService
from models.db.session import ping_db
from models.db.settings import DatabaseSettings

logger = logging.getLogger(__name__)

PING_TIMEOUT_SECONDS = 0.5
# Longest a metrics scrape waits for one dependency.
PROBE_TIMEOUT_SECONDS = 1.0

DatabaseState = Literal["ok", "disabled", "unreachable"]
RedisState = Literal["ok", "unreachable"]
OverallStatus = Literal["ok", "degraded", "unavailable"]


@dataclass(frozen=True)
class ModelHealth:
    """Serving status of one model version.

    Attributes:
        model: Bundle name.
        version: Bundle version.
        status: ``ok``, ``degraded`` or ``unavailable``.
        format: Format the next request would use, or ``None``.
        default_format: The version's configured default format.
        retry_after_seconds: Seconds until a breaker turns half-open, when
            the version is unavailable.
        reasons: Why formats are skipped, empty when ``ok``.
    """

    model: str
    version: str
    status: ServingStatus
    format: str | None
    default_format: str
    retry_after_seconds: int | None
    reasons: list[str]


@dataclass(frozen=True)
class HealthReport:
    """Combined health of models, the catalog database and Redis.

    Attributes:
        status: Overall ``ok``, ``degraded`` or ``unavailable``.
        database: ``ok``, ``disabled`` or ``unreachable``.
        redis: ``ok`` or ``unreachable``.
        models: One entry per loaded model version.
        warnings: Human-readable notes on what is degraded.
    """

    status: OverallStatus
    database: DatabaseState
    redis: RedisState
    models: list[ModelHealth]
    warnings: list[str]


def check_database(settings: DatabaseSettings) -> DatabaseState:
    """Ping the catalog database with ``SELECT 1``.

    Args:
        settings: Catalog database settings loaded at startup.

    Returns:
        ``disabled`` when the catalog is off, else ``ok`` or ``unreachable``.
    """
    if not settings.enabled:
        return "disabled"
    try:
        ping_db(settings)
    except Exception as exc:  # noqa: BLE001 — any driver failure is "unreachable"
        logger.warning("Health: catalog database unreachable (%s)", type(exc).__name__)
        return "unreachable"
    return "ok"


async def check_redis(
    pool: redis_asyncio.ConnectionPool, *, timeout: float = PING_TIMEOUT_SECONDS
) -> RedisState:
    """Ping Redis with a short timeout.

    Args:
        pool: The API's shared Redis pool (``app.state.redis_pool``), so
            the health check opens no connections of its own.
        timeout: Overall timeout in seconds.

    Returns:
        ``ok`` or ``unreachable``.
    """
    client = redis_asyncio.Redis(connection_pool=pool)
    try:
        await asyncio.wait_for(client.ping(), timeout=timeout)
    except (RedisError, OSError, TimeoutError) as exc:
        logger.warning("Health: Redis unreachable (%s)", type(exc).__name__)
        return "unreachable"
    finally:
        await client.aclose()
    return "ok"


class DependencyProbe:
    """Refreshes the ``dependency_up`` gauge from the ``/health`` checks.

    A disabled database is never checked, so it has no series and can't raise
    an alert.

    Args:
        database_settings: Catalog database settings loaded at startup.
        redis_pool: The API's shared Redis pool.
    """

    def __init__(
        self,
        database_settings: DatabaseSettings,
        redis_pool: redis_asyncio.ConnectionPool,
    ) -> None:
        """Set up the checks without running them."""
        self._checks: dict[str, Callable[[], Coroutine[Any, Any, str]]] = {
            "redis": lambda: check_redis(redis_pool)
        }
        if database_settings.enabled:
            self._checks["database"] = lambda: asyncio.to_thread(
                check_database, database_settings
            )
        self._running: dict[str, asyncio.Task[str]] = {}

    async def refresh(self, *, timeout: float = PROBE_TIMEOUT_SECONDS) -> None:
        """Check every dependency at once and publish the results.

        Args:
            timeout: Seconds to wait. A dependency that hasn't answered by
                then counts as unreachable.
        """
        await asyncio.gather(*(self._refresh(name, timeout) for name in self._checks))

    async def _refresh(self, name: str, timeout: float) -> None:
        """Check one dependency and publish the result.

        The database check runs in a thread, which can't be cancelled. If it
        outlives the timeout, later scrapes wait for the same check instead of
        blocking one more thread each.
        """
        task = self._running.get(name)
        if task is None or task.done():
            task = asyncio.create_task(self._checks[name]())
            self._running[name] = task
        done, _ = await asyncio.wait({task}, timeout=timeout)
        set_dependency_up(dependency=name, up=bool(done) and task.result() == "ok")


def model_health(service: ModelService | None) -> list[ModelHealth]:
    """Return the serving status of every loaded model version.

    Also refreshes this worker's ``model_version_unavailable`` gauge, so a
    version whose cool-down has passed stops reading as unavailable even
    before its next request.

    Args:
        service: The model registry, or ``None`` before startup loads it.

    Returns:
        One entry per loaded bundle, sorted by name then version.
    """
    if service is None:
        return []
    entries: list[ModelHealth] = []
    for bundle in service.bundles:
        status = publish_version_state(bundle)
        entries.append(
            ModelHealth(
                model=bundle.name,
                version=bundle.version,
                status=status.status,
                format=status.format,
                default_format=bundle.default_format,
                retry_after_seconds=status.retry_after_seconds,
                reasons=status.reasons,
            )
        )
    return entries


def build_health_report(
    *,
    database: DatabaseState,
    redis: RedisState,
    models: list[ModelHealth],
) -> HealthReport:
    """Combine component checks into one report with an overall status.

    Args:
        database: Result of :func:`check_database`.
        redis: Result of :func:`check_redis`.
        models: Result of :func:`model_health`.

    Returns:
        The health report.
    """
    warnings: list[str] = []
    if database == "unreachable":
        warnings.append(
            "catalog database unreachable: inference serves without logging "
            "predictions or replaying idempotent requests"
        )
    if redis == "unreachable":
        warnings.append(
            "redis unreachable: rate limits count per worker in memory and "
            "Redis-backed features are off"
        )
    for entry in models:
        if entry.status == "ok":
            continue
        label = f"{entry.model}/{entry.version}"
        detail = "; ".join(entry.reasons)
        if entry.status == "degraded":
            warnings.append(f"{label} serving fallback format {entry.format}: {detail}")
        else:
            warnings.append(f"{label} unavailable: {detail}")

    if models and all(entry.status == "unavailable" for entry in models):
        status: OverallStatus = "unavailable"
    elif warnings:
        status = "degraded"
    else:
        status = "ok"
    return HealthReport(
        status=status,
        database=database,
        redis=redis,
        models=models,
        warnings=warnings,
    )
