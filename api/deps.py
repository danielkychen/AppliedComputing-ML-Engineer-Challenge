"""FastAPI dependencies for settings, database sessions, models and the cache."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from fastapi import HTTPException, Request, status
from redis.asyncio import ConnectionPool
from sqlmodel import Session

from api.services.batch_service import BatchJobStore, batch_store_from_settings
from api.services.cache_service import ResultCache
from api.services.model_service import ModelService
from api.services.redis_pool import create_redis_pool
from api.settings import ApiSettings, load_api_settings
from models.db.session import get_engine
from models.db.settings import DatabaseSettings, load_database_settings


def resolve_api_settings(app: Any) -> ApiSettings:
    """Return API settings for ``app``, honouring dependency overrides.

    Args:
        app: FastAPI application.

    Returns:
        Settings stored on ``app.state``, a test override, or a freshly
        loaded copy when startup has not attached settings yet.
    """
    override = getattr(app, "dependency_overrides", {}).get(get_settings)
    if callable(override):
        return override()
    settings = getattr(app.state, "settings", None)
    if settings is None:
        settings = load_api_settings()
        app.state.settings = settings
    return settings


def get_settings(request: Request) -> ApiSettings:
    """Return API settings loaded at startup.

    Args:
        request: Current request; settings live on ``app.state``.

    Returns:
        The process ``ApiSettings`` instance.
    """
    return resolve_api_settings(request.app)


def get_database_settings(request: Request) -> DatabaseSettings:
    """Return catalog database settings loaded at startup.

    Args:
        request: Current request; database settings live on ``app.state``.

    Returns:
        Resolved ``DatabaseSettings``.
    """
    settings = getattr(request.app.state, "database_settings", None)
    if settings is None:
        settings = load_database_settings()
        request.app.state.database_settings = settings
    return settings


def get_db_session(request: Request) -> Iterator[Session]:
    """Yield a request-scoped SQLModel session when the catalog DB is enabled.

    Args:
        request: Current request used to read startup database settings.
    """
    settings = get_database_settings(request)
    if not settings.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database.enabled is false; catalog API disabled",
        )
    engine = get_engine(settings)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()


def get_model_service(request: Request) -> ModelService:
    """Return the process-wide ONNX model registry from app state.

    Args:
        request: Current request; the registry is stored on ``app.state``.

    Returns:
        The ``ModelService`` loaded during application startup.

    Raises:
        RuntimeError: Startup did not attach a registry to ``app.state``.
    """
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        raise RuntimeError("ModelService is not loaded on app.state")
    return service


def get_batch_store(request: Request) -> BatchJobStore:
    """Return the Redis batch job store (G11) from app state.

    Args:
        request: Current request; the store is created at startup.

    Returns:
        The process ``BatchJobStore``, built from settings when startup did
        not attach one.
    """
    store = getattr(request.app.state, "batch_store", None)
    if store is None:
        store = batch_store_from_settings(resolve_api_settings(request.app))
        request.app.state.batch_store = store
    return store


def get_result_cache(request: Request) -> ResultCache:
    """Return the process result cache from app state (G10).

    Args:
        request: Current request; the lifespan stores the cache on
            ``app.state``.

    Returns:
        The startup cache, or a disabled one when startup attached none.
    """
    cache = getattr(request.app.state, "result_cache", None)
    if cache is None:
        return ResultCache.disabled()
    return cache


def get_redis_pool(request: Request) -> ConnectionPool:
    """Return the API's shared async Redis pool (G10).

    Args:
        request: Current request; the lifespan stores the pool on
            ``app.state``.

    Returns:
        The startup pool, created from ``REDIS_URL`` and stored when startup
        attached none.
    """
    pool = getattr(request.app.state, "redis_pool", None)
    if pool is None:
        pool = create_redis_pool(resolve_api_settings(request.app).redis_url)
        request.app.state.redis_pool = pool
    return pool
