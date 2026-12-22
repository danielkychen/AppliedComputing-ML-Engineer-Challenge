"""FastAPI dependencies when startup attached nothing to ``app.state``."""

from __future__ import annotations

from typing import Annotated, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from redis.asyncio import ConnectionPool

from api.deps import (
    get_batch_store,
    get_database_settings,
    get_db_session,
    get_model_service,
    get_redis_pool,
    get_result_cache,
)
from api.services.batch_service import BatchJobStore
from api.services.cache_service import ResultCache
from api.services.model_service import ModelService
from models.db.settings import DatabaseSettings


def _app_without_lifespan() -> FastAPI:
    """An app that uses the shared dependencies but never runs the lifespan."""
    app = FastAPI()

    @app.get("/state")
    def state(
        database: Annotated[DatabaseSettings, Depends(get_database_settings)],
        cache: Annotated[ResultCache, Depends(get_result_cache)],
        pool: Annotated[ConnectionPool, Depends(get_redis_pool)],
        store: Annotated[BatchJobStore, Depends(get_batch_store)],
    ) -> dict[str, Any]:
        return {
            "database_enabled": database.enabled,
            "cache_enabled": cache.enabled,
            "pool_host": pool.connection_kwargs["host"],
            "store_ttl": store.ttl_seconds,
        }

    @app.get("/models")
    def models(service: Annotated[ModelService, Depends(get_model_service)]) -> int:
        return len(service.bundles)

    @app.get("/catalog")
    def catalog(_session: Annotated[Any, Depends(get_db_session)]) -> None:
        return None

    return app


def test_state_dependencies_are_built_once_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://cache.internal:6379/0")
    app = _app_without_lifespan()
    client = TestClient(app)

    body = client.get("/state").json()

    assert body["database_enabled"] is False
    assert body["cache_enabled"] is False, "no startup cache means no caching"
    assert body["pool_host"] == "cache.internal"
    assert body["store_ttl"] > 0
    pool, store = app.state.redis_pool, app.state.batch_store
    client.get("/state")
    assert (app.state.redis_pool, app.state.batch_store) == (pool, store)


def test_disabled_catalog_returns_503() -> None:
    response = TestClient(_app_without_lifespan()).get("/catalog")
    assert response.status_code == 503
    assert "database.enabled is false" in response.json()["detail"]


def test_missing_model_registry_is_a_startup_bug_not_a_404() -> None:
    client = TestClient(_app_without_lifespan(), raise_server_exceptions=True)
    with pytest.raises(RuntimeError, match="ModelService is not loaded"):
        client.get("/models")
