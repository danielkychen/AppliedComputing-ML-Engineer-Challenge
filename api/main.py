"""FastAPI entrypoint for the catalog API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.exceptions import register_exception_handlers
from api.middleware.monitoring import (
    attach_metrics,
    init_prediction_log_failures,
    mark_worker_dead,
)
from api.middleware.rate_limit import RateLimitMiddleware
from api.middleware.request_logging import RequestLoggingMiddleware
from api.openapi import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    INTERNAL_ERROR,
    TAGS_METADATA,
    error_responses,
)
from api.routers import batch as batch_routes
from api.routers import catalog as catalog_routes
from api.routers import classification as classification_routes
from api.routers import detection as detection_routes
from api.routers import health as health_routes
from api.routers import models as models_routes
from api.routers import predictions as predictions_routes
from api.routers import similarity as similarity_routes
from api.services.batch_service import batch_store_from_settings
from api.services.cache_service import ResultCache
from api.services.health_service import DependencyProbe
from api.services.inference_service import resolve_catalog_rows
from api.services.model_service import ModelService
from api.services.redis_pool import create_redis_pool
from api.settings import load_api_settings
from api.utils.logging import setup_logging
from api.utils.validators import configure_pillow_limits
from models.db.migrate import require_schema_at_head
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings

API_V1_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize settings, catalog schema, ONNX bundles, Redis and logging."""
    database_settings = load_database_settings()
    api_settings = load_api_settings()
    app.state.database_settings = database_settings
    app.state.settings = api_settings
    if database_settings.enabled:
        reset_engine()
        if database_settings.migrate_on_startup:
            init_db(database_settings)
        else:
            require_schema_at_head(database_settings)
    configure_pillow_limits(api_settings.upload_limits)
    service = ModelService(api_settings.serving)
    service.load_all(api_settings.serving)
    if database_settings.enabled:
        # Read catalog rows once so inference survives a database outage.
        with get_session(database_settings) as session:
            resolve_catalog_rows(session, service.bundles)
        init_prediction_log_failures(bundle.name for bundle in service.bundles)
    app.state.model_service = service
    app.state.batch_store = batch_store_from_settings(api_settings)
    # One Redis pool for the rate limiter, the result cache and the checks.
    redis_pool = create_redis_pool(api_settings.redis_url)
    app.state.redis_pool = redis_pool
    app.state.dependency_probe = DependencyProbe(database_settings, redis_pool)
    app.state.result_cache = ResultCache.from_settings(api_settings.cache, redis_pool)
    # Configure after migrations so Alembic ``fileConfig`` cannot disable
    # ``api.access``, and after pytest capture has replaced ``sys.stdout``.
    setup_logging()
    yield
    mark_worker_dead()
    await redis_pool.disconnect()


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    openapi_tags=TAGS_METADATA,
    # Every route can fail unexpectedly; the exception handler answers
    # with this body.
    responses=error_responses(INTERNAL_ERROR),
    lifespan=lifespan,
)
register_exception_handlers(app)
# Last added runs outermost: request logging wraps rate limits and routes.
app.add_middleware(RateLimitMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(health_routes.router)
app.include_router(health_routes.router, prefix=API_V1_PREFIX)
app.include_router(classification_routes.router, prefix=API_V1_PREFIX)
app.include_router(detection_routes.router, prefix=API_V1_PREFIX)
app.include_router(similarity_routes.router, prefix=API_V1_PREFIX)
app.include_router(models_routes.router, prefix=API_V1_PREFIX)
app.include_router(batch_routes.router, prefix=API_V1_PREFIX)
app.include_router(catalog_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
app.include_router(predictions_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
attach_metrics(app, path=f"{API_V1_PREFIX}/metrics")
