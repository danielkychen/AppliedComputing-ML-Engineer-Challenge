"""FastAPI entrypoint for the catalog API."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status

from api.exceptions import register_exception_handlers
from api.middleware.monitoring import attach_metrics, mark_worker_dead
from api.middleware.rate_limit import RateLimitMiddleware
from api.middleware.request_logging import RequestLoggingMiddleware
from api.models.schemas import HealthResponse
from api.routers import batch as batch_routes
from api.routers import catalog as catalog_routes
from api.routers import classification as classification_routes
from api.routers import detection as detection_routes
from api.routers import models as models_routes
from api.routers import predictions as predictions_routes
from api.services.batch_service import batch_store_from_settings
from api.services.model_service import ModelService
from api.settings import load_api_settings
from api.utils.logging import setup_logging
from api.utils.validators import configure_pillow_limits
from models.db.session import init_db, ping_db, reset_engine
from models.db.settings import load_database_settings

API_V1_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize settings, catalog schema, ONNX bundles, and JSON logging."""
    database_settings = load_database_settings()
    api_settings = load_api_settings()
    app.state.database_settings = database_settings
    app.state.settings = api_settings
    if database_settings.enabled:
        reset_engine()
        init_db(database_settings)
    configure_pillow_limits(api_settings.upload_limits)
    service = ModelService(api_settings.serving)
    service.load_all(api_settings.serving)
    app.state.model_service = service
    app.state.batch_store = batch_store_from_settings(api_settings)
    # Configure after migrations so Alembic ``fileConfig`` cannot disable
    # ``api.access``, and after pytest capture has replaced ``sys.stdout``.
    setup_logging()
    yield
    mark_worker_dead()


app = FastAPI(
    title="Applied Computing ML Catalog API",
    version="0.1.0",
    lifespan=lifespan,
)
register_exception_handlers(app)
# Last added runs outermost: request logging wraps rate limits and routes.
app.add_middleware(RateLimitMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.include_router(classification_routes.router, prefix=API_V1_PREFIX)
app.include_router(detection_routes.router, prefix=API_V1_PREFIX)
app.include_router(models_routes.router, prefix=API_V1_PREFIX)
app.include_router(batch_routes.router, prefix=API_V1_PREFIX)
app.include_router(catalog_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
app.include_router(predictions_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
attach_metrics(app, path=f"{API_V1_PREFIX}/metrics")


def health(request: Request) -> HealthResponse:
    """Liveness + DB readiness probe.

    Returns ``database=disabled`` when the catalog is off. When enabled,
    pings Postgres/SQLite with ``SELECT 1`` and returns 503 if unreachable so
    Compose/load balancers treat the instance as not ready.

    Args:
        request: Current request used to read startup database settings.
    """
    from api.deps import get_database_settings

    settings = get_database_settings(request)
    if not settings.enabled:
        return HealthResponse(status="ok", database="disabled")
    try:
        ping_db(settings)
    except Exception as exc:  # noqa: BLE001 — surface any driver failure as 503
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "degraded",
                "database": "unreachable",
                "error": str(exc.__class__.__name__),
            },
        ) from exc
    return HealthResponse(status="ok", database="ok")


app.add_api_route(
    "/health",
    health,
    methods=["GET"],
    response_model=HealthResponse,
)
app.add_api_route(
    f"{API_V1_PREFIX}/health",
    health,
    methods=["GET"],
    response_model=HealthResponse,
)
