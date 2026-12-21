"""FastAPI entrypoint for the catalog API."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from api.exceptions import register_exception_handlers
from api.middleware.monitoring import attach_metrics, mark_worker_dead
from api.middleware.rate_limit import RateLimitMiddleware
from api.middleware.request_logging import RequestLoggingMiddleware
from api.models.schemas import HealthResponse
from api.routers import catalog as catalog_routes
from api.routers import classification as classification_routes
from api.routers import detection as detection_routes
from api.routers import predictions as predictions_routes
from api.services.model_service import ModelService
from api.utils.logging import setup_logging
from api.utils.validators import configure_pillow_limits
from models.db.session import init_db, ping_db, reset_engine
from models.db.settings import load_database_settings

API_V1_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize catalog schema, ONNX bundles, and JSON logging."""
    settings = load_database_settings()
    if settings.enabled:
        reset_engine()
        init_db(settings)
    configure_pillow_limits()
    service = ModelService()
    service.load_all()
    app.state.model_service = service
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
app.include_router(catalog_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
app.include_router(predictions_routes.router, prefix=f"{API_V1_PREFIX}/catalog")
attach_metrics(app, path=f"{API_V1_PREFIX}/metrics")


def health() -> HealthResponse:
    """Liveness + DB readiness probe.

    Returns ``database=disabled`` when the catalog is off. When enabled,
    pings Postgres/SQLite with ``SELECT 1`` and returns 503 if unreachable so
    Compose/load balancers treat the instance as not ready.
    """
    settings = load_database_settings()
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
