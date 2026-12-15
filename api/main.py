"""FastAPI entrypoint for the catalog API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status

from api.routes import datasets as datasets_routes
from api.routes import inference as inference_routes
from api.routes import models as models_routes
from api.routes import predictions as predictions_routes
from models.db.session import init_db, ping_db, reset_engine
from models.db.settings import load_database_settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize catalog schema on startup when the database is enabled."""
    settings = load_database_settings()
    if settings.enabled:
        reset_engine()
        init_db(settings)
    yield


app = FastAPI(
    title="Applied Computing ML Catalog API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(datasets_routes.router)
app.include_router(models_routes.router)
app.include_router(predictions_routes.router)
app.include_router(inference_routes.router)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness + DB readiness probe.

    Returns ``database=disabled`` when the catalog is off. When enabled,
    pings Postgres/SQLite with ``SELECT 1`` and returns 503 if unreachable so
    Compose/load balancers treat the instance as not ready.
    """
    settings = load_database_settings()
    if not settings.enabled:
        return {"status": "ok", "database": "disabled"}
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
    return {"status": "ok", "database": "ok"}
