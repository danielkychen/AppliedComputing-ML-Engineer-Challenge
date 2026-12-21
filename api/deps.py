"""FastAPI dependencies for database sessions and the model registry."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import HTTPException, Request, status
from sqlmodel import Session

from api.services.model_service import ModelService
from models.db.session import get_engine
from models.db.settings import load_database_settings


def get_db_session() -> Iterator[Session]:
    """Yield a request-scoped SQLModel session when the catalog DB is enabled."""
    settings = load_database_settings()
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
