"""Health route: ``GET /health`` and ``GET /api/v1/health`` (G5).

Reports each model version as ``ok``, ``degraded`` or ``unavailable``, plus
whether the catalog database and Redis are reachable. It answers 200 while
anything can serve, and 503 only when no loaded model can, so a degraded
instance stays behind the load balancer.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status

from api.deps import get_database_settings, get_settings
from api.models.schemas import HealthResponse, ModelHealthInfo
from api.services import health_service
from api.settings import ApiSettings
from models.db.settings import DatabaseSettings

router = APIRouter(tags=["health"])
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
DatabaseSettingsDep = Annotated[DatabaseSettings, Depends(get_database_settings)]


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
async def health(
    request: Request,
    response: Response,
    settings: ApiSettingsDep,
    database_settings: DatabaseSettingsDep,
) -> HealthResponse:
    """Report model, catalog database and Redis health.

    The database ping runs in a worker thread and the Redis ping uses the
    async client, both at the same time.
    """
    database, redis = await asyncio.gather(
        asyncio.to_thread(health_service.check_database, database_settings),
        health_service.check_redis(settings.redis_url),
    )
    report = health_service.build_health_report(
        database=database,
        redis=redis,
        models=health_service.model_health(
            getattr(request.app.state, "model_service", None)
        ),
    )
    if report.status == "unavailable":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status=report.status,
        database=report.database,
        redis=report.redis,
        models=[ModelHealthInfo(**asdict(entry)) for entry in report.models],
        warnings=report.warnings,
    )
