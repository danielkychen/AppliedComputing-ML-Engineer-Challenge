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
from redis.asyncio import ConnectionPool

from api.deps import get_database_settings, get_redis_pool
from api.models import examples
from api.models.schemas import HealthResponse, ModelHealthInfo
from api.openapi import json_example, json_examples
from api.services import health_service
from models.db.settings import DatabaseSettings

router = APIRouter(tags=["health"])
RedisPoolDep = Annotated[ConnectionPool, Depends(get_redis_pool)]
DatabaseSettingsDep = Annotated[DatabaseSettings, Depends(get_database_settings)]


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        status.HTTP_200_OK: json_examples(
            {
                "ok": ("Everything serves", examples.HEALTH_OK),
                "degraded": (
                    "A fallback format serves; database and Redis are down",
                    examples.HEALTH_DEGRADED,
                ),
            }
        ),
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": HealthResponse,
            **json_example(
                examples.HEALTH_UNAVAILABLE,
                description="No loaded model can serve",
            ),
        },
    },
)
async def health(
    request: Request,
    response: Response,
    redis_pool: RedisPoolDep,
    database_settings: DatabaseSettingsDep,
) -> HealthResponse:
    """Report model, catalog database and Redis health.

    Answers 200 while anything can serve (``ok`` or ``degraded``) and 503 only
    when no loaded model can, so a degraded instance stays in rotation. Needs
    no API key and is exempt from rate limits.

    The database ping runs in a worker thread and the Redis ping uses the
    shared async pool, both at the same time.
    """
    database, redis = await asyncio.gather(
        asyncio.to_thread(health_service.check_database, database_settings),
        health_service.check_redis(redis_pool),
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
