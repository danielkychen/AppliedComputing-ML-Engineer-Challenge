"""Catalog HTTP routes for datasets and model records."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlmodel import Session

from api.deps import get_db_session
from api.middleware.auth import require_api_key
from api.models.schemas import DatasetCreate, ModelAliasRequest
from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetHashMismatchError,
    DatasetNotFoundError,
    create_dataset_with_status,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.repositories.evaluations import (
    EvaluationRequiredError,
    require_passing_evaluation,
)
from models.db.repositories.models import (
    ModelAliasError,
    ModelNotFoundError,
    get_model_by_id,
    list_models,
    retire_model,
    set_alias,
)
from models.db.tables.datasets import DatasetRead
from models.db.tables.models import ModelRecordRead

router = APIRouter()
datasets_router = APIRouter(prefix="/datasets", tags=["datasets"])
models_router = APIRouter(prefix="/models", tags=["models"])
DbSession = Annotated[Session, Depends(get_db_session)]


@datasets_router.post(
    "",
    response_model=DatasetRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def register_dataset(
    payload: DatasetCreate, session: DbSession, response: Response
) -> DatasetRead:
    """Register a dataset in the operational catalog."""
    try:
        result = create_dataset_with_status(session, payload)
    except DatasetAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DatasetHashMismatchError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if not result.created:
        response.status_code = status.HTTP_200_OK
    return DatasetRead.model_validate(result.row)


@datasets_router.get("", response_model=list[DatasetRead])
def list_registered_datasets(
    session: DbSession,
    slug: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[DatasetRead]:
    """List registered datasets."""
    rows = list_datasets(session, slug=slug, limit=limit, offset=offset)
    return [DatasetRead.model_validate(r) for r in rows]


@datasets_router.get("/by-slug/{slug}", response_model=DatasetRead)
def get_dataset_by_slug(
    slug: str,
    session: DbSession,
    version: str = Query(default="1"),
) -> DatasetRead:
    """Fetch a dataset by slug and version."""
    try:
        row = get_dataset_by_slug_version(session, slug, version)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return DatasetRead.model_validate(row)


@datasets_router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: uuid.UUID, session: DbSession) -> DatasetRead:
    """Fetch a dataset by id."""
    try:
        row = get_dataset_by_id(session, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return DatasetRead.model_validate(row)


@models_router.get("", response_model=list[ModelRecordRead])
def list_registered_models(
    session: DbSession,
    name: str | None = Query(default=None),
    status_filter: str | None = Query(default="active", alias="status"),
    alias: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[ModelRecordRead]:
    """List registered model records."""
    try:
        rows = list_models(
            session,
            name=name,
            status=status_filter,
            alias=alias,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return [ModelRecordRead.model_validate(r) for r in rows]


@models_router.get("/{model_id}", response_model=ModelRecordRead)
def get_model(model_id: uuid.UUID, session: DbSession) -> ModelRecordRead:
    """Fetch a model by id."""
    try:
        row = get_model_by_id(session, model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)


@models_router.post(
    "/{model_id}/alias",
    response_model=ModelRecordRead,
    dependencies=[Depends(require_api_key)],
)
def set_model_alias(
    model_id: uuid.UUID,
    body: ModelAliasRequest,
    session: DbSession,
) -> ModelRecordRead:
    """Set a catalog alias (Postgres source of truth)."""
    try:
        get_model_by_id(session, model_id)
        if body.alias == "production_ready":
            require_passing_evaluation(session, model_id)
        row = set_alias(session, model_id, body.alias)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (ModelAliasError, EvaluationRequiredError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)


@models_router.post(
    "/{model_id}/retire",
    response_model=ModelRecordRead,
    dependencies=[Depends(require_api_key)],
)
def retire_registered_model(
    model_id: uuid.UUID,
    session: DbSession,
) -> ModelRecordRead:
    """Retire a model record and clear its alias."""
    try:
        row = retire_model(session, model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)


router.include_router(datasets_router)
router.include_router(models_router)
