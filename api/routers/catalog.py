"""Catalog HTTP routes for datasets and model records."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
    status,
)
from sqlmodel import Session

from api.deps import get_db_session
from api.middleware.auth import require_api_key
from api.models import examples
from api.models.schemas import DatasetCreate, ModelAliasRequest
from api.openapi import (
    DATABASE_DISABLED,
    KEYED_ERRORS,
    RATE_LIMITED,
    VALIDATION_ERROR,
    ErrorExample,
    error_responses,
    json_example,
)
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
models_router = APIRouter(prefix="/models", tags=["catalog models"])
DbSession = Annotated[Session, Depends(get_db_session)]
DatasetId = Annotated[uuid.UUID, Path(examples=[examples.DATASET_ID])]
ModelId = Annotated[uuid.UUID, Path(examples=[examples.CLASSIFIER_MODEL_ID])]

# Open reads list the 429 because any request with a valid key is counted.
_READ_ERRORS = (RATE_LIMITED, VALIDATION_ERROR, DATABASE_DISABLED)
_WRITE_ERRORS = (*KEYED_ERRORS, VALIDATION_ERROR, DATABASE_DISABLED)
DATASET_EXISTS = ErrorExample.http(
    status.HTTP_409_CONFLICT,
    summary="The slug and version are already registered",
    message=f"Dataset already exists: slug={examples.DATASET_SLUG!r} version='1'",
)
DATASET_NOT_FOUND = ErrorExample.http(
    status.HTTP_404_NOT_FOUND,
    summary="No dataset with this id, or slug and version",
    message=f"Dataset not found: id={examples.DATASET_ID}",
)
MODEL_RECORD_NOT_FOUND = ErrorExample.http(
    status.HTTP_404_NOT_FOUND,
    summary="No catalog model with this id",
    message=f"Model not found: id={examples.CLASSIFIER_MODEL_ID}",
)
ALIAS_REJECTED = ErrorExample.http(
    status.HTTP_422_UNPROCESSABLE_CONTENT,
    name="alias_rejected",
    summary="Unknown alias, retired model, or production_ready without a passing "
    "evaluation",
    message=(
        "Cannot promote to production_ready without a passing evaluation "
        f"for model_id={examples.CLASSIFIER_MODEL_ID}"
    ),
)


@datasets_router.post(
    "",
    response_model=DatasetRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: {
            "model": DatasetRead,
            **json_example(
                examples.DATASET_READ,
                description="The same dataset was already registered",
            ),
        },
        status.HTTP_201_CREATED: json_example(examples.DATASET_READ),
        **error_responses(*_WRITE_ERRORS, DATASET_EXISTS),
    },
)
def register_dataset(
    payload: Annotated[
        DatasetCreate,
        Body(
            openapi_examples={
                "tiny_imagenet": {
                    "summary": "Register Tiny ImageNet",
                    "value": examples.DATASET_CREATE,
                }
            }
        ),
    ],
    session: DbSession,
    response: Response,
) -> DatasetRead:
    """Register a dataset in the operational catalog.

    Returns 201 for a new dataset and 200 when the same slug, version and
    content hash already exist. ``root_uri`` must exist on the API host.
    """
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


@datasets_router.get(
    "",
    response_model=list[DatasetRead],
    responses={
        status.HTTP_200_OK: json_example([examples.DATASET_READ]),
        **error_responses(*_READ_ERRORS),
    },
)
def list_registered_datasets(
    session: DbSession,
    slug: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[DatasetRead]:
    """List registered datasets."""
    rows = list_datasets(session, slug=slug, limit=limit, offset=offset)
    return [DatasetRead.model_validate(r) for r in rows]


@datasets_router.get(
    "/by-slug/{slug}",
    response_model=DatasetRead,
    responses={
        status.HTTP_200_OK: json_example(examples.DATASET_READ),
        **error_responses(*_READ_ERRORS, DATASET_NOT_FOUND),
    },
)
def get_dataset_by_slug(
    slug: Annotated[str, Path(examples=[examples.DATASET_SLUG])],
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


@datasets_router.get(
    "/{dataset_id}",
    response_model=DatasetRead,
    responses={
        status.HTTP_200_OK: json_example(examples.DATASET_READ),
        **error_responses(*_READ_ERRORS, DATASET_NOT_FOUND),
    },
)
def get_dataset(dataset_id: DatasetId, session: DbSession) -> DatasetRead:
    """Fetch a dataset by id."""
    try:
        row = get_dataset_by_id(session, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return DatasetRead.model_validate(row)


@models_router.get(
    "",
    response_model=list[ModelRecordRead],
    responses={
        status.HTTP_200_OK: json_example([examples.MODEL_RECORD_READ]),
        **error_responses(*_READ_ERRORS),
    },
)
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


@models_router.get(
    "/{model_id}",
    response_model=ModelRecordRead,
    responses={
        status.HTTP_200_OK: json_example(examples.MODEL_RECORD_READ),
        **error_responses(*_READ_ERRORS, MODEL_RECORD_NOT_FOUND),
    },
)
def get_model(model_id: ModelId, session: DbSession) -> ModelRecordRead:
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
    responses={
        status.HTTP_200_OK: json_example(
            {**examples.MODEL_RECORD_READ, **examples.MODEL_ALIAS_REQUEST}
        ),
        **error_responses(*_WRITE_ERRORS, MODEL_RECORD_NOT_FOUND, ALIAS_REJECTED),
    },
)
def set_model_alias(
    model_id: ModelId,
    body: Annotated[
        ModelAliasRequest,
        Body(
            openapi_examples={
                "challenger": {
                    "summary": "Move the challenger alias to this model",
                    "value": examples.MODEL_ALIAS_REQUEST,
                }
            }
        ),
    ],
    session: DbSession,
) -> ModelRecordRead:
    """Set a catalog alias (Postgres source of truth).

    The alias moves from any other model with the same name. Setting
    ``production_ready`` requires a passing evaluation.
    """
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
    responses={
        status.HTTP_200_OK: json_example(
            {**examples.MODEL_RECORD_READ, "status": "retired", "alias": None}
        ),
        **error_responses(*_WRITE_ERRORS, MODEL_RECORD_NOT_FOUND),
    },
)
def retire_registered_model(
    model_id: ModelId,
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
