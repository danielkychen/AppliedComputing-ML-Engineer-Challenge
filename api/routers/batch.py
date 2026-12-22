"""Batch inference routes: ``POST /api/v1/batch`` and ``GET /api/v1/batch/{id}``.

Batches of up to ``BATCH_INLINE_MAX_IMAGES`` images run inside the request
and return 200 with every result. Larger batches are stored in Redis and
queued for the Celery worker (:mod:`api.worker`); the response is 202 with a
job id, and ``GET /api/v1/batch/{job_id}`` returns status, progress and
results until they expire.
"""

from __future__ import annotations

import io
import mimetypes
import uuid
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal

import redis
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Path,
    Request,
    Response,
    UploadFile,
    status,
)
from kombu.exceptions import OperationalError as BrokerError
from sqlmodel import Session

from api.deps import (
    get_batch_store,
    get_db_session,
    get_model_service,
    get_settings,
)
from api.exceptions import BatchUnavailable, InvalidImage, JobNotFound
from api.middleware.auth import require_api_key
from api.middleware.monitoring import set_batch_queue_depth
from api.models import examples
from api.models.batch import BatchJobResponse
from api.models.forms import (
    ClassifierNameField,
    ConfField,
    IouField,
    LegacyNameField,
    ModelIdField,
    TopKField,
    VersionField,
)
from api.openapi import (
    BAD_ZIP,
    BATCH_COUNT,
    BATCH_TOO_LARGE,
    BATCH_UNAVAILABLE,
    DATABASE_DISABLED,
    JOB_NOT_FOUND,
    KEYED_ERRORS,
    MODEL_NOT_FOUND,
    VALIDATION_ERROR,
    error_responses,
    json_example,
)
from api.services.batch_service import (
    BATCH_QUEUE_NAME,
    BatchInput,
    BatchJobSpec,
    BatchJobStore,
    process_batch_item,
    summarize_job,
)
from api.services.inference_service import (
    ModelKind,
    merge_model_name,
    require_catalog_for_bundle,
    resolve_serving_bundle,
)
from api.services.model_service import ModelService
from api.settings import ApiSettings
from api.utils.logging import get_request_id
from api.utils.validators import (
    UploadLimits,
    normalize_content_type,
    validate_batch_limits,
)
from api.worker import run_batch_job

router = APIRouter(tags=["batch"])
DbSession = Annotated[Session, Depends(get_db_session)]
ServingRegistry = Annotated[ModelService, Depends(get_model_service)]
ApiSettingsDep = Annotated[ApiSettings, Depends(get_settings)]
BatchStore = Annotated[BatchJobStore, Depends(get_batch_store)]

ZIP_CONTENT_TYPES = frozenset(
    {"application/zip", "application/x-zip-compressed", "application/x-zip"}
)
_READ_CHUNK = 1024 * 64


def _read_capped(upload: UploadFile, cap: int) -> bytes:
    """Read at most ``cap + 1`` bytes so callers can detect an overflow."""
    chunks: list[bytes] = []
    size = 0
    while size <= cap:
        chunk = upload.file.read(min(_READ_CHUNK, cap + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _is_zip(upload: UploadFile) -> bool:
    """Return whether an upload is a zip archive of images."""
    content_type = normalize_content_type(upload.content_type)
    filename = (upload.filename or "").lower()
    return content_type in ZIP_CONTENT_TYPES or filename.endswith(".zip")


def _iter_zip_images(
    data: bytes,
    *,
    budget: int,
) -> Iterator[tuple[str, str, bytes]]:
    """Yield ``(name, content_type, bytes)`` for each file in a zip archive.

    Directories, macOS metadata and hidden files are skipped. Each entry is
    read with a cap of ``budget + 1`` bytes, whatever size it declares, so a
    zip bomb cannot expand past the batch byte limit.

    Raises:
        InvalidImage: The archive is corrupt, encrypted or uses an
            unsupported compression method.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                name = info.filename
                base = name.rsplit("/", 1)[-1]
                if info.is_dir() or name.startswith("__MACOSX/") or not base:
                    continue
                if base.startswith("."):
                    continue
                content_type = mimetypes.guess_type(base)[0] or ""
                with archive.open(info) as entry:
                    payload = entry.read(max(budget, 0) + 1)
                yield name, content_type, payload
                budget -= len(payload)
    except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError) as exc:
        raise InvalidImage(f"Upload is not a readable zip archive: {exc}") from exc


def collect_batch_inputs(
    files: Sequence[UploadFile],
    *,
    limits: UploadLimits,
) -> list[BatchInput]:
    """Read uploads (images or zip archives) into batch inputs.

    Reading stops as soon as the batch passes its image count or byte limit.
    Per-image checks (type, size, decode) run later, per item, so one bad
    image fails only its own item.

    Args:
        files: Multipart file parts.
        limits: Upload and batch limits from settings.

    Returns:
        Images in upload order, zip entries in archive order.

    Raises:
        InvalidRequest: 400 for no images or too many, 413 when the batch
            exceeds ``API_MAX_BATCH_BYTES`` (from ``validate_batch_limits``).
        InvalidImage: A zip archive cannot be read.
    """
    inputs: list[BatchInput] = []
    total = 0

    def over_limits() -> bool:
        return len(inputs) > limits.max_batch_images or total > limits.max_batch_bytes

    for upload in files:
        remaining = limits.max_batch_bytes - total
        data = _read_capped(upload, remaining)
        if _is_zip(upload):
            if len(data) > remaining:
                total += len(data)
                break
            for name, content_type, payload in _iter_zip_images(
                data, budget=limits.max_batch_bytes - total
            ):
                inputs.append(BatchInput(name, content_type, payload))
                total += len(payload)
                if over_limits():
                    break
        else:
            content_type = normalize_content_type(upload.content_type)
            inputs.append(BatchInput(upload.filename, content_type, data))
            total += len(data)
        if over_limits():
            break
    validate_batch_limits(image_count=len(inputs), total_bytes=total, limits=limits)
    return inputs


def _refresh_queue_depth(store: BatchJobStore) -> None:
    """Update the ``batch_queue_depth`` gauge; skip it if Redis fails."""
    try:
        set_batch_queue_depth(depth=store.queue_depth(), queue=BATCH_QUEUE_NAME)
    except redis.RedisError:
        pass


@router.post(
    "/batch",
    response_model=BatchJobResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: json_example(
            examples.BATCH_INLINE_RESPONSE,
            description="Small batch processed inline; every result is in items",
        ),
        status.HTTP_202_ACCEPTED: {
            "model": BatchJobResponse,
            **json_example(
                examples.BATCH_QUEUED_RESPONSE,
                description=(
                    "Batch queued; poll GET /api/v1/batch/{job_id} "
                    "(also in the Location header)"
                ),
            ),
        },
        **error_responses(
            *KEYED_ERRORS,
            BATCH_COUNT,
            BAD_ZIP,
            BATCH_TOO_LARGE,
            MODEL_NOT_FOUND,
            VALIDATION_ERROR,
            BATCH_UNAVAILABLE,
            DATABASE_DISABLED,
        ),
    },
)
def submit_batch(
    request: Request,
    response: Response,
    session: DbSession,
    service: ServingRegistry,
    settings: ApiSettingsDep,
    store: BatchStore,
    files: Annotated[
        list[UploadFile],
        File(description="Images, or zip archives of images, in batch order"),
    ],
    task: Annotated[
        Literal["classify", "detect"],
        Form(description="Run every image through classify or detect"),
    ],
    model_id: ModelIdField = None,
    model: ClassifierNameField = None,
    name: LegacyNameField = None,
    version: VersionField = None,
    top_k: TopKField = 5,
    conf: ConfField = 0.25,
    iou: IouField = 0.45,
) -> BatchJobResponse:
    """Run a batch of images through one model, inline or on the worker.

    Batches of up to ``BATCH_INLINE_MAX_IMAGES`` images (default 8) run in the
    request and return 200 with every result. Larger batches return 202 with
    a job id; poll ``GET /api/v1/batch/{job_id}``. One bad image fails only its
    own item.
    """
    limits = settings.upload_limits
    inputs = collect_batch_inputs(files, limits=limits)
    model_kind: ModelKind = (
        "classification" if task == "classify" else "object_detection"
    )
    bundle = resolve_serving_bundle(
        service,
        model_kind=model_kind,
        model_id=model_id,
        name=merge_model_name(model=model, name=name),
        version=version,
    )
    require_catalog_for_bundle(session, bundle)
    options: dict[str, float] = (
        {"top_k": top_k} if task == "classify" else {"conf": conf, "iou": iou}
    )
    spec = BatchJobSpec(
        task=task,
        model_name=bundle.name,
        model_version=bundle.version,
        options=options,
    )
    job_id = str(uuid.uuid4())

    if len(inputs) <= settings.batch.inline_max_images:
        created_at = datetime.now(UTC)
        items = [
            process_batch_item(
                session=session,
                service=service,
                spec=spec,
                item=item,
                index=index,
                limits=limits,
                job_id=job_id,
                request=request,
            )
            for index, item in enumerate(inputs)
        ]
        return summarize_job(
            job_id=job_id,
            spec=spec,
            mode="inline",
            status="completed",
            total=len(inputs),
            items=items,
            created_at=created_at,
            updated_at=datetime.now(UTC),
        )

    try:
        job = store.create_job(job_id=job_id, spec=spec, inputs=inputs)
    except redis.RedisError as exc:
        raise BatchUnavailable("Batch job store is unavailable") from exc
    try:
        run_batch_job.apply_async(
            args=[job_id],
            kwargs={"correlation_id": get_request_id()},
            task_id=job_id,
        )
    except (BrokerError, redis.RedisError) as exc:
        try:
            store.discard_job(job_id)
        except redis.RedisError:
            pass
        raise BatchUnavailable("Batch queue is unavailable") from exc
    _refresh_queue_depth(store)
    response.status_code = status.HTTP_202_ACCEPTED
    response.headers["Location"] = str(request.url_for("get_batch", job_id=job_id))
    try:
        return store.get_job(job_id) or job
    except redis.RedisError:
        return job


@router.get(
    "/batch/{job_id}",
    name="get_batch",
    response_model=BatchJobResponse,
    dependencies=[Depends(require_api_key)],
    responses={
        status.HTTP_200_OK: json_example(examples.BATCH_RUNNING_RESPONSE),
        **error_responses(
            *KEYED_ERRORS, JOB_NOT_FOUND, VALIDATION_ERROR, BATCH_UNAVAILABLE
        ),
    },
)
def get_batch(
    job_id: Annotated[
        str,
        Path(description="Job id from POST /api/v1/batch", examples=[examples.JOB_ID]),
    ],
    store: BatchStore,
) -> BatchJobResponse:
    """Return a queued batch job's status, progress and results.

    Results stay in Redis for ``BATCH_RESULT_TTL_SECONDS``; after that the job
    returns 404.
    """
    try:
        job = store.get_job(job_id)
    except redis.RedisError as exc:
        raise BatchUnavailable("Batch job store is unavailable") from exc
    _refresh_queue_depth(store)
    if job is None:
        raise JobNotFound(f"Batch job {job_id!r} was not found or has expired")
    return job
