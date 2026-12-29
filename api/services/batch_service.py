"""Batch job store and per-image processing for ``/api/v1/batch``.

Each image goes through :func:`api.services.inference_service.run_inference`,
the same flow as ``/classify`` and ``/detect``, so prediction rows, metrics
and errors match the single-image routes. Rows carry the batch ``job_id`` and
``source="batch"``.

Queued jobs keep their inputs, progress and results in Redis under
``batch:job:<id>*`` keys that expire after ``BATCH_RESULT_TTL_SECONDS``. The
Celery worker (:mod:`api.worker`) reads the inputs, records one result per
image, and deletes the inputs when the job finishes. Results are recorded per
image index, so a redelivered task skips images that already have a result;
each prediction row also has the idempotency key ``batch:<job id>:<index>``,
so an image whose row was committed but whose result was not recorded is
replayed rather than logged twice.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

import redis
from sqlmodel import Session

from api.exceptions import APIError
from api.models.batch import (
    BatchItemError,
    BatchItemResult,
    BatchJobResponse,
    BatchJobStatus,
    BatchTask,
)
from api.services.inference_service import (
    InferenceRunner,
    ModelKind,
    RequestWithState,
    run_classify,
    run_detect,
    run_inference,
)
from api.services.model_service import ModelService
from api.settings import ApiSettings
from api.utils.image_processing import decode_rgb_image
from api.utils.validators import UploadLimits

logger = logging.getLogger(__name__)

_KEY_PREFIX = "batch:job:"
_QUEUED_KEY = "batch:queued"
_JOB_STATUSES = frozenset({"queued", "running", "completed", "failed"})
_TERMINAL_STATUSES = frozenset({"completed", "failed"})

_TASK_TO_MODEL_KIND: dict[str, ModelKind] = {
    "classify": "classification",
    "detect": "object_detection",
}


@dataclass(frozen=True)
class BatchInput:
    """One uploaded image waiting to be processed."""

    filename: str | None
    content_type: str
    data: bytes


@dataclass(frozen=True)
class BatchJobSpec:
    """What every image in a batch runs against.

    Attributes:
        task: ``classify`` or ``detect``.
        model_name: Bundle name resolved when the batch was submitted.
        model_version: Bundle version resolved when the batch was submitted.
        options: Task options (``top_k`` or ``conf`` and ``iou``).
    """

    task: BatchTask
    model_name: str
    model_version: str
    options: dict[str, float] = field(default_factory=dict)

    @property
    def model_kind(self) -> ModelKind:
        """Return the serving bundle task for :attr:`task`."""
        return _TASK_TO_MODEL_KIND[self.task]

    def runner(self) -> InferenceRunner:
        """Return the ONNX runner for this task with its options bound."""
        if self.task == "classify":
            top_k = int(self.options.get("top_k", 5))
            return lambda bundle, image: run_classify(bundle, image, top_k=top_k)
        conf = float(self.options.get("conf", 0.25))
        iou = float(self.options.get("iou", 0.45))
        return lambda bundle, image: run_detect(bundle, image, conf=conf, iou=iou)


def _utc_now() -> datetime:
    """Return the current UTC time."""
    return datetime.now(UTC)


def _error_for(exc: Exception) -> BatchItemError:
    """Map an exception raised for one image to a per-item error."""
    if isinstance(exc, APIError):
        return BatchItemError(code=exc.code, message=exc.message)
    return BatchItemError(code="internal_error", message="An unexpected error occurred")


def batch_item_idempotency_key(job_id: str, index: int) -> str:
    """Return the idempotency key stored on one batch image's prediction row.

    A task redelivered after a crash between the row commit and the Redis
    result write replays the stored row instead of inserting a second one.

    Args:
        job_id: Batch job id.
        index: Zero-based image position.
    """
    return f"batch:{job_id}:{index}"


def process_batch_item(
    *,
    session: Session,
    service: ModelService,
    spec: BatchJobSpec,
    item: BatchInput,
    index: int,
    limits: UploadLimits,
    job_id: str,
    request: RequestWithState | None = None,
) -> BatchItemResult:
    """Decode and run one batch image; report failures on the item.

    A bad image, or a failure while running it, fails only this item. The
    session is rolled back after a failure so the next image starts clean.

    Args:
        session: Open catalog session.
        service: Loaded ONNX model registry.
        spec: Task, model and options shared by the batch.
        item: The image to process.
        index: Zero-based position in the batch.
        limits: Upload limits for decoding.
        job_id: Batch job id stored on the prediction row.
        request: Current HTTP request for inline batches, ``None`` in the worker.

    Returns:
        The item's result or error.
    """
    try:
        image = decode_rgb_image(
            item.data, content_type=item.content_type, limits=limits
        )
        response = run_inference(
            request=request,
            session=session,
            service=service,
            image=image,
            model_kind=spec.model_kind,
            model_id=None,
            name=spec.model_name,
            version=spec.model_version,
            client=None,
            request_id=None,
            idempotency_key=batch_item_idempotency_key(job_id, index),
            run=spec.runner(),
            job_id=job_id,
            source="batch",
        )
    except Exception as exc:  # noqa: BLE001 — one bad image must not fail the batch
        session.rollback()
        if not isinstance(exc, APIError):
            logger.exception("Batch %s item %d failed", job_id, index)
        return BatchItemResult(
            index=index,
            filename=item.filename,
            status="failed",
            error=_error_for(exc),
        )
    return BatchItemResult(
        index=index,
        filename=item.filename,
        status="succeeded",
        result=response,
    )


def summarize_job(
    *,
    job_id: str,
    spec: BatchJobSpec,
    mode: str,
    status: BatchJobStatus,
    total: int,
    items: Sequence[BatchItemResult],
    created_at: datetime,
    updated_at: datetime,
    error: str | None = None,
) -> BatchJobResponse:
    """Build the job response, counting progress from the item results.

    Args:
        job_id: Batch job id.
        spec: Task and model of the batch.
        mode: ``inline`` or ``queued``.
        status: Job status.
        total: Number of images in the batch.
        items: Results recorded so far.
        created_at: When the job was submitted.
        updated_at: When the job last changed.
        error: Job-level failure message, if any.

    Returns:
        Serialisable job response with items in upload order.
    """
    ordered = sorted(items, key=lambda item: item.index)
    succeeded = sum(1 for item in ordered if item.status == "succeeded")
    return BatchJobResponse(
        job_id=job_id,
        status=status,
        mode="inline" if mode == "inline" else "queued",
        task=spec.task,
        model_name=spec.model_name,
        model_version=spec.model_version,
        total=total,
        processed=len(ordered),
        succeeded=succeeded,
        failed=len(ordered) - succeeded,
        items=ordered,
        error=error,
        created_at=created_at,
        updated_at=updated_at,
    )


def redis_client_from_url(url: str) -> redis.Redis:
    """Return a Redis client for the batch job store.

    Args:
        url: Redis connection URL.

    Returns:
        Client that returns raw bytes (images are stored as bytes).
    """
    return redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=10)


class BatchJobStore:
    """Redis store for queued batch jobs: inputs, status and per-image results.

    Keys per job, all expiring after ``ttl_seconds``:

    - ``batch:job:<id>``: hash with owner, status, task, model and timestamps.
    - ``batch:job:<id>:inputs``: hash of image index to bytes, deleted when
      the job finishes.
    - ``batch:job:<id>:names``: hash of image index to filename and type.
    - ``batch:job:<id>:items``: hash of image index to result JSON.

    ``batch:queued`` is a sorted set of jobs that no worker has started;
    its size is the ``batch_queue_depth`` gauge.
    """

    def __init__(self, client: redis.Redis, *, ttl_seconds: int) -> None:
        """Create a store.

        Args:
            client: Redis client returning bytes.
            ttl_seconds: Expiry for every key of a job.
        """
        self.client = client
        self.ttl_seconds = int(ttl_seconds)

    @staticmethod
    def _keys(job_id: str) -> tuple[str, str, str, str]:
        """Return the meta, inputs, names and items keys for ``job_id``."""
        base = f"{_KEY_PREFIX}{job_id}"
        return base, f"{base}:inputs", f"{base}:names", f"{base}:items"

    def create_job(
        self,
        *,
        job_id: str,
        owner: str,
        spec: BatchJobSpec,
        inputs: Sequence[BatchInput],
    ) -> BatchJobResponse:
        """Store a new queued job and its images.

        Args:
            job_id: New job id (also the Celery task id).
            owner: Hash of the API key that submitted the job. It never
                leaves the store; :meth:`get_owned_job` checks it.
            spec: Task, model and options for every image.
            inputs: Images in upload order.

        Returns:
            The queued job.
        """
        meta_key, inputs_key, names_key, _items_key = self._keys(job_id)
        now = _utc_now()
        stamp = now.isoformat()
        meta = {
            "owner": owner,
            "status": "queued",
            "task": spec.task,
            "model_name": spec.model_name,
            "model_version": spec.model_version,
            "options": json.dumps(spec.options),
            "total": str(len(inputs)),
            "created_at": stamp,
            "updated_at": stamp,
        }
        pipe = self.client.pipeline(transaction=True)
        pipe.hset(meta_key, mapping=meta)
        pipe.hset(
            inputs_key,
            mapping={str(index): item.data for index, item in enumerate(inputs)},
        )
        pipe.hset(
            names_key,
            mapping={
                str(index): json.dumps(
                    {"filename": item.filename, "content_type": item.content_type}
                )
                for index, item in enumerate(inputs)
            },
        )
        for key in (meta_key, inputs_key, names_key):
            pipe.expire(key, self.ttl_seconds)
        pipe.zadd(_QUEUED_KEY, {job_id: time.time()})
        pipe.execute()
        return summarize_job(
            job_id=job_id,
            spec=spec,
            mode="queued",
            status="queued",
            total=len(inputs),
            items=[],
            created_at=now,
            updated_at=now,
        )

    def discard_job(self, job_id: str) -> None:
        """Delete a job that could not be enqueued.

        Args:
            job_id: Job to delete.
        """
        pipe = self.client.pipeline(transaction=True)
        pipe.delete(*self._keys(job_id))
        pipe.zrem(_QUEUED_KEY, job_id)
        pipe.execute()

    def _meta(self, job_id: str) -> dict[str, str] | None:
        """Return the decoded meta hash, or ``None`` when the job is unknown."""
        raw = self.client.hgetall(self._keys(job_id)[0])
        meta = {_text(key): _text(value) for key, value in raw.items()}
        # A write after expiry can leave a partial hash; treat it as unknown.
        if "created_at" not in meta:
            return None
        return meta

    def load_spec(self, job_id: str) -> tuple[BatchJobSpec, int] | None:
        """Return the job's spec and image count, or ``None`` when unknown.

        Args:
            job_id: Job id.
        """
        meta = self._meta(job_id)
        if meta is None:
            return None
        return _spec_from_meta(meta), int(meta.get("total", "0"))

    def load_input(self, job_id: str, index: int) -> BatchInput | None:
        """Return one stored image, or ``None`` when it has expired.

        Args:
            job_id: Job id.
            index: Zero-based image position.
        """
        _meta_key, inputs_key, names_key, _items_key = self._keys(job_id)
        data = self.client.hget(inputs_key, str(index))
        if data is None:
            return None
        names = self.client.hget(names_key, str(index))
        info: dict[str, Any] = json.loads(_text(names)) if names else {}
        return BatchInput(
            filename=info.get("filename"),
            content_type=str(info.get("content_type") or ""),
            data=bytes(data),
        )

    def done_indices(self, job_id: str) -> set[int]:
        """Return image indices that already have a recorded result.

        Args:
            job_id: Job id.
        """
        keys = self.client.hkeys(self._keys(job_id)[3])
        return {int(_text(key)) for key in keys}

    def mark_running(self, job_id: str) -> bool:
        """Move a queued (or interrupted) job to running and renew its expiry.

        Runs as a ``WATCH`` transaction, so a redelivered task cannot move a
        completed or failed job back to running.

        Args:
            job_id: Job id.

        Returns:
            ``True`` when the worker should process the job; ``False`` when it
            is unknown, expired or already finished.
        """
        keys = self._keys(job_id)
        meta_key = keys[0]

        def claim(pipe: redis.client.Pipeline) -> bool:
            status = pipe.hget(meta_key, "status")
            runnable = status is not None and _text(status) not in _TERMINAL_STATUSES
            pipe.multi()
            pipe.zrem(_QUEUED_KEY, job_id)
            if runnable:
                pipe.hset(
                    meta_key,
                    mapping={"status": "running", "updated_at": _utc_now().isoformat()},
                )
                for key in keys:
                    pipe.expire(key, self.ttl_seconds)
            return runnable

        return bool(self.client.transaction(claim, meta_key, value_from_callable=True))

    def record_item(self, job_id: str, item: BatchItemResult) -> None:
        """Store one image's result and bump the job's ``updated_at``.

        Args:
            job_id: Job id.
            item: Result for one image.
        """
        meta_key, _inputs_key, _names_key, items_key = self._keys(job_id)
        pipe = self.client.pipeline(transaction=True)
        pipe.hset(items_key, str(item.index), item.model_dump_json())
        pipe.hset(meta_key, "updated_at", _utc_now().isoformat())
        # Renew every key, inputs included, so a long job cannot outlive the
        # images it has not processed yet.
        for key in self._keys(job_id):
            pipe.expire(key, self.ttl_seconds)
        pipe.execute()

    def finish_job(self, job_id: str, *, error: str | None = None) -> None:
        """Mark a job completed (or failed), drop its inputs, reset expiry.

        Args:
            job_id: Job id.
            error: Job-level failure message; marks the job ``failed``.
        """
        meta_key, inputs_key, names_key, items_key = self._keys(job_id)
        mapping = {
            "status": "failed" if error else "completed",
            "updated_at": _utc_now().isoformat(),
        }
        if error:
            mapping["error"] = error
        pipe = self.client.pipeline(transaction=True)
        if not error:
            pipe.hdel(meta_key, "error")
        pipe.hset(meta_key, mapping=mapping)
        pipe.delete(inputs_key)
        pipe.zrem(_QUEUED_KEY, job_id)
        for key in (meta_key, names_key, items_key):
            pipe.expire(key, self.ttl_seconds)
        pipe.execute()

    def get_job(self, job_id: str) -> BatchJobResponse | None:
        """Return a job's status, progress and results, whoever owns it.

        For the server's own use; requests from clients go through
        :meth:`get_owned_job`.

        Args:
            job_id: Job id.

        Returns:
            The job, or ``None`` when it is unknown or has expired.
        """
        meta = self._meta(job_id)
        return None if meta is None else self._job_from_meta(job_id, meta)

    def get_owned_job(self, job_id: str, *, owner: str) -> BatchJobResponse | None:
        """Return a job only to the client that submitted it.

        Args:
            job_id: Job id.
            owner: Hash of the caller's API key.

        Returns:
            The job, or ``None`` when it is unknown, has expired, belongs to
            another client or has no recorded owner.
        """
        meta = self._meta(job_id)
        if meta is None or meta.get("owner") != owner:
            return None
        return self._job_from_meta(job_id, meta)

    def _job_from_meta(self, job_id: str, meta: dict[str, str]) -> BatchJobResponse:
        """Build a job from its decoded meta hash and its stored results."""
        raw_items = self.client.hvals(self._keys(job_id)[3])
        items = [BatchItemResult.model_validate_json(raw) for raw in raw_items]
        status = meta.get("status", "queued")
        if status not in _JOB_STATUSES:
            status = "failed"
        return summarize_job(
            job_id=job_id,
            spec=_spec_from_meta(meta),
            mode="queued",
            status=cast(BatchJobStatus, status),
            total=int(meta.get("total", "0")),
            items=items,
            created_at=datetime.fromisoformat(meta["created_at"]),
            updated_at=datetime.fromisoformat(meta["updated_at"]),
            error=meta.get("error") or None,
        )

    def queue_depth(self) -> int:
        """Return how many jobs wait for a worker.

        Entries older than the job expiry (for example a job whose worker
        died before starting) are dropped first.
        """
        pipe = self.client.pipeline(transaction=True)
        pipe.zremrangebyscore(_QUEUED_KEY, "-inf", time.time() - self.ttl_seconds)
        pipe.zcard(_QUEUED_KEY)
        _removed, depth = pipe.execute()
        return int(depth)


def batch_store_from_settings(settings: ApiSettings) -> BatchJobStore:
    """Return the batch job store for ``settings`` (opens no connection yet).

    Args:
        settings: Loaded API settings; uses ``REDIS_URL`` and the batch expiry.
    """
    return BatchJobStore(
        redis_client_from_url(settings.redis_url),
        ttl_seconds=settings.batch.result_ttl_seconds,
    )


def _text(value: bytes | str) -> str:
    """Decode a Redis value to ``str``."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _spec_from_meta(meta: dict[str, str]) -> BatchJobSpec:
    """Rebuild a job spec from its stored meta hash."""
    task = meta.get("task", "classify")
    return BatchJobSpec(
        task="detect" if task == "detect" else "classify",
        model_name=meta.get("model_name", ""),
        model_version=meta.get("model_version", ""),
        options=json.loads(meta.get("options") or "{}"),
    )
