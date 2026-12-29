"""Celery app and batch task for ``/api/v1/batch``.

Run a worker with::

    celery -A api.worker worker --loglevel=INFO

Redis is the broker and the result backend (``CELERY_BROKER_URL`` and
``CELERY_RESULT_BACKEND``, both defaulting to ``REDIS_URL``). Settings come
from :func:`api.settings.load_api_settings` when Celery first reads its
configuration, so importing this module (as the API does) reads no settings.

The task processes images with
:func:`api.services.batch_service.process_batch_item`, which calls the same
:func:`~api.services.inference_service.run_inference` as the single-image
routes. The request id of the submitting request is set as the task's
correlation id, so log lines and prediction rows carry it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from celery import Celery, Task
from celery.app.utils import Settings as CelerySettings

from api.models.batch import BatchItemError, BatchItemResult
from api.services.batch_service import (
    BatchJobStore,
    batch_store_from_settings,
    process_batch_item,
)
from api.services.model_service import ModelService
from api.settings import ApiSettings, load_api_settings
from api.utils.logging import request_id_ctx
from api.utils.validators import configure_pillow_limits
from models.db.session import get_session
from models.db.settings import DatabaseSettings, load_database_settings

logger = logging.getLogger(__name__)

BATCH_TASK_NAME = "api.batch.run"
# Retries when the worker cannot load settings, bundles or the job store.
STARTUP_MAX_RETRIES = 3
STARTUP_RETRY_SECONDS = 10


class _CelerySettings(CelerySettings):
    """Celery settings that can take their URLs from :class:`ApiSettings` alone.

    Celery otherwise prefers the raw ``CELERY_BROKER_URL`` and
    ``CELERY_RESULT_BACKEND`` variables, which don't hold the Redis password.
    Each lookup loads the configuration first, so the choice is known.
    """

    use_configured_urls = False

    @property
    def broker_url(self) -> str:
        if self.finalize().use_configured_urls:
            return self.first("broker_url", "broker_host")
        return super().broker_url

    @property
    def broker_read_url(self) -> str:
        if self.finalize().use_configured_urls:
            return self.get("broker_read_url") or self.broker_url
        return super().broker_read_url

    @property
    def broker_write_url(self) -> str:
        if self.finalize().use_configured_urls:
            return self.get("broker_write_url") or self.broker_url
        return super().broker_write_url

    @property
    def result_backend(self) -> str:
        if self.finalize().use_configured_urls:
            return self.first("result_backend", "CELERY_RESULT_BACKEND")
        return super().result_backend


def _celery_settings(app: Celery) -> _CelerySettings:
    """Return ``app.conf`` as :class:`_CelerySettings`.

    Celery fills this same object in place when it loads the configuration.
    """
    conf = app.conf
    # Plain assignment would store these as Celery settings.
    object.__setattr__(conf, "__class__", _CelerySettings)
    return conf


celery_app = Celery("api")
_celery_settings(celery_app)


def configure_celery_app(app: Celery, settings: ApiSettings) -> None:
    """Apply broker, backend and task options from API settings.

    Args:
        app: Celery application to configure.
        settings: Loaded API settings.
    """
    batch = settings.batch
    conf = _celery_settings(app)
    object.__setattr__(conf, "use_configured_urls", bool(settings.redis_password_file))
    conf.update(
        broker_url=batch.broker_url,
        result_backend=batch.result_backend,
        result_expires=batch.result_ttl_seconds,
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        # A job is acknowledged after it finishes. If its worker dies first,
        # Redis redelivers it once the visibility timeout has passed (one hour
        # by default); the store skips images that already have a result.
        broker_transport_options={
            "visibility_timeout": batch.visibility_timeout_seconds
        },
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        task_track_started=True,
        broker_connection_retry_on_startup=True,
    )


@celery_app.on_configure.connect
def _configure_from_settings(sender: Celery, **_kwargs: Any) -> None:
    """Load API settings the first time Celery reads its configuration."""
    configure_celery_app(sender, load_api_settings())


@dataclass
class WorkerResources:
    """Per-process objects the batch task needs.

    Attributes:
        settings: API settings.
        database_settings: Catalog database settings.
        service: Loaded ONNX model registry.
        store: Batch job store.
    """

    settings: ApiSettings
    database_settings: DatabaseSettings
    service: ModelService
    store: BatchJobStore


_resources: WorkerResources | None = None
_resources_lock = threading.Lock()


def get_worker_resources() -> WorkerResources:
    """Load settings, bundles and the job store once per worker process.

    Returns:
        Cached resources for this process.
    """
    global _resources
    with _resources_lock:
        if _resources is None:
            settings = load_api_settings()
            configure_pillow_limits(settings.upload_limits)
            # Batch jobs classify or detect; leave similarity indexes to ml-api.
            service = ModelService(settings.serving, load_similarity=False)
            service.load_all(settings.serving)
            _resources = WorkerResources(
                settings=settings,
                database_settings=load_database_settings(),
                service=service,
                store=batch_store_from_settings(settings),
            )
        return _resources


def reset_worker_resources() -> None:
    """Drop cached worker resources so the next task reloads them (tests)."""
    global _resources
    with _resources_lock:
        _resources = None


def _missing_input(index: int) -> BatchItemResult:
    """Return the failure recorded when an image expired before processing."""
    return BatchItemResult(
        index=index,
        status="failed",
        error=BatchItemError(
            code="input_expired",
            message="Image expired before the worker processed it",
        ),
    )


def _run_job(job_id: str, resources: WorkerResources) -> dict[str, Any]:
    """Process every image of ``job_id`` that has no result yet."""
    store = resources.store
    loaded = store.load_spec(job_id)
    if loaded is None:
        logger.warning("Batch job %s is unknown or expired; skipping", job_id)
        return {"job_id": job_id, "status": "missing"}
    spec, total = loaded
    if not store.mark_running(job_id):
        # A redelivery of a finished job (or one that expired meanwhile).
        logger.info("Batch job %s already finished; skipping", job_id)
        return _summary(job_id, store)
    try:
        if not resources.database_settings.enabled:
            store.finish_job(job_id, error="Catalog database is disabled")
            return _summary(job_id, store)
        done = store.done_indices(job_id)
        with get_session(resources.database_settings) as session:
            for index in range(total):
                if index in done:
                    continue
                item = store.load_input(job_id, index)
                if item is None:
                    result = _missing_input(index)
                else:
                    result = process_batch_item(
                        session=session,
                        service=resources.service,
                        spec=spec,
                        item=item,
                        index=index,
                        limits=resources.settings.upload_limits,
                        job_id=job_id,
                    )
                store.record_item(job_id, result)
    except Exception:
        logger.exception("Batch job %s failed", job_id)
        store.finish_job(job_id, error="Batch job failed; see worker logs")
        raise
    store.finish_job(job_id)
    return _summary(job_id, store)


def _summary(job_id: str, store: BatchJobStore) -> dict[str, Any]:
    """Return the short task result stored in the Celery backend."""
    job = store.get_job(job_id)
    if job is None:
        return {"job_id": job_id, "status": "missing"}
    return {
        "job_id": job_id,
        "status": job.status,
        "succeeded": job.succeeded,
        "failed": job.failed,
    }


def _fail_job(job_id: str, message: str) -> None:
    """Mark a job failed when the worker cannot start; log if even that fails."""
    try:
        store = batch_store_from_settings(load_api_settings())
        if store.load_spec(job_id) is not None:
            store.finish_job(job_id, error=message)
    except Exception:
        logger.exception("Could not mark batch job %s failed", job_id)


@celery_app.task(
    bind=True,
    name=BATCH_TASK_NAME,
    max_retries=STARTUP_MAX_RETRIES,
    default_retry_delay=STARTUP_RETRY_SECONDS,
)
def run_batch_job(
    self: Task, job_id: str, correlation_id: str | None = None
) -> dict[str, Any]:
    """Run a queued batch job.

    If the worker cannot load its settings, bundles or store, the task is
    retried; after the last retry the job is marked failed, so clients do not
    poll a job that will never start.

    Args:
        self: Bound Celery task (used to retry).
        job_id: Job id; also this task's id.
        correlation_id: Request id of the submitting request. Set as the
            current request id while the job runs, so prediction rows and
            log lines carry it.

    Returns:
        Short summary stored in the Celery result backend; full results are
        read from the batch store by ``GET /api/v1/batch/{job_id}``.
    """
    token = request_id_ctx.set(correlation_id)
    try:
        try:
            resources = get_worker_resources()
        except Exception as exc:
            logger.exception("Batch worker could not start job %s", job_id)
            if self.request.retries < STARTUP_MAX_RETRIES:
                raise self.retry(exc=exc) from exc
            _fail_job(job_id, "Batch worker could not start; see worker logs")
            raise
        return _run_job(job_id, resources)
    finally:
        request_id_ctx.reset(token)
