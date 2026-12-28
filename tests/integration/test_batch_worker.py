"""A queued batch job runs through a real Celery worker process (H2).

The API publishes to Redis, a ``celery -A api.worker worker`` subprocess
loads the bundles from disk, runs every image and writes prediction rows to
the throwaway Postgres catalog, and the API reads progress back from Redis.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.services.batch_service import batch_item_idempotency_key
from models.db.repositories.predictions import list_predictions
from models.db.session import get_session
from tests.conftest import wait_for
from tests.integration.conftest import (
    BATCH_INLINE_MAX_IMAGES,
    CLASSIFIER,
    CeleryWorker,
    RedisKeys,
    random_jpeg,
    start_celery_worker,
)

# The worker imports the app and loads ONNX Runtime before its first task.
_JOB_TIMEOUT_S = 120
_IMAGES = BATCH_INLINE_MAX_IMAGES + 1
# Enough images that the first worker is still busy when the test kills it.
_INTERRUPTED_IMAGES = 100
_VISIBILITY_TIMEOUT_S = 5


def test_queued_batch_runs_in_a_worker_process(
    client: TestClient,
    celery_worker: CeleryWorker,
    serving_bundles: dict[str, str],
    redis_keys: RedisKeys,
) -> None:
    request_id = f"h2-batch-{uuid.uuid4().hex}"
    files = [
        ("files", (f"img-{index}.jpg", random_jpeg(), "image/jpeg"))
        for index in range(_IMAGES)
    ]

    queued = client.post(
        "/api/v1/batch",
        files=files,
        data={"task": "classify", "model": CLASSIFIER, "top_k": "1"},
        headers={"X-Request-ID": request_id},
    )

    assert queued.status_code == 202, queued.text
    job_id = queued.json()["job_id"]
    redis_keys.track(f"batch:job:{job_id}*", f"celery-task-meta-{job_id}")
    assert queued.json()["mode"] == "queued"
    assert queued.headers["Location"].endswith(f"/api/v1/batch/{job_id}")

    state: dict = {}

    def finished() -> bool:
        if celery_worker.process.poll() is not None:
            pytest.fail(f"Celery worker exited early:\n{celery_worker.log()}")
        response = client.get(f"/api/v1/batch/{job_id}")
        assert response.status_code == 200, response.text
        state.update(response.json())
        return state["status"] in {"completed", "failed"}

    if not wait_for(finished, timeout_s=_JOB_TIMEOUT_S, interval_s=0.5):
        pytest.fail(f"Batch job still {state.get('status')}:\n{celery_worker.log()}")

    assert state["status"] == "completed", celery_worker.log()
    assert (state["total"], state["processed"]) == (_IMAGES, _IMAGES)
    assert state["succeeded"] == _IMAGES
    assert [item["index"] for item in state["items"]] == list(range(_IMAGES))
    assert all(item["status"] == "succeeded" for item in state["items"])
    # The job is marked completed before the task returns, and Celery logs the
    # success line only after that, so wait for it rather than read it once.
    success_line = f"Task api.batch.run[{job_id}] succeeded"
    if not wait_for(
        lambda: success_line in celery_worker.log(), timeout_s=10, interval_s=0.2
    ):
        pytest.fail(f"No Celery success line for {job_id}:\n{celery_worker.log()}")

    redis_client = redis_keys.client
    assert redis_client.zscore("batch:queued", job_id) is None
    assert redis_client.llen(celery_worker.queue) == 0

    with get_session() as session:
        rows = list_predictions(session, correlation_id=request_id)
    assert len(rows) == _IMAGES
    assert {row.job_id for row in rows} == {job_id}
    assert {row.source for row in rows} == {"batch"}
    assert {str(row.model_id) for row in rows} == {serving_bundles[CLASSIFIER]}
    assert {row.idempotency_key for row in rows} == {
        batch_item_idempotency_key(job_id, index) for index in range(_IMAGES)
    }


def test_job_of_a_killed_worker_is_finished_by_another(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    redis_keys: RedisKeys,
    tmp_path: Path,
) -> None:
    # Set before the fixtures that load the API and Celery settings.
    monkeypatch.setenv("BATCH_VISIBILITY_TIMEOUT_SECONDS", str(_VISIBILITY_TIMEOUT_S))
    client: TestClient = request.getfixturevalue("client")
    queue: str = request.getfixturevalue("worker_queue")
    request_id = f"h2-batch-{uuid.uuid4().hex}"
    first = start_celery_worker(queue, tmp_path / "first-worker.log")
    try:
        queued = client.post(
            "/api/v1/batch",
            files=[
                ("files", (f"img-{index}.jpg", random_jpeg(), "image/jpeg"))
                for index in range(_INTERRUPTED_IMAGES)
            ],
            data={"task": "classify", "model": CLASSIFIER, "top_k": "1"},
            headers={"X-Request-ID": request_id},
        )
        assert queued.status_code == 202, queued.text
        job_id = queued.json()["job_id"]
        redis_keys.track(f"batch:job:{job_id}*", f"celery-task-meta-{job_id}")

        def job() -> dict:
            return client.get(f"/api/v1/batch/{job_id}").json()

        assert wait_for(
            lambda: job()["processed"] > 0,
            timeout_s=_JOB_TIMEOUT_S,
            interval_s=0.02,
        ), first.log()
    finally:
        first.process.kill()
        first.process.wait()
    interrupted = job()
    assert interrupted["status"] == "running"
    assert 0 < interrupted["processed"] < _INTERRUPTED_IMAGES

    # Workers look for abandoned jobs when they start, then every 100 s, so let
    # the timeout pass first.
    time.sleep(_VISIBILITY_TIMEOUT_S + 1)
    second = start_celery_worker(queue, tmp_path / "second-worker.log")
    try:
        assert wait_for(
            lambda: job()["status"] == "completed",
            timeout_s=_JOB_TIMEOUT_S,
            interval_s=0.5,
        ), second.log()
    finally:
        second.stop()

    assert job()["succeeded"] == _INTERRUPTED_IMAGES
    # One row per image: the second worker skipped what the first had done.
    with get_session() as session:
        rows = list_predictions(
            session, correlation_id=request_id, limit=2 * _INTERRUPTED_IMAGES
        )
    assert len(rows) == _INTERRUPTED_IMAGES
