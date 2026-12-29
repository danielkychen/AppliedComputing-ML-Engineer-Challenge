"""Batch jobs: ``POST /api/v1/batch``, ``GET /api/v1/batch/{id}`` and the worker.

Celery runs in eager mode and Redis is fakeredis, so no broker or Redis
server is needed.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import math
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest import mock

import fakeredis
import pytest
import redis
from celery.exceptions import Retry
from fastapi.testclient import TestClient
from kombu.exceptions import OperationalError
from prometheus_client import REGISTRY

from api.middleware import monitoring
from api.middleware.auth import hash_api_key
from api.services import batch_service
from api.settings import ENV_API_KEYS, ApiSettings
from models.db.repositories.predictions import list_predictions
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from tests.api.bundle_fixtures import (
    encode_jpeg,
    fixed_rgb_image,
    register_catalog_for_bundle,
    solid_jpeg,
    write_bundle,
)

ClientFactory = Callable[..., TestClient]


def _files(count: int) -> list[tuple[str, tuple[str, bytes, str]]]:
    return [
        ("files", (f"img-{i}.jpg", solid_jpeg(value=i * 10), "image/jpeg"))
        for i in range(count)
    ]


def _scraped_queue_depth(client: TestClient) -> float | None:
    """Scrape the API as Prometheus does and return the queue depth sample."""
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200, response.text
    return REGISTRY.get_sample_value("batch_queue_depth", {"queue": "default"})


@pytest.fixture
def serving_bundles(tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Tiny classifier and YOLO bundles registered in the SQLite catalog."""
    models_dir = tmp_path / "serving" / "models"
    ids = {}
    for name, task, labels in (
        ("tiny_classifier", "classification", ["cat", "dog"]),
        ("tiny_yolo", "object_detection", ["cone", "sign"]),
    ):
        ids[name] = register_catalog_for_bundle(
            name=name, model_type=task, weights=tmp_path / f"{name}.pt"
        )
        write_bundle(
            models_dir,
            name=name,
            version="1",
            task=task,
            class_labels=labels,
            image_size=32,
            model_id=ids[name],
        )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    monkeypatch.setenv("BATCH_INLINE_MAX_IMAGES", "2")
    return ids


@pytest.fixture
def redis_server(monkeypatch: pytest.MonkeyPatch) -> fakeredis.FakeServer:
    """Point every batch store (API and worker) at one fakeredis server."""
    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        batch_service,
        "redis_client_from_url",
        lambda _url: fakeredis.FakeRedis(server=server),
    )
    return server


@pytest.fixture
def eager_celery() -> Iterator[None]:
    """Run Celery tasks in-process and reload worker resources per test."""
    from api.worker import celery_app, reset_worker_resources

    conf = celery_app.conf
    saved = (conf.task_always_eager, conf.task_eager_propagates)
    conf.task_always_eager = True
    conf.task_eager_propagates = True
    reset_worker_resources()
    yield
    conf.task_always_eager, conf.task_eager_propagates = saved
    reset_worker_resources()


@pytest.fixture
def make_client(
    catalog_db: Path,
    serving_bundles: dict,
    redis_server: fakeredis.FakeServer,
    eager_celery: None,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ClientFactory]:
    """Return a factory that starts the app with extra environment settings."""
    from api.main import app

    # Own tier limits give these tests their own limiter and quota.
    monkeypatch.setenv("RATE_LIMIT_TIERS", "free:100000,pro:100000,internal:100000")

    clients: list[TestClient] = []

    def factory(**env: str) -> TestClient:
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        reset_engine()
        init_db(load_database_settings())
        client = TestClient(app, headers={"X-API-Key": "test-api-key"})
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)
    reset_engine()


@pytest.fixture
def client(make_client: ClientFactory) -> TestClient:
    return make_client()


def _batch_rows(job_id: str):
    with get_session() as session:
        rows = list_predictions(session, limit=500)
    return [row for row in rows if row.job_id == job_id]


def test_small_batch_runs_inline(client: TestClient, serving_bundles: dict) -> None:
    response = client.post(
        "/api/v1/batch",
        files=_files(2),
        data={"task": "classify", "model": "tiny_classifier", "top_k": "1"},
        headers={"X-Request-ID": "req-inline-1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "inline"
    assert body["status"] == "completed"
    assert body["model_name"] == "tiny_classifier"
    assert body["model_version"] == "1"
    assert (body["total"], body["processed"], body["succeeded"]) == (2, 2, 2)
    assert [item["filename"] for item in body["items"]] == ["img-0.jpg", "img-1.jpg"]
    first = body["items"][0]["result"]
    assert first["model_id"] == serving_bundles["tiny_classifier"]
    assert first["version"] == "1"
    assert first["prediction"]["task"] == "classify"
    assert len(first["prediction"]["top_k"]) == 1

    rows = _batch_rows(body["job_id"])
    assert len(rows) == 2
    assert {row.source for row in rows} == {"batch"}
    assert {row.correlation_id for row in rows} == {"req-inline-1"}
    assert {row.request_id for row in rows} == {None}


def test_large_batch_returns_job_id_and_results(client: TestClient) -> None:
    files = _files(3)
    files[1] = ("files", ("broken.jpg", b"not an image", "image/jpeg"))
    response = client.post(
        "/api/v1/batch",
        files=files,
        data={"task": "classify", "name": "tiny_classifier"},
        headers={"X-Request-ID": "req-queued-1"},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    job_id = body["job_id"]
    assert body["mode"] == "queued"
    assert response.headers["location"].endswith(f"/api/v1/batch/{job_id}")

    status = client.get(f"/api/v1/batch/{job_id}")
    assert status.status_code == 200, status.text
    job = status.json()
    assert job["status"] == "completed"
    assert (job["total"], job["processed"]) == (3, 3)
    assert (job["succeeded"], job["failed"]) == (2, 1)
    assert [item["index"] for item in job["items"]] == [0, 1, 2]
    failed = job["items"][1]
    assert failed["status"] == "failed"
    assert failed["filename"] == "broken.jpg"
    assert failed["error"]["code"] == "bad_request"
    assert failed["result"] is None
    assert job["items"][2]["result"]["prediction"]["task"] == "classify"

    rows = _batch_rows(job_id)
    assert len(rows) == 2
    assert {row.correlation_id for row in rows} == {"req-queued-1"}
    assert {row.source for row in rows} == {"batch"}


def test_queued_inputs_are_dropped_when_job_finishes(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
) -> None:
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    job_id = response.json()["job_id"]
    redis = fakeredis.FakeRedis(server=redis_server)
    assert not redis.exists(f"batch:job:{job_id}:inputs")
    assert 0 < redis.ttl(f"batch:job:{job_id}") <= 86400
    assert redis.zcard("batch:queued") == 0


def test_detect_batch_runs_on_worker(client: TestClient) -> None:
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "detect", "name": "tiny_yolo", "conf": "0.0"},
    )
    assert response.status_code == 202, response.text
    job = client.get(f"/api/v1/batch/{response.json()['job_id']}").json()
    assert job["task"] == "detect"
    assert job["succeeded"] == 3
    assert job["items"][0]["result"]["prediction"]["task"] == "detect"


def test_queued_job_reports_progress_and_queue_depth(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no worker running, the job stays queued; the worker then runs it."""
    from api.worker import run_batch_job

    sent = mock.Mock()
    monkeypatch.setattr(run_batch_job, "apply_async", sent)
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
        headers={"X-Request-ID": "req-progress-1"},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert response.json()["status"] == "queued"
    assert sent.call_args.kwargs == {
        "args": [job_id],
        "kwargs": {"correlation_id": "req-progress-1"},
        "task_id": job_id,
    }
    assert _scraped_queue_depth(client) == 1

    queued = client.get(f"/api/v1/batch/{job_id}").json()
    assert (queued["status"], queued["processed"], queued["items"]) == (
        "queued",
        0,
        [],
    )

    summary = run_batch_job.apply(
        args=[job_id], kwargs={"correlation_id": "req-progress-1"}
    ).get()
    assert summary == {
        "job_id": job_id,
        "status": "completed",
        "succeeded": 3,
        "failed": 0,
    }
    done = client.get(f"/api/v1/batch/{job_id}").json()
    assert done["status"] == "completed"
    assert done["processed"] == 3
    assert _scraped_queue_depth(client) == 0
    assert {row.correlation_id for row in _batch_rows(job_id)} == {"req-progress-1"}

    # A redelivered task skips images that already have a result.
    run_batch_job.apply(args=[job_id]).get()
    assert len(_batch_rows(job_id)) == 3
    assert client.get(f"/api/v1/batch/{job_id}").json()["status"] == "completed"


def test_zip_archive_is_expanded_into_images(client: TestClient) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for i in range(3):
            archive.writestr(f"photos/p{i}.jpg", solid_jpeg(value=i))
        archive.writestr("photos/", b"")
        archive.writestr("__MACOSX/photos/._p0.jpg", b"meta")
        archive.writestr("photos/.DS_Store", b"finder")
        archive.writestr("notes.txt", b"hello")
    response = client.post(
        "/api/v1/batch",
        files=[("files", ("photos.zip", buf.getvalue(), "application/zip"))],
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 202, response.text
    job = client.get(f"/api/v1/batch/{response.json()['job_id']}").json()
    assert [item["filename"] for item in job["items"]] == [
        "photos/p0.jpg",
        "photos/p1.jpg",
        "photos/p2.jpg",
        "notes.txt",
    ]
    assert job["succeeded"] == 3
    assert job["items"][3]["error"]["code"] == "unsupported_media_type"


def test_corrupt_zip_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/v1/batch",
        files=[("files", ("bad.zip", b"PK-not-a-zip", "application/zip"))],
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_batch_image_count_limit(make_client: ClientFactory) -> None:
    client = make_client(API_MAX_BATCH_IMAGES="3")
    response = client.post(
        "/api/v1/batch",
        files=_files(4),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 400
    assert "max is 3" in response.json()["error"]["message"]


def test_batch_byte_limit(make_client: ClientFactory) -> None:
    client = make_client(API_MAX_BATCH_BYTES=str(len(solid_jpeg()) * 2))
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_zip_cannot_expand_past_byte_limit(make_client: ClientFactory) -> None:
    client = make_client(API_MAX_BATCH_BYTES="4096")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big.jpg", b"\0" * 1_000_000)
    response = client.post(
        "/api/v1/batch",
        files=[("files", ("bomb.zip", buf.getvalue(), "application/zip"))],
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 413


def test_zip_larger_than_remaining_budget_is_rejected(
    make_client: ClientFactory,
) -> None:
    image = solid_jpeg()
    client = make_client(API_MAX_BATCH_BYTES=str(len(image) + 100))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("more.jpg", image)
    response = client.post(
        "/api/v1/batch",
        files=[
            ("files", ("first.jpg", image, "image/jpeg")),
            ("files", ("more.zip", buf.getvalue(), "application/zip")),
        ],
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_batch_requires_images(client: TestClient) -> None:
    response = client.post(
        "/api/v1/batch",
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 422


def test_unknown_model_fails_before_queueing(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
) -> None:
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "model_id": str(uuid.uuid4())},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert fakeredis.FakeRedis(server=redis_server).keys("batch:*") == []


def test_unknown_job_returns_404(client: TestClient) -> None:
    response = client.get(f"/api/v1/batch/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "job_not_found"


def test_batch_routes_require_api_key(client: TestClient) -> None:
    response = client.get(
        f"/api/v1/batch/{uuid.uuid4()}", headers={"X-API-Key": "wrong"}
    )
    assert response.status_code == 401


def test_redis_down_returns_503(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
) -> None:
    redis_server.connected = False
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "batch_unavailable"
    assert client.get(f"/api/v1/batch/{uuid.uuid4()}").status_code == 503

    # Inline batches do not touch Redis.
    inline = client.post(
        "/api/v1/batch",
        files=_files(1),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert inline.status_code == 200, inline.text


def test_broker_down_discards_the_job(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.worker import run_batch_job

    monkeypatch.setattr(
        run_batch_job,
        "apply_async",
        mock.Mock(side_effect=OperationalError("broker down")),
    )
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "batch_unavailable"
    assert fakeredis.FakeRedis(server=redis_server).keys("batch:*") == []


def test_broker_down_with_redis_gone_still_returns_503(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job cannot be discarded either; the client still gets a clean 503."""
    from api.worker import run_batch_job

    def broker_and_redis_down(*_args: object, **_kwargs: object) -> None:
        redis_server.connected = False
        raise OperationalError("broker down")

    monkeypatch.setattr(
        run_batch_job, "apply_async", mock.Mock(side_effect=broker_and_redis_down)
    )
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "batch_unavailable"


def test_redis_lost_after_enqueue_still_accepts_the_job(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job is queued, so the client gets its id even if Redis then fails."""
    from api.worker import run_batch_job

    def enqueue_then_lose_redis(*_args: object, **_kwargs: object) -> None:
        redis_server.connected = False

    monkeypatch.setattr(
        run_batch_job, "apply_async", mock.Mock(side_effect=enqueue_then_lose_redis)
    )
    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["status"], body["total"], body["processed"]) == ("queued", 3, 0)
    assert response.headers["location"].endswith(f"/api/v1/batch/{body['job_id']}")


def test_batch_settings_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://cache:6379/2")
    for name in (
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
        "BATCH_INLINE_MAX_IMAGES",
        "BATCH_RESULT_TTL_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = ApiSettings().batch
    assert defaults.inline_max_images == 8
    assert defaults.result_ttl_seconds == 86400
    assert defaults.broker_url == "redis://cache:6379/2"
    assert defaults.result_backend == "redis://cache:6379/2"

    monkeypatch.setenv("CELERY_BROKER_URL", "redis://broker:6379/0")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "redis://results:6379/1")
    monkeypatch.setenv("BATCH_INLINE_MAX_IMAGES", "4")
    monkeypatch.setenv("BATCH_RESULT_TTL_SECONDS", "60")
    monkeypatch.setenv("BATCH_VISIBILITY_TIMEOUT_SECONDS", "90")
    custom = ApiSettings().batch
    assert (custom.broker_url, custom.result_backend) == (
        "redis://broker:6379/0",
        "redis://results:6379/1",
    )
    assert (custom.inline_max_images, custom.result_ttl_seconds) == (4, 60)
    assert custom.visibility_timeout_seconds == 90


@pytest.mark.parametrize(
    "name",
    [
        "BATCH_INLINE_MAX_IMAGES",
        "BATCH_RESULT_TTL_SECONDS",
        "BATCH_VISIBILITY_TIMEOUT_SECONDS",
    ],
)
def test_invalid_batch_settings_fail_at_load(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from api.settings import load_api_settings

    monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match=name):
        load_api_settings()


def test_celery_app_reads_broker_from_settings() -> None:
    from api.worker import celery_app, configure_celery_app

    settings = ApiSettings(redis_url="redis://r:6379/0", batch_result_ttl_seconds=120)
    original = {
        key: celery_app.conf[key]
        for key in (
            "broker_url",
            "broker_transport_options",
            "result_backend",
            "result_expires",
        )
    }
    try:
        configure_celery_app(celery_app, settings)
        assert celery_app.conf.broker_url == "redis://r:6379/0"
        assert celery_app.conf.result_backend == "redis://r:6379/0"
        assert celery_app.conf.result_expires == 120
        assert celery_app.conf.task_acks_late is True
        assert celery_app.conf.broker_transport_options["visibility_timeout"] == 600
    finally:
        celery_app.conf.update(original)


def test_partial_meta_after_expiry_reads_as_unknown() -> None:
    store = batch_service.BatchJobStore(fakeredis.FakeRedis(), ttl_seconds=60)
    store.client.hset("batch:job:gone", "updated_at", "2026-01-01T00:00:00+00:00")
    assert store.get_job("gone") is None
    assert store.load_spec("gone") is None


def test_batch_uses_pinned_version_and_model_field(
    tmp_path: Path,
    serving_bundles: dict,
    make_client: ClientFactory,
) -> None:
    """``model`` and ``version`` resolve like /classify, honouring version pins."""
    write_bundle(
        tmp_path / "serving" / "models",
        name="tiny_classifier",
        version="2",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=serving_bundles["tiny_classifier"],
    )
    client = make_client(SERVING_VERSION_PINS="tiny_classifier=1")

    queued = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "model": "tiny_classifier"},
    )
    assert queued.status_code == 202, queued.text
    job = client.get(f"/api/v1/batch/{queued.json()['job_id']}").json()
    assert job["model_version"] == "1"
    assert {item["result"]["version"] for item in job["items"]} == {"1"}

    explicit = client.post(
        "/api/v1/batch",
        files=_files(1),
        data={"task": "classify", "model": "tiny_classifier", "version": "2"},
    )
    assert explicit.status_code == 200, explicit.text
    assert explicit.json()["model_version"] == "2"
    assert explicit.json()["items"][0]["result"]["version"] == "2"

    clash = client.post(
        "/api/v1/batch",
        files=_files(1),
        data={"task": "classify", "model": "tiny_classifier", "name": "tiny_yolo"},
    )
    assert clash.status_code == 422
    assert clash.json()["error"]["code"] == "validation_error"


def test_batch_requests_use_tier_rate_limits(make_client: ClientFactory) -> None:
    """The rate limiter counts batch calls and records rejections by tier."""
    client = make_client(
        RATE_LIMIT_TIERS="free:2,pro:2,internal:2",
        RATE_LIMIT_WINDOW_SECONDS="3599",
    )
    labels = {"tier": "free"}
    before = REGISTRY.get_sample_value("rate_limit_rejections_total", labels) or 0.0
    data = {"task": "classify", "model": "tiny_classifier"}

    first = client.post("/api/v1/batch", files=_files(1), data=data)
    assert first.status_code == 200, first.text
    assert first.headers["x-ratelimit-limit"] == "2"
    assert client.get(f"/api/v1/batch/{uuid.uuid4()}").status_code == 404

    limited = client.post("/api/v1/batch", files=_files(1), data=data)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"
    after = REGISTRY.get_sample_value("rate_limit_rejections_total", labels)
    assert after == before + 1


def _queue_without_worker(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, count: int = 3
) -> str:
    """Submit a queued batch while no worker picks it up; return its job id."""
    from api.worker import run_batch_job

    monkeypatch.setattr(run_batch_job, "apply_async", mock.Mock())
    response = client.post(
        "/api/v1/batch",
        files=_files(count),
        data={"task": "classify", "model": "tiny_classifier"},
    )
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def test_scrape_reports_an_emptied_queue_without_a_batch_request(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker alone empties the queue; no client polls the job."""
    from api.worker import run_batch_job

    job_id = _queue_without_worker(client, monkeypatch)
    assert _scraped_queue_depth(client) == 1

    run_batch_job.apply(args=[job_id]).get()
    assert _scraped_queue_depth(client) == 0


def test_scrape_reports_unknown_queue_depth_while_redis_is_down(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scrape succeeds with NaN, not the last count, then recovers."""
    _queue_without_worker(client, monkeypatch)
    assert _scraped_queue_depth(client) == 1

    redis_server.connected = False
    assert math.isnan(_scraped_queue_depth(client))

    redis_server.connected = True
    assert _scraped_queue_depth(client) == 1


def test_scrape_does_not_wait_for_a_hung_redis(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hang_seconds = 1.0
    monkeypatch.setattr(monitoring, "QUEUE_DEPTH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        client.app.state.batch_store,
        "queue_depth",
        lambda: time.sleep(hang_seconds),
    )
    started = time.perf_counter()
    depth = _scraped_queue_depth(client)
    assert time.perf_counter() - started < hang_seconds
    assert math.isnan(depth)


def test_redelivered_failed_job_stays_failed(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.worker import run_batch_job

    job_id = _queue_without_worker(client, monkeypatch)
    store = batch_service.BatchJobStore(
        fakeredis.FakeRedis(server=redis_server), ttl_seconds=86400
    )
    store.finish_job(job_id, error="Batch job failed; see worker logs")

    summary = run_batch_job.apply(args=[job_id]).get()
    assert summary["status"] == "failed"
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "Batch job failed; see worker logs"
    assert job["items"] == []
    assert _batch_rows(job_id) == []


def test_mark_running_refuses_finished_jobs() -> None:
    store = batch_service.BatchJobStore(fakeredis.FakeRedis(), ttl_seconds=600)
    spec = batch_service.BatchJobSpec(
        task="classify", model_name="m", model_version="1"
    )
    inputs = [batch_service.BatchInput("a.jpg", "image/jpeg", b"x")]
    store.create_job(job_id="j", owner="client", spec=spec, inputs=inputs)
    store.client.expire("batch:job:j:inputs", 5)
    store.client.expire("batch:job:j:names", 5)

    assert store.mark_running("j") is True
    # Starting renews the inputs, so they live as long as the job.
    assert store.client.ttl("batch:job:j:inputs") > 5
    assert store.client.ttl("batch:job:j:names") > 5

    store.finish_job("j")
    assert store.mark_running("j") is False
    assert store.get_job("j").status == "completed"
    assert store.mark_running("missing") is False


def test_worker_startup_failure_marks_job_failed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api import worker

    job_id = _queue_without_worker(client, monkeypatch)
    loader = mock.Mock(side_effect=RuntimeError("bundles missing"))
    monkeypatch.setattr(worker, "get_worker_resources", loader)

    # Early attempts ask Celery to retry and leave the job queued.
    with pytest.raises(Retry):
        worker.run_batch_job.apply(args=[job_id], throw=True)
    assert client.get(f"/api/v1/batch/{job_id}").json()["status"] == "queued"

    # The last attempt marks the job failed so clients stop polling.
    result = worker.run_batch_job.apply(
        args=[job_id], retries=worker.STARTUP_MAX_RETRIES, throw=False
    )
    assert isinstance(result.result, RuntimeError)
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "Batch worker could not start; see worker logs"


def test_crash_after_commit_does_not_duplicate_rows(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row committed before the worker died is replayed, not logged twice."""
    from api import worker

    job_id = _queue_without_worker(client, monkeypatch)
    resources = worker.get_worker_resources()
    loaded = resources.store.load_spec(job_id)
    assert loaded is not None
    spec, _total = loaded
    with get_session(resources.database_settings) as session:
        first = batch_service.process_batch_item(
            session=session,
            service=resources.service,
            spec=spec,
            item=resources.store.load_input(job_id, 0),
            index=0,
            limits=resources.settings.upload_limits,
            job_id=job_id,
        )
    assert first.status == "succeeded"
    assert len(_batch_rows(job_id)) == 1

    worker.run_batch_job.apply(args=[job_id]).get()
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert (job["status"], job["succeeded"]) == ("completed", 3)
    assert job["items"][0]["result"]["prediction_id"] == str(first.result.prediction_id)
    rows = _batch_rows(job_id)
    assert len(rows) == 3
    assert {row.idempotency_key for row in rows} == {
        f"batch:{job_id}:{index}" for index in range(3)
    }


def _missing_job_error(client: TestClient, job_id: str, **headers: str) -> dict:
    """Return the 404 error for ``job_id`` with the id and request id masked."""
    response = client.get(f"/api/v1/batch/{job_id}", headers=headers)
    assert response.status_code == 404, response.text
    error = response.json()["error"]
    assert error["code"] == "job_not_found"
    error["message"] = error["message"].replace(job_id, "<job_id>")
    error.pop("request_id")
    return error


def test_only_the_submitting_key_can_read_a_job(make_client: ClientFactory) -> None:
    """Another client's job looks exactly like one that does not exist."""
    other_key = "other-api-key"
    client = make_client(**{ENV_API_KEYS: f"{hash_api_key(other_key)}:free"})
    submitted = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "model": "tiny_classifier"},
    )
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["job_id"]
    other = {"X-API-Key": other_key}

    unknown = _missing_job_error(client, str(uuid.uuid4()), **other)
    assert _missing_job_error(client, job_id, **other) == unknown

    owned = client.get(f"/api/v1/batch/{job_id}")
    assert owned.status_code == 200, owned.text
    assert owned.json()["succeeded"] == 3
    for body in (submitted.text, owned.text):
        assert "owner" not in body
        assert hash_api_key("test-api-key") not in body


def test_job_without_a_recorded_owner_is_not_found(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Jobs queued before owners were stored are hidden from every client."""
    job_id = _queue_without_worker(client, monkeypatch)
    fakeredis.FakeRedis(server=redis_server).hdel(f"batch:job:{job_id}", "owner")

    unknown = _missing_job_error(client, str(uuid.uuid4()))
    assert _missing_job_error(client, job_id) == unknown


def test_client_cannot_replay_or_block_a_batch_item(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client sending a batch item's key gets, and leaves, a separate row."""
    from api.worker import run_batch_job

    job_id = _queue_without_worker(client, monkeypatch)
    item_key = batch_service.batch_item_idempotency_key(job_id, 0)

    def classify() -> str:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
            data={"model": "tiny_classifier", "idempotency_key": item_key},
        )
        assert response.status_code == 200, response.text
        return response.json()["prediction_id"]

    # Sent before the worker runs, the key must not stand in for the image.
    early = classify()
    run_batch_job.apply(args=[job_id]).get()
    rows = {row.idempotency_key: str(row.id) for row in _batch_rows(job_id)}
    assert len(rows) == 3
    assert rows[item_key] != early

    # Sent after, it replays the client's own row, not the batch item's.
    assert classify() == early


class _FailingOrtSession:
    """Stand-in ONNX Runtime session whose ``run`` always raises."""

    def run(self, *_args: object, **_kwargs: object) -> list[object]:
        raise RuntimeError("simulated ONNX Runtime failure")


def _break_classifier(service) -> None:
    """Make tiny_classifier's only format (FP32, no fallback) fail every run."""
    bundle = service.get(task="classification", name="tiny_classifier")
    bundle.sessions["fp32"].session = _FailingOrtSession()


def test_unavailable_model_fails_items_not_the_inline_job(
    client: TestClient,
) -> None:
    """A model with no format left fails each item with model_unavailable."""
    _break_classifier(client.app.state.model_service)

    response = client.post(
        "/api/v1/batch",
        files=_files(2),
        data={"task": "classify", "model": "tiny_classifier"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert (body["total"], body["processed"]) == (2, 2)
    assert (body["succeeded"], body["failed"]) == (0, 2)
    for item in body["items"]:
        assert item["status"] == "failed"
        assert item["error"]["code"] == "model_unavailable"
        assert item["result"] is None
    assert _batch_rows(body["job_id"]) == []


def test_unavailable_model_fails_items_not_the_worker_job(
    client: TestClient,
) -> None:
    """On the worker, an open breaker is a per-item failure too."""
    from api.worker import get_worker_resources

    _break_classifier(get_worker_resources().service)

    response = client.post(
        "/api/v1/batch",
        files=_files(3),
        data={"task": "classify", "model": "tiny_classifier"},
    )
    assert response.status_code == 202, response.text
    job = client.get(f"/api/v1/batch/{response.json()['job_id']}").json()

    assert job["status"] == "completed"
    assert (job["succeeded"], job["failed"]) == (0, 3)
    assert {item["error"]["code"] for item in job["items"]} == {"model_unavailable"}


# --- worker edge cases -------------------------------------------------------


def test_worker_skips_an_unknown_or_expired_job(client: TestClient) -> None:
    from api.worker import run_batch_job

    summary = run_batch_job.apply(args=["no-such-job"]).get()
    assert summary == {"job_id": "no-such-job", "status": "missing"}


def test_expired_image_fails_only_its_item(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.worker import run_batch_job

    job_id = _queue_without_worker(client, monkeypatch)
    fakeredis.FakeRedis(server=redis_server).hdel(f"batch:job:{job_id}:inputs", "1")

    run_batch_job.apply(args=[job_id]).get()
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert (job["status"], job["succeeded"], job["failed"]) == ("completed", 2, 1)
    assert job["items"][1]["error"]["code"] == "input_expired"
    assert len(_batch_rows(job_id)) == 2


def test_worker_without_catalog_fails_the_job(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api import worker

    job_id = _queue_without_worker(client, monkeypatch)
    resources = worker.get_worker_resources()
    no_catalog = dataclasses.replace(
        resources,
        database_settings=dataclasses.replace(
            resources.database_settings, enabled=False
        ),
    )
    monkeypatch.setattr(worker, "get_worker_resources", lambda: no_catalog)

    assert worker.run_batch_job.apply(args=[job_id]).get()["status"] == "failed"
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "Catalog database is disabled"
    assert job["items"] == []


def test_store_failure_mid_job_marks_it_failed_and_reraises(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Celery records the error; clients polling the job see it failed."""
    from api.worker import run_batch_job

    job_id = _queue_without_worker(client, monkeypatch)
    monkeypatch.setattr(
        batch_service.BatchJobStore,
        "record_item",
        mock.Mock(side_effect=redis.ConnectionError("redis write failed")),
    )

    with pytest.raises(redis.ConnectionError, match="redis write failed"):
        run_batch_job.apply(args=[job_id], throw=True)
    job = client.get(f"/api/v1/batch/{job_id}").json()
    assert job["status"] == "failed"
    assert job["error"] == "Batch job failed; see worker logs"


def test_last_retry_logs_when_the_job_cannot_be_marked_failed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from api import worker

    job_id = _queue_without_worker(client, monkeypatch)
    monkeypatch.setattr(
        worker, "get_worker_resources", mock.Mock(side_effect=RuntimeError("no ORT"))
    )
    monkeypatch.setattr(
        worker, "load_api_settings", mock.Mock(side_effect=ValueError("bad env"))
    )

    with caplog.at_level(logging.ERROR, logger=worker.logger.name):
        result = worker.run_batch_job.apply(
            args=[job_id], retries=worker.STARTUP_MAX_RETRIES, throw=False
        )
    assert isinstance(result.result, RuntimeError)
    assert f"Could not mark batch job {job_id} failed" in caplog.text
    assert client.get(f"/api/v1/batch/{job_id}").json()["status"] == "queued"


def test_unexpected_item_error_is_reported_without_details(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        batch_service,
        "run_inference",
        mock.Mock(side_effect=RuntimeError("secret /srv/models path")),
    )
    with caplog.at_level(logging.ERROR, logger=batch_service.logger.name):
        response = client.post(
            "/api/v1/batch",
            files=_files(2),
            data={"task": "classify", "name": "tiny_classifier"},
        )

    assert response.status_code == 200, response.text
    errors = [item["error"] for item in response.json()["items"]]
    assert (
        errors
        == [{"code": "internal_error", "message": "An unexpected error occurred"}] * 2
    )
    assert "secret" not in response.text
    assert "secret /srv/models path" in caplog.text


def test_greyscale_batch_image_is_converted_and_classified(
    client: TestClient,
) -> None:
    grey = encode_jpeg(fixed_rgb_image().convert("L"))
    response = client.post(
        "/api/v1/batch",
        files=[("files", ("grey.jpg", grey, "image/jpeg"))],
        data={"task": "classify", "name": "tiny_classifier"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["succeeded"] == 1
