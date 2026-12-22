"""Fixtures that run the API against real Postgres and Redis (H2).

``postgres_db`` (a migrated throwaway database) and ``redis_url`` come from
``tests/conftest.py`` and skip when either server is unreachable. The tiny
ONNX bundles come from ``tests/api/bundle_fixtures.py`` and are registered in
the throwaway catalog, so the app loads them from disk at startup.

Redis is shared, not throwaway, so nothing here flushes it. Each test uses
its own API key, random images and Celery queue, sets short TTLs, and the
``redis_keys`` fixture deletes the keys a test registers.
"""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import redis
from celery import Celery
from fastapi.testclient import TestClient

from api.middleware.auth import hash_api_key
from api.services.cache_service import models_cache_key
from tests.api.bundle_fixtures import (
    fixed_rgb_image,
    register_catalog_for_bundle,
    write_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASSIFIER = "tiny_classifier"
DETECTOR = "tiny_yolo"
CACHE_TTL_SECONDS = 120
BATCH_INLINE_MAX_IMAGES = 2
WORKER_STOP_TIMEOUT_S = 15
HIGH_TIER_LIMITS = "free:100000,pro:100000,internal:100000"

# Settings a developer ``.env`` may set that would change what these tests
# exercise. ``make test-integration`` loads ``.env``, so clear them here.
_CLEARED_ENV = (
    "API_KEYS",
    "API_KEYS_FILE",
    "SERVING_FORMAT_OVERRIDES",
    "SERVING_VERSION_PINS",
    "CELERY_BROKER_URL",
    "CELERY_RESULT_BACKEND",
)

ClientFactory = Callable[..., TestClient]


def random_jpeg() -> bytes:
    """Return a JPEG of random pixels, so cache keys differ per test and run.

    Returns:
        Encoded JPEG bytes of a 48x48 image from ``fixed_rgb_image``.
    """
    buf = io.BytesIO()
    fixed_rgb_image(seed=uuid.uuid4().int).save(buf, format="JPEG")
    return buf.getvalue()


def image_sha256(image: bytes) -> str:
    """Return the upload digest the result cache puts in its keys (G10).

    Args:
        image: Uploaded image bytes.

    Returns:
        Lowercase SHA-256 hex digest.
    """
    return hashlib.sha256(image).hexdigest()


@dataclass
class RedisKeys:
    """Key patterns a test created, deleted from Redis at teardown.

    Attributes:
        client: Sync client on the test Redis server.
        patterns: Glob patterns passed to ``SCAN MATCH``.
    """

    client: redis.Redis
    patterns: list[str] = field(default_factory=list)

    def track(self, *patterns: str) -> None:
        """Register glob patterns to delete after the test.

        Args:
            patterns: Redis ``SCAN MATCH`` patterns.
        """
        self.patterns.extend(patterns)

    def matching(self, pattern: str) -> list[str]:
        """Return the keys that match ``pattern``.

        Args:
            pattern: Redis ``SCAN MATCH`` pattern.

        Returns:
            Matching key names, sorted.
        """
        return sorted(
            key.decode() if isinstance(key, bytes) else key
            for key in self.client.scan_iter(match=pattern, count=500)
        )

    def delete_tracked(self) -> None:
        """Delete every key that matches a tracked pattern."""
        for pattern in self.patterns:
            keys = self.matching(pattern)
            if keys:
                self.client.delete(*keys)


@pytest.fixture
def redis_client(redis_url: str) -> Iterator[redis.Redis]:
    """Yield a sync client on the test Redis server.

    Args:
        redis_url: URL of the reachable Redis server.

    Yields:
        Connected redis-py client.
    """
    client = redis.Redis.from_url(redis_url)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def redis_keys(redis_client: redis.Redis) -> Iterator[RedisKeys]:
    """Yield a tracker whose patterns are deleted after the test.

    Args:
        redis_client: Sync client on the test Redis server.

    Yields:
        Key tracker for this test.
    """
    tracker = RedisKeys(redis_client)
    try:
        yield tracker
    finally:
        tracker.delete_tracked()


@pytest.fixture
def serving_bundles(
    tmp_path: Path, postgres_db: str, monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    """Write a tiny classifier and a tiny YOLO bundle, registered in Postgres.

    Args:
        tmp_path: Pytest temp directory holding the bundle tree.
        postgres_db: URL of the migrated throwaway catalog.
        monkeypatch: Pytest monkeypatch used to point serving at the bundles.

    Returns:
        Catalog model ids keyed by bundle name.
    """
    del postgres_db
    models_dir = tmp_path / "serving" / "models"
    ids: dict[str, str] = {}
    for name, task, labels in (
        (CLASSIFIER, "classification", ["cat", "dog", "bird"]),
        (DETECTOR, "object_detection", ["cone", "sign"]),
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
    return ids


@pytest.fixture
def api_key(
    redis_url: str, redis_keys: RedisKeys, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Configure a per-test API key and the Redis-backed API settings.

    The key is unique, so its rate-limit window in Redis is this test's own.

    Args:
        redis_url: URL of the reachable Redis server (exported as
            ``REDIS_URL`` by its fixture).
        redis_keys: Tracker; the key's rate-limit entries are deleted after.
        monkeypatch: Pytest monkeypatch used to set API settings.

    Returns:
        The plaintext API key.
    """
    del redis_url
    for name in _CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    key = f"h2-{uuid.uuid4().hex}"
    monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("API_KEY_DEFAULT_TIER", "free")
    monkeypatch.setenv("RATE_LIMIT_TIERS", HIGH_TIER_LIMITS)
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_TTL_SECONDS", str(CACHE_TTL_SECONDS))
    monkeypatch.setenv("BATCH_INLINE_MAX_IMAGES", str(BATCH_INLINE_MAX_IMAGES))
    monkeypatch.setenv("BATCH_RESULT_TTL_SECONDS", "600")
    redis_keys.track(f"*{hash_api_key(key)}*")
    return key


@pytest.fixture
def make_client(
    api_key: str,
    serving_bundles: dict[str, str],
    redis_keys: RedisKeys,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ClientFactory]:
    """Return a factory that starts the app with extra environment settings.

    Each call runs the app lifespan again (settings, migrations, bundles,
    Redis pool), the same as restarting the API process. The model-list
    cache entry of each started app is deleted after the test.

    ``api_key`` comes first so a missing Redis skips the test before the
    Postgres database and bundles are built.

    Args:
        api_key: Plaintext API key sent on every request.
        serving_bundles: Bundles on disk, registered in Postgres.
        redis_keys: Tracker for the model-list cache entries.
        monkeypatch: Pytest monkeypatch used for the extra settings.

    Yields:
        Factory taking ``NAME=value`` settings and returning a started client.
    """
    del serving_bundles
    from api.main import app

    clients: list[TestClient] = []

    def factory(**env: str) -> TestClient:
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        client = TestClient(app, headers={"X-API-Key": api_key})
        client.__enter__()
        clients.append(client)
        redis_keys.track(models_cache_key(client.app.state.model_service))
        return client

    yield factory
    for client in reversed(clients):
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client: ClientFactory) -> TestClient:
    """Return the app started on Postgres, Redis and the tiny bundles.

    Args:
        make_client: Client factory.

    Returns:
        Started test client.
    """
    return make_client()


@dataclass(frozen=True)
class CeleryWorker:
    """A Celery worker process consuming this test's own queue.

    Attributes:
        process: The worker subprocess.
        queue: Queue name the API publishes to and the worker consumes.
        log_path: File holding the worker's stdout and stderr.
    """

    process: subprocess.Popen[bytes]
    queue: str
    log_path: Path

    def log(self) -> str:
        """Return the worker log so far."""
        return self.log_path.read_text(errors="replace")


def _reset_celery_publisher(app: Celery) -> None:
    """Drop Celery's cached broker pool and routing after a config change.

    Celery caches the default queue, router and producer pool on first use,
    so a changed ``task_default_queue`` or broker URL is otherwise ignored.

    Args:
        app: Celery application whose configuration changed.
    """
    app.close()
    app.__dict__.pop("amqp", None)


@pytest.fixture
def celery_worker(
    api_key: str,
    serving_bundles: dict[str, str],
    redis_keys: RedisKeys,
    tmp_path: Path,
) -> Iterator[CeleryWorker]:
    """Start ``celery -A api.worker worker`` on a queue only this test uses.

    The worker inherits the test's environment: the throwaway catalog, the
    bundle directory and ``REDIS_URL`` as broker, result backend and store.

    Args:
        api_key: Configures the API settings the worker loads too.
        serving_bundles: Bundles on disk, registered in Postgres.
        redis_keys: Tracker; the queue's broker keys are deleted after.
        tmp_path: Directory for the worker log.

    Yields:
        The running worker.
    """
    del api_key, serving_bundles
    from api.settings import load_api_settings
    from api.worker import celery_app, configure_celery_app

    queue = f"h2-batch-{uuid.uuid4().hex}"
    # The queue list and kombu's binding sets for it; kombu's global
    # ``_kombu.binding_deadlines`` set is shared, so it stays.
    redis_keys.track(
        queue, f"_kombu.binding.{queue}", f"_kombu.binding_permanent.{queue}"
    )
    configure_celery_app(celery_app, load_api_settings())
    saved_queue = celery_app.conf.task_default_queue
    celery_app.conf.task_default_queue = queue
    _reset_celery_publisher(celery_app)

    log_path = tmp_path / "celery-worker.log"
    env = {**os.environ, "DATABASE_LOAD_DOTENV": "false", "PYTHONUNBUFFERED": "1"}
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "api.worker",
                "worker",
                "--queues",
                queue,
                "--pool",
                "solo",
                "--hostname",
                f"{queue}@%h",
                "--without-gossip",
                "--without-mingle",
                "--without-heartbeat",
                "--loglevel",
                "INFO",
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    worker = CeleryWorker(process=process, queue=queue, log_path=log_path)
    try:
        yield worker
    finally:
        celery_app.conf.task_default_queue = saved_queue
        _reset_celery_publisher(celery_app)
        process.terminate()
        try:
            process.wait(timeout=WORKER_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def wait_for(
    predicate: Callable[[], bool], *, timeout_s: float, interval_s: float = 0.25
) -> bool:
    """Poll ``predicate`` until it returns ``True`` or ``timeout_s`` passes.

    Args:
        predicate: Condition to poll.
        timeout_s: Seconds to wait in total.
        interval_s: Seconds between polls.

    Returns:
        Whether the predicate became true in time.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return predicate()
