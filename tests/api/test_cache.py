"""Redis result and model-list cache (G10)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import anyio
import fakeredis
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from api.deps import get_result_cache
from api.services.cache_service import (
    KEY_PREFIX,
    ResultCache,
    models_cache_key,
    result_cache_key,
)
from models.db.repositories.predictions import list_predictions
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.serving_metadata import BUNDLE_INT8_NAME
from tests.api.bundle_fixtures import (
    register_catalog_for_bundle,
    solid_jpeg,
    write_bundle,
)

API_HEADERS = {"X-API-Key": "test-api-key"}


# --- helpers ----------------------------------------------------------------


def _sample(name: str, labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _cache_count(cache: str, result: str) -> float:
    return _sample("cache_requests_total", {"cache": cache, "result": result})


def _inference_count(model: str, version: str = "1") -> float:
    return _sample(
        "inference_duration_seconds_count",
        {"model": model, "version": version, "format": "fp32"},
    )


def _classify(client: TestClient, image: bytes | None = None, **data: str):
    return client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", image or solid_jpeg(), "image/jpeg")},
        data={"model": "tiny_classifier", **data},
    )


def _detect(client: TestClient, image: bytes | None = None, **data: str):
    return client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", image or solid_jpeg(), "image/jpeg")},
        data=data,
    )


# --- fixtures ---------------------------------------------------------------


@pytest.fixture
def serving_bundles(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    """Two versions of a tiny classifier and one tiny YOLO, catalog-backed."""
    models_dir = tmp_path / "serving" / "models"
    ids = {
        "clf_v1": register_catalog_for_bundle(
            name="tiny_classifier",
            model_type="classification",
            weights=tmp_path / "clf_v1.pt",
            alias=None,
        ),
        "clf_v2": register_catalog_for_bundle(
            name="tiny_classifier",
            model_type="classification",
            weights=tmp_path / "clf_v2.pt",
        ),
        "det": register_catalog_for_bundle(
            name="tiny_yolo",
            model_type="object_detection",
            weights=tmp_path / "det.pt",
        ),
    }
    for version, key in (("1", "clf_v1"), ("2", "clf_v2")):
        write_bundle(
            models_dir,
            name="tiny_classifier",
            version=version,
            task="classification",
            class_labels=["cat", "dog", "bird"],
            image_size=32,
            model_id=ids[key],
        )
    write_bundle(
        models_dir,
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone", "sign"],
        image_size=32,
        model_id=ids["det"],
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    monkeypatch.setenv("SERVING_VERSION_PINS", "tiny_classifier=1")
    return ids


@pytest.fixture
def redis_server() -> fakeredis.FakeServer:
    """One in-process Redis server per test."""
    return fakeredis.FakeServer()


@pytest.fixture
def result_cache(redis_server: fakeredis.FakeServer) -> ResultCache:
    """A result cache on the fake Redis server."""
    return ResultCache(fakeredis.FakeAsyncRedis(server=redis_server), ttl_seconds=120)


@pytest.fixture
def client(serving_bundles: dict[str, str], result_cache: ResultCache):
    """The real app, with the result cache dependency on fakeredis."""
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    app.dependency_overrides[get_result_cache] = lambda: result_cache
    try:
        with TestClient(app, headers=API_HEADERS) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_result_cache, None)
        reset_engine()


# --- keys -------------------------------------------------------------------


def test_result_key_names_model_version_format_and_image() -> None:
    digest = hashlib.sha256(b"image").hexdigest()
    key = result_cache_key(
        image_sha256=digest,
        model="resnet50",
        version="2",
        fmt="fp32",
        options={"top_k": 5},
    )
    assert key.startswith(f"{KEY_PREFIX}:result:v1:resnet50:2:fp32:{digest}:")


def test_result_key_changes_with_each_input() -> None:
    base = {
        "image_sha256": "a" * 64,
        "model": "m",
        "version": "1",
        "fmt": "fp32",
        "options": {"conf": 0.25, "iou": 0.45},
    }
    key = result_cache_key(**base)
    assert result_cache_key(**base) == key
    assert result_cache_key(**{**base, "options": {"iou": 0.45, "conf": 0.25}}) == key
    for change in (
        {"image_sha256": "b" * 64},
        {"model": "other"},
        {"version": "2"},
        {"fmt": "int8"},
        {"options": {"conf": 0.5, "iou": 0.45}},
    ):
        assert result_cache_key(**{**base, **change}) != key


def _fake_service(*, pins: dict[str, str], metrics: dict, reverse: bool = False):
    bundles = [
        SimpleNamespace(
            name="m",
            version=version,
            default_format="fp32",
            sessions={"fp32": object()},
            metadata={"version": version, "validate_metrics": metrics},
        )
        for version in ("1", "2")
    ]
    if reverse:
        bundles.reverse()
    return SimpleNamespace(bundles=bundles, settings=SimpleNamespace(version_pins=pins))


def test_models_key_follows_the_loaded_registry() -> None:
    key = models_cache_key(_fake_service(pins={}, metrics={"top1": 0.9}))
    assert key.startswith(f"{KEY_PREFIX}:models:v1:")
    assert (
        models_cache_key(_fake_service(pins={}, metrics={"top1": 0.9}, reverse=True))
        == key
    )
    assert models_cache_key(_fake_service(pins={"m": "1"}, metrics={})) != key
    assert models_cache_key(_fake_service(pins={}, metrics={"top1": 0.8})) != key


# --- result cache through the API -------------------------------------------


def test_repeated_classify_is_a_hit_and_skips_inference(
    client: TestClient, serving_bundles: dict[str, str]
) -> None:
    hits = _cache_count("result", "hit")
    misses = _cache_count("result", "miss")
    runs = _inference_count("tiny_classifier")

    first = _classify(client)
    second = _classify(client)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    first_body, second_body = first.json(), second.json()
    assert first_body["cached"] is False
    assert second_body["cached"] is True
    assert second_body["prediction"] == first_body["prediction"]
    assert second_body["confidence"] == first_body["confidence"]
    assert second_body["latency_ms"] == first_body["latency_ms"]
    assert second_body["version"] == "1"
    assert second_body["prediction_id"] != first_body["prediction_id"]

    assert _inference_count("tiny_classifier") == runs + 1
    assert _cache_count("result", "miss") == misses + 1
    assert _cache_count("result", "hit") == hits + 1

    # A hit still logs a prediction row for the request.
    with get_session() as session:
        rows = list_predictions(session, model_id=serving_bundles["clf_v1"])
    assert len(rows) == 2


def test_changing_version_misses(client: TestClient) -> None:
    runs_v1 = _inference_count("tiny_classifier", "1")
    runs_v2 = _inference_count("tiny_classifier", "2")

    assert _classify(client, version="1").json()["cached"] is False
    v2 = _classify(client, version="2").json()
    assert v2["cached"] is False
    assert v2["version"] == "2"
    assert _classify(client, version="2").json()["cached"] is True

    assert _inference_count("tiny_classifier", "1") == runs_v1 + 1
    assert _inference_count("tiny_classifier", "2") == runs_v2 + 1


def test_changing_options_or_image_misses(client: TestClient) -> None:
    assert _classify(client, top_k="1").json()["cached"] is False
    two = _classify(client, top_k="2").json()
    assert two["cached"] is False
    assert len(two["prediction"]["top_k"]) == 2
    assert _classify(client, top_k="2").json()["cached"] is True
    other_image = _classify(client, image=solid_jpeg(value=200), top_k="2")
    assert other_image.json()["cached"] is False


def test_detect_uses_the_same_cached_field(client: TestClient) -> None:
    runs = _inference_count("tiny_yolo")
    first = _detect(client, conf="0.25")
    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    assert _detect(client, conf="0.25").json()["cached"] is True
    assert _detect(client, conf="0.5").json()["cached"] is False
    assert _detect(client, conf="0.25", iou="0.6").json()["cached"] is False
    assert _inference_count("tiny_yolo") == runs + 3


def test_idempotent_replay_is_not_reported_as_cached(client: TestClient) -> None:
    first = _classify(client, idempotency_key="cache-replay")
    replay = _classify(client, idempotency_key="cache-replay")
    assert replay.json()["prediction_id"] == first.json()["prediction_id"]
    assert replay.json()["cached"] is False


def test_cached_entries_expire_after_the_ttl(
    client: TestClient, redis_server: fakeredis.FakeServer
) -> None:
    _classify(client)
    sync = fakeredis.FakeRedis(server=redis_server)
    [key] = sync.keys(f"{KEY_PREFIX}:result:*")
    assert 0 < sync.ttl(key) <= 120


def test_corrupt_cached_value_is_a_miss_and_is_replaced(
    client: TestClient, redis_server: fakeredis.FakeServer
) -> None:
    first = _classify(client).json()
    sync = fakeredis.FakeRedis(server=redis_server)
    [key] = sync.keys(f"{KEY_PREFIX}:result:*")
    sync.set(key, b"not json")
    misses = _cache_count("result", "miss")

    again = _classify(client).json()

    assert again["cached"] is False
    assert again["prediction"] == first["prediction"]
    assert _cache_count("result", "miss") == misses + 1
    assert json.loads(sync.get(key))["prediction"] == first["prediction"]


def test_degraded_result_is_not_cached(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    result_cache: ResultCache,
    redis_server: fakeredis.FakeServer,
) -> None:
    """A G5 FP32 fallback must not be stored under the INT8 key."""
    from api.main import app

    name = "cache_degraded"
    models_dir = tmp_path / "serving" / "models"
    bundle_dir = write_bundle(
        models_dir,
        name=name,
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=register_catalog_for_bundle(
            name=name, model_type="classification", weights=tmp_path / "d.pt"
        ),
        default_format="int8",
    )
    (bundle_dir / BUNDLE_INT8_NAME).write_bytes(b"not an onnx graph")
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    labels = {"model": name, "version": "1", "from_format": "int8", "to_format": "fp32"}
    fallbacks = _sample("model_fallback_total", labels)
    runs = _sample(
        "inference_duration_seconds_count",
        {"model": name, "version": "1", "format": "fp32"},
    )

    reset_engine()
    init_db(load_database_settings())
    app.dependency_overrides[get_result_cache] = lambda: result_cache
    try:
        with TestClient(app, headers=API_HEADERS) as test_client:
            first = _classify(test_client, model=name)
            second = _classify(test_client, model=name)
    finally:
        app.dependency_overrides.pop(get_result_cache, None)
        reset_engine()

    for response in (first, second):
        assert response.status_code == 200, response.text
        assert response.json()["degraded"] is True
        assert response.json()["prediction"]["format"] == "fp32"
        assert response.json()["cached"] is False
    # The second request ran inference again instead of reading the cache.
    assert _sample("model_fallback_total", labels) == fallbacks + 2
    assert (
        _sample(
            "inference_duration_seconds_count",
            {"model": name, "version": "1", "format": "fp32"},
        )
        == runs + 2
    )
    sync = fakeredis.FakeRedis(server=redis_server)
    assert sync.keys(f"{KEY_PREFIX}:result:*") == []


# --- model list -------------------------------------------------------------


def test_models_list_is_cached(client: TestClient) -> None:
    hits = _cache_count("models", "hit")
    first = client.get("/api/v1/models")
    second = client.get("/api/v1/models")

    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["models"] == first.json()["models"]
    assert _cache_count("models", "hit") == hits + 1


def test_corrupt_models_entry_is_a_miss_and_is_replaced(
    client: TestClient, redis_server: fakeredis.FakeServer
) -> None:
    first = client.get("/api/v1/models").json()
    sync = fakeredis.FakeRedis(server=redis_server)
    [key] = sync.keys(f"{KEY_PREFIX}:models:*")

    for corrupt in (b"[]", json.dumps({"models": "not-a-list"})):
        sync.set(key, corrupt)
        misses = _cache_count("models", "miss")
        again = client.get("/api/v1/models").json()
        assert again["cached"] is False
        assert again["models"] == first["models"]
        assert _cache_count("models", "miss") == misses + 1

    assert client.get("/api/v1/models").json()["cached"] is True


# --- Redis down -------------------------------------------------------------


def test_redis_down_serves_without_cache_and_warns_once(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    result_cache: ResultCache,
    caplog: pytest.LogCaptureFixture,
) -> None:
    redis_server.connected = False
    hits = _cache_count("result", "hit")
    misses = _cache_count("result", "miss")
    runs = _inference_count("tiny_classifier")

    with caplog.at_level(logging.WARNING, logger="api.services.cache_service"):
        responses = [_classify(client) for _ in range(2)]
        models = client.get("/api/v1/models")

    assert [r.status_code for r in responses] == [200, 200]
    assert [r.json()["cached"] for r in responses] == [False, False]
    assert models.status_code == 200
    assert models.json()["cached"] is False
    assert _inference_count("tiny_classifier") == runs + 2
    assert _cache_count("result", "hit") == hits
    assert _cache_count("result", "miss") == misses
    assert result_cache.redis_available is False
    warnings = [
        r
        for r in caplog.records
        if r.name == "api.services.cache_service" and "unreachable" in r.getMessage()
    ]
    assert len(warnings) == 1


def test_cache_recovers_after_redis_returns(
    client: TestClient,
    redis_server: fakeredis.FakeServer,
    result_cache: ResultCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.services.cache_service as cache_service

    clock = {"now": 1000.0}
    monkeypatch.setattr(cache_service.time, "monotonic", lambda: clock["now"])
    redis_server.connected = False
    assert _classify(client).json()["cached"] is False

    redis_server.connected = True
    clock["now"] += cache_service.REDIS_RETRY_SECONDS + 1
    assert _classify(client).json()["cached"] is False
    assert result_cache.redis_available is True
    assert _classify(client).json()["cached"] is True


def test_unreachable_redis_through_the_real_lifespan(
    serving_bundles: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup wiring: one shared pool, and a dead Redis fails no request."""
    from api.main import app

    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    reset_engine()
    init_db(load_database_settings())
    try:
        with TestClient(app, headers=API_HEADERS) as test_client:
            response = _classify(test_client)
            models = test_client.get("/api/v1/models")
            health = test_client.get("/api/v1/health")
            state = test_client.app.state
            assert state.result_cache.enabled is True
            assert state.result_cache.redis_available is False
            assert state.rate_limiter.connection_pool is state.redis_pool
    finally:
        reset_engine()

    assert response.status_code == 200, response.text
    assert response.json()["cached"] is False
    assert models.status_code == 200
    assert models.json()["cached"] is False
    # G5's health check pings Redis through the same shared pool.
    assert health.json()["redis"] == "unreachable"


def test_disabled_cache_never_calls_redis(client: TestClient) -> None:
    from api.main import app

    disabled = ResultCache(fakeredis.FakeAsyncRedis(), enabled=False)
    # The client fixture removes this override on teardown. monkeypatch.setitem
    # would restore the fixture's fakeredis cache after that, leaking it into
    # every later test that uses the app.
    app.dependency_overrides[get_result_cache] = lambda: disabled
    assert [_classify(client).json()["cached"] for _ in range(2)] == [False, False]


# --- outside the API --------------------------------------------------------


def test_cache_is_skipped_outside_an_anyio_worker_thread(
    result_cache: ResultCache,
) -> None:
    """A sync caller with no event loop (a Celery task) just runs inference."""
    bundle = SimpleNamespace(name="m", version="1", default_format="fp32")
    calls = []

    def run():
        calls.append(1)
        return {"label": 1}, 0.5, 3.0

    handle = result_cache.for_upload(b"image", options={"top_k": 1})
    first = handle.get_or_run(bundle, run)
    second = handle.get_or_run(bundle, run)
    assert first == second == (({"label": 1}, 0.5, 3.0), False)
    assert len(calls) == 2


def _get_or_run_in_worker_thread(handle, bundle, run):
    """Call ``get_or_run`` the way routes do: from an AnyIO worker thread."""

    async def main():
        return await anyio.to_thread.run_sync(handle.get_or_run, bundle, run)

    return anyio.run(main)


@pytest.mark.parametrize(
    "stored",
    [
        ["not", "a", "dict"],
        {"prediction": "cat", "confidence": 0.5, "latency_ms": 1.0},
        {"prediction": {"label": 1}, "confidence": 0.5, "latency_ms": "fast"},
        {"prediction": {"label": 1}, "confidence": "high", "latency_ms": 1.0},
    ],
    ids=["not-a-dict", "prediction-not-a-dict", "bad-latency", "bad-confidence"],
)
def test_malformed_cached_result_is_a_miss_and_is_replaced(
    result_cache: ResultCache, redis_server: fakeredis.FakeServer, stored: object
) -> None:
    """An entry from an older or broken writer never reaches a client."""
    bundle = SimpleNamespace(name="m", version="1", default_format="fp32")
    handle = result_cache.for_upload(b"image", options={"top_k": 1})
    sync = fakeredis.FakeRedis(server=redis_server)
    sync.set(handle.key_for(bundle), json.dumps(stored))
    fresh = ({"label": 2, "format": "fp32"}, 0.9, 4.0)
    misses = _cache_count("result", "miss")

    assert _get_or_run_in_worker_thread(handle, bundle, lambda: fresh) == (
        fresh,
        False,
    )
    assert _cache_count("result", "miss") == misses + 1
    assert json.loads(sync.get(handle.key_for(bundle)))["prediction"] == fresh[0]


def test_cached_result_without_confidence_is_a_hit(
    result_cache: ResultCache, redis_server: fakeredis.FakeServer
) -> None:
    """A detection with no boxes has no confidence, and is still cacheable."""
    bundle = SimpleNamespace(name="m", version="1", default_format="fp32")
    handle = result_cache.for_upload(b"image", options={"conf": 0.9})
    empty = ({"detections": [], "format": "fp32"}, None, 3.0)
    runs = []

    def run():
        runs.append(1)
        return empty

    assert _get_or_run_in_worker_thread(handle, bundle, run) == (empty, False)
    assert _get_or_run_in_worker_thread(handle, bundle, run) == (empty, True)
    assert len(runs) == 1


def test_disabled_cache_counts_and_stores_nothing() -> None:
    cache = ResultCache.disabled()
    service = SimpleNamespace(list_models=lambda: [])
    counts = (_cache_count("result", "miss"), _cache_count("models", "miss"))

    async def use_cache():
        await cache.store("k", {"a": 1})
        found = await cache.lookup("k", cache="result", decode=dict)
        listed = await cache.model_list(service)
        return found, listed

    found, listed = asyncio.run(use_cache())
    assert cache.enabled is False
    assert found is None
    assert listed.cached is False
    assert cache.lookup_from_thread("k", cache="result", decode=dict) is None
    assert (_cache_count("result", "miss"), _cache_count("models", "miss")) == counts


def test_store_and_lookup_round_trip(result_cache: ResultCache) -> None:
    async def round_trip():
        await result_cache.store("k", {"a": 1})
        return await result_cache.lookup("k", cache="result", decode=dict)

    assert asyncio.run(round_trip()) == {"a": 1}


def test_unserialisable_value_is_not_stored(result_cache: ResultCache) -> None:
    async def store_then_lookup():
        await result_cache.store("k", {"a": object()})
        return await result_cache.lookup("k", cache="result", decode=dict)

    assert asyncio.run(store_then_lookup()) is None
