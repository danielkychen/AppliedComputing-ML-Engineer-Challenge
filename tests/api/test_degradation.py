"""G5: format fallback, circuit breakers, health report and catalog outages."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from api.services.circuit_breaker import BreakerSettings, CircuitBreaker
from api.services.health_service import build_health_report
from api.settings import load_api_settings
from models.db.repositories.predictions import list_predictions
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.serving_metadata import BUNDLE_INT8_NAME
from tests.api.bundle_fixtures import (
    register_catalog_for_bundle,
    solid_jpeg,
    write_bundle,
)

# Connection refused at once: nothing listens on port 1.
UNREACHABLE_REDIS_URL = "redis://127.0.0.1:1/0"
UNREACHABLE_POSTGRES_URL = "postgresql+psycopg://user:pass@127.0.0.1:1/catalog"


class FakeClock:
    """Monotonic clock the tests move by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FailingSession:
    """Stand-in ONNX Runtime session whose ``run`` always raises."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, *_args: object, **_kwargs: object) -> list[object]:
        self.calls += 1
        raise RuntimeError("simulated ONNX Runtime failure")


def _classify(client: TestClient, name: str, **data: str):
    return client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data={"name": name, **data},
    )


def _sample(metric: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(metric, labels) or 0.0


async def _redis_ok(_url: str, **_kwargs: object) -> str:
    return "ok"


def _bundle(
    tmp_path: Path,
    name: str,
    *,
    default_format: str = "fp32",
    corrupt_int8: bool = False,
) -> Path:
    """Register a catalog row and write one classifier bundle; return its root."""
    models_dir = tmp_path / "serving" / "models"
    model_id = register_catalog_for_bundle(
        name=name,
        model_type="classification",
        weights=tmp_path / f"{name}.pt",
    )
    bundle_dir = write_bundle(
        models_dir,
        name=name,
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=model_id,
        default_format=default_format,
    )
    if corrupt_int8:
        (bundle_dir / BUNDLE_INT8_NAME).write_bytes(b"not an onnx graph")
    return models_dir


@pytest.fixture
def start_api(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., TestClient]]:
    """Return a function that starts the app on a models dir with extra env."""
    clients: list[TestClient] = []

    def _start(models_dir: Path, **env: str) -> TestClient:
        monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
        monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        from api.main import app

        reset_engine()
        init_db(load_database_settings())
        client = TestClient(app, headers={"X-API-Key": "test-api-key"})
        client.__enter__()
        clients.append(client)
        return client

    assert catalog_db
    yield _start
    for client in clients:
        client.__exit__(None, None, None)
    reset_engine()


# --- Circuit breaker ---------------------------------------------------------


def _breaker(clock: FakeClock, *, threshold: int = 3) -> CircuitBreaker:
    return CircuitBreaker(
        BreakerSettings(
            failure_threshold=threshold, window_seconds=10, cooldown_seconds=30
        ),
        clock=clock,
    )


def _fail(breaker: CircuitBreaker) -> None:
    ticket = breaker.acquire()
    assert ticket is not None
    breaker.record_failure(ticket)


def _succeed(breaker: CircuitBreaker) -> None:
    ticket = breaker.acquire()
    assert ticket is not None
    breaker.record_success(ticket)


def test_breaker_opens_after_failures_in_window_and_recovers() -> None:
    clock = FakeClock()
    breaker = _breaker(clock)
    _fail(breaker)
    _fail(breaker)
    assert breaker.state == "closed"
    _fail(breaker)
    assert breaker.state == "open"
    assert breaker.acquire() is None
    assert not breaker.available
    assert breaker.retry_after_seconds() == 30

    clock.now += 29.5
    assert breaker.retry_after_seconds() == 1
    clock.now += 0.5
    assert breaker.state == "half_open"
    probe = breaker.acquire()
    assert probe is not None and probe.probe
    breaker.record_failure(probe)
    assert breaker.state == "open", "a failed probe reopens at once"

    clock.now += 30
    _succeed(breaker)
    assert breaker.state == "closed"
    assert breaker.retry_after_seconds() == 0


def test_breaker_ignores_failures_outside_the_window() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, threshold=2)
    _fail(breaker)
    clock.now += 11
    _fail(breaker)
    assert breaker.state == "closed"
    clock.now += 1
    _fail(breaker)
    assert breaker.state == "open"


def test_intermittent_failures_inside_the_window_open_the_breaker() -> None:
    """Successes in the closed state do not reset the failure window."""
    clock = FakeClock()
    breaker = _breaker(clock)
    for _ in range(2):
        _fail(breaker)
        clock.now += 1
        _succeed(breaker)
        _succeed(breaker)
        clock.now += 1
    assert breaker.state == "closed"
    _fail(breaker)
    assert breaker.state == "open"


def test_late_success_does_not_close_a_breaker_that_opened_meanwhile() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, threshold=2)
    slow = breaker.acquire()
    assert slow is not None
    _fail(breaker)
    _fail(breaker)
    assert breaker.state == "open"

    breaker.record_success(slow)
    assert breaker.state == "open"
    assert breaker.retry_after_seconds() == 30

    # A late failure from before the opening does not count twice either.
    clock.now += 30
    breaker.record_failure(slow)
    assert breaker.state == "half_open"


def test_only_one_half_open_probe_runs_at_a_time() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, threshold=1)
    _fail(breaker)
    clock.now += 30

    probe = breaker.acquire()
    assert probe is not None and probe.probe
    assert breaker.acquire() is None, "others wait until the probe reports"
    assert not breaker.available
    assert breaker.retry_after_seconds() == 1

    breaker.record_success(probe)
    assert breaker.state == "closed"
    assert breaker.available
    first = breaker.acquire()
    second = breaker.acquire()
    assert first is not None and second is not None
    assert not first.probe and not second.probe


def test_a_probe_that_never_reports_is_given_up_after_a_cooldown() -> None:
    clock = FakeClock()
    breaker = _breaker(clock, threshold=1)
    _fail(breaker)
    clock.now += 30
    lost = breaker.acquire()
    assert lost is not None and lost.probe

    clock.now += 30
    replacement = breaker.acquire()
    assert replacement is not None and replacement.probe
    breaker.record_success(replacement)
    assert breaker.state == "closed"

    breaker.record_failure(lost)
    assert breaker.state == "closed", "the abandoned probe is from an old generation"


def _half_open_with_replaced_probe(clock: FakeClock):
    """Open, wait out the cool-down, take probe A, let it time out, take probe B."""
    breaker = _breaker(clock, threshold=1)
    _fail(breaker)
    clock.now += 30
    probe_a = breaker.acquire()
    assert probe_a is not None and probe_a.probe
    clock.now += 30
    probe_b = breaker.acquire()
    assert probe_b is not None and probe_b.probe
    assert probe_b.probe_id != probe_a.probe_id
    assert probe_b.generation == probe_a.generation
    return breaker, probe_a, probe_b


def test_late_failure_from_an_abandoned_probe_is_ignored() -> None:
    clock = FakeClock()
    breaker, probe_a, probe_b = _half_open_with_replaced_probe(clock)

    breaker.record_failure(probe_a)

    assert breaker.state == "half_open"
    assert breaker.acquire() is None, "probe B is still the active probe"
    breaker.record_success(probe_b)
    assert breaker.state == "closed"


def test_late_success_from_an_abandoned_probe_is_ignored() -> None:
    clock = FakeClock()
    breaker, probe_a, probe_b = _half_open_with_replaced_probe(clock)

    breaker.record_success(probe_a)

    assert breaker.state == "half_open"
    assert breaker.acquire() is None, "probe B is still the active probe"
    breaker.record_failure(probe_b)
    assert breaker.state == "open"
    assert breaker.retry_after_seconds() == 30


def test_breaker_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVING_BREAKER_FAILURES", "3")
    monkeypatch.setenv("SERVING_BREAKER_WINDOW_SECONDS", "20")
    monkeypatch.setenv("SERVING_BREAKER_COOLDOWN_SECONDS", "7")
    breaker = load_api_settings().serving.breaker
    assert breaker == BreakerSettings(
        failure_threshold=3, window_seconds=20.0, cooldown_seconds=7.0
    )

    monkeypatch.setenv("SERVING_BREAKER_FAILURES", "0")
    with pytest.raises(ValueError, match="SERVING_BREAKER_FAILURES"):
        load_api_settings()


# --- Format fallback ---------------------------------------------------------


def test_corrupt_int8_falls_back_to_fp32(
    tmp_path: Path, start_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt INT8 graph no longer stops startup; FP32 serves, degraded."""
    name = "g5_corrupt_int8"
    models_dir = _bundle(tmp_path, name, default_format="int8", corrupt_int8=True)
    monkeypatch.setattr("api.services.health_service.check_redis", _redis_ok)
    client = start_api(models_dir)
    labels = {"model": name, "version": "1", "from_format": "int8", "to_format": "fp32"}
    before = _sample("model_fallback_total", **labels)

    response = _classify(client, name)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["degraded"] is True
    assert body["variant"] == "fp32"
    assert body["prediction"]["format"] == "fp32"
    assert body["prediction"]["degraded"] is True
    assert body["prediction_id"] is not None
    assert _sample("model_fallback_total", **labels) == before + 1

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    report = health.json()
    assert report["status"] == "degraded"
    [model] = report["models"]
    assert model["status"] == "degraded"
    assert model["format"] == "fp32"
    assert model["default_format"] == "int8"
    assert "int8 failed to load" in model["reasons"][0]
    assert any(name in warning for warning in report["warnings"])


def test_int8_runtime_failures_fall_back_then_open_its_breaker(
    tmp_path: Path, start_api
) -> None:
    """INT8 errors fall back per request; after N, INT8 is skipped entirely."""
    name = "g5_int8_runtime"
    models_dir = _bundle(tmp_path, name, default_format="int8")
    client = start_api(models_dir, SERVING_BREAKER_FAILURES="2")
    bundle = client.app.state.model_service.get(task="classification", name=name)
    failing = FailingSession()
    bundle.sessions["int8"].session = failing

    for _ in range(3):
        response = _classify(client, name)
        assert response.status_code == 200, response.text
        assert response.json()["degraded"] is True
        assert response.json()["variant"] == "fp32"

    assert failing.calls == 2, "the open breaker skips INT8 on the third request"
    assert bundle.breaker_for("int8").state == "open"
    assert _sample("model_breaker_open", model=name, version="1", format="int8") == 1


def test_access_log_names_the_format_that_answered(tmp_path: Path, start_api) -> None:
    """After an INT8 failure the access line says fp32 and degraded, not int8."""
    from api.utils.logging import ACCESS_LOGGER_NAME

    name = "g5_access_log"
    client = start_api(_bundle(tmp_path, name, default_format="int8"))
    bundle = client.app.state.model_service.get(task="classification", name=name)
    bundle.sessions["int8"].session = FailingSession()

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    collect = _Collect()
    logger = logging.getLogger(ACCESS_LOGGER_NAME)
    saved = (logger.level, logger.disabled)
    logger.disabled = False
    logger.setLevel(logging.INFO)
    logger.addHandler(collect)
    try:
        response = _classify(client, name)
    finally:
        logger.removeHandler(collect)
        logger.setLevel(saved[0])
        logger.disabled = saved[1]

    assert response.status_code == 200, response.text
    [record] = [r for r in records if getattr(r, "path", None) == "/api/v1/classify"]
    assert record.model == name
    assert record.format == "fp32"
    assert record.degraded is True


def test_version_unavailable_gauge_is_decided_per_worker(
    tmp_path: Path, start_api
) -> None:
    """The gauge is 1 only when every format this worker can use is open."""
    name = "g5_version_gauge"
    client = start_api(
        _bundle(tmp_path, name, default_format="int8"), SERVING_BREAKER_FAILURES="1"
    )
    bundle = client.app.state.model_service.get(task="classification", name=name)
    labels = {"model": name, "version": "1"}

    bundle.sessions["int8"].session = FailingSession()
    assert _classify(client, name).status_code == 200
    assert bundle.breaker_for("int8").state == "open"
    assert _sample("model_breaker_open", format="int8", **labels) == 1
    assert _sample("model_version_unavailable", **labels) == 0, "fp32 still serves"

    bundle.sessions["fp32"].session = FailingSession()
    assert _classify(client, name).status_code == 503
    assert _sample("model_version_unavailable", **labels) == 1

    for fmt in ("int8", "fp32"):
        bundle.breakers[fmt] = CircuitBreaker(bundle.breaker_settings)
    client.get("/api/v1/health")
    assert _sample("model_version_unavailable", **labels) == 0, "health refreshes it"


def test_repeated_failures_open_breaker_and_return_503_with_retry_after(
    tmp_path: Path, start_api
) -> None:
    """FP32 has no fallback: failures answer 503, then the breaker skips it."""
    name = "g5_fp32_breaker"
    models_dir = _bundle(tmp_path, name)
    client = start_api(
        models_dir,
        SERVING_BREAKER_FAILURES="2",
        SERVING_BREAKER_COOLDOWN_SECONDS="45",
    )
    bundle = client.app.state.model_service.get(task="classification", name=name)
    failing = FailingSession()
    bundle.sessions["fp32"].session = failing

    first = _classify(client, name)
    assert first.status_code == 503
    assert first.json()["error"]["code"] == "model_unavailable"
    assert first.headers["Retry-After"] == "1"
    second = _classify(client, name)
    assert second.status_code == 503

    third = _classify(client, name)
    assert third.status_code == 503
    assert failing.calls == 2, "an open breaker answers without running"
    assert 40 <= int(third.headers["Retry-After"]) <= 45
    assert "circuit breaker open" in third.json()["error"]["message"]
    assert "request_id" in third.json()["error"]

    health = client.get("/health")
    assert health.status_code == 503
    report = health.json()
    assert report["status"] == "unavailable"
    [model] = report["models"]
    assert model["status"] == "unavailable"
    assert model["format"] is None
    assert 40 <= model["retry_after_seconds"] <= 45


def test_fp32_default_never_falls_back_to_int8(tmp_path: Path, start_api) -> None:
    name = "g5_no_int8_fallback"
    models_dir = _bundle(tmp_path, name)
    client = start_api(models_dir)
    bundle = client.app.state.model_service.get(task="classification", name=name)
    bundle.sessions["fp32"].session = FailingSession()

    response = _classify(client, name)

    assert response.status_code == 503
    assert bundle.fallback_chain() == ["fp32"]


# --- Redis and catalog outages ----------------------------------------------


def test_health_ok_when_everything_is_reachable(
    tmp_path: Path, start_api, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "g5_all_ok"
    monkeypatch.setattr("api.services.health_service.check_redis", _redis_ok)
    client = start_api(_bundle(tmp_path, name))

    report = client.get("/api/v1/health").json()

    assert report["status"] == "ok"
    assert report["database"] == "ok"
    assert report["redis"] == "ok"
    assert report["warnings"] == []
    assert report["models"][0]["status"] == "ok"
    assert report["models"][0]["format"] == "fp32"


def test_redis_down_still_serves_with_warning_in_health(
    tmp_path: Path, start_api
) -> None:
    name = "g5_redis_down"
    client = start_api(_bundle(tmp_path, name), REDIS_URL=UNREACHABLE_REDIS_URL)

    response = _classify(client, name)
    assert response.status_code == 200, response.text
    assert response.json()["degraded"] is False

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    report = health.json()
    assert report["status"] == "degraded"
    assert report["redis"] == "unreachable"
    assert report["database"] == "ok"
    assert report["models"][0]["status"] == "ok"
    assert any("redis unreachable" in warning for warning in report["warnings"])


def test_postgres_down_still_serves_and_health_shows_database_unreachable(
    tmp_path: Path, start_api
) -> None:
    """Catalog rows were cached at startup, so an outage only skips logging."""
    name = "g5_postgres_down"
    client = start_api(_bundle(tmp_path, name))
    app = client.app
    healthy = app.state.database_settings
    bundle = app.state.model_service.get(task="classification", name=name)
    assert bundle.catalog is not None, "startup resolved the catalog row"
    before = _sample("prediction_log_failures_total", model=name)

    app.state.database_settings = dataclasses.replace(
        healthy, url=UNREACHABLE_POSTGRES_URL, connect_timeout_s=1
    )
    try:
        response = _classify(
            client, name, idempotency_key="g5-db-down", request_id="req-db-down"
        )
        health = client.get("/api/v1/health")
    finally:
        app.state.database_settings = healthy
        reset_engine()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prediction_id"] is None
    assert body["model_id"] == str(bundle.catalog.id)
    assert body["request_id"] == "req-db-down"
    assert body["prediction"]["task"] == "classify"
    assert _sample("prediction_log_failures_total", model=name) == before + 1

    assert health.status_code == 200
    report = health.json()
    assert report["database"] == "unreachable"
    assert report["status"] == "degraded"
    assert any("catalog database unreachable" in w for w in report["warnings"])

    with get_session() as session:
        assert list_predictions(session, model_id=str(bundle.catalog.id)) == []


def test_catalog_down_before_row_is_cached_serves_unlogged_then_recovers(
    tmp_path: Path, start_api
) -> None:
    """A row startup could not read is retried on later requests."""
    name = "g5_catalog_cold"
    client = start_api(_bundle(tmp_path, name))
    app = client.app
    healthy = app.state.database_settings
    bundle = app.state.model_service.get(task="classification", name=name)
    bundle.catalog = None  # as if the catalog was down at startup
    before = _sample("prediction_log_failures_total", model=name)

    app.state.database_settings = dataclasses.replace(
        healthy, url=UNREACHABLE_POSTGRES_URL, connect_timeout_s=1
    )
    try:
        outage = _classify(client, name, idempotency_key="g5-cold-1")
    finally:
        app.state.database_settings = healthy
        reset_engine()

    assert outage.status_code == 200, outage.text
    assert outage.json()["prediction_id"] is None
    assert outage.json()["alias"] is None
    assert _sample("prediction_log_failures_total", model=name) == before + 1

    recovered = _classify(client, name, idempotency_key="g5-cold-2")
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["prediction_id"] is not None
    assert recovered.json()["alias"] == "production_ready"
    assert bundle.catalog is not None


def test_health_report_status_rules() -> None:
    from api.services.health_service import ModelHealth

    def entry(status: str) -> ModelHealth:
        return ModelHealth(
            model="m",
            version="1",
            status=status,
            format=None if status == "unavailable" else "fp32",
            default_format="fp32",
            retry_after_seconds=None,
            reasons=[] if status == "ok" else ["why"],
        )

    def status_of(**kwargs: object) -> str:
        defaults = {"database": "ok", "redis": "ok", "models": [entry("ok")]}
        return build_health_report(**{**defaults, **kwargs}).status

    assert status_of() == "ok"
    assert status_of(database="disabled") == "ok"
    assert status_of(models=[]) == "ok"
    assert status_of(database="unreachable") == "degraded"
    assert status_of(models=[entry("ok"), entry("unavailable")]) == "degraded"
    assert status_of(models=[entry("unavailable")]) == "unavailable"
