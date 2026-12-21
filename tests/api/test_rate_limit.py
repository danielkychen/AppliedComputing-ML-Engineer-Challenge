"""Tiered API keys and sliding-window rate limiting (G9)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.middleware.auth import (
    ENV_API_KEY,
    ENV_API_KEY_DEFAULT_TIER,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    hash_api_key,
    load_api_key_store,
    require_api_key,
)
from api.middleware.rate_limit import (
    ENV_RATE_LIMIT_TIERS,
    ENV_RATE_LIMIT_WINDOW_SECONDS,
    RateLimitMiddleware,
    check_rate_limit,
    clear_rate_limit_state,
    get_redis_client,
    set_redis_client,
)


@pytest.fixture(autouse=True)
def _reset_rate_limit_state() -> Iterator[None]:
    clear_rate_limit_state()
    yield
    clear_rate_limit_state()


def _configure_tier_limits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    free: int = 2,
    pro: int = 3,
    internal: int = 4,
    window_seconds: int = 60,
) -> None:
    monkeypatch.setenv(
        ENV_RATE_LIMIT_TIERS,
        f"free:{free},pro:{pro},internal:{internal}",
    )
    monkeypatch.setenv(ENV_RATE_LIMIT_WINDOW_SECONDS, str(window_seconds))
    clear_rate_limit_state()


def _build_app(*, redis_client=None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, redis_client=redis_client)

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/secure", dependencies=[Depends(require_api_key)])
    def secure() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def test_legacy_api_key_maps_to_default_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "legacy-secret")
    monkeypatch.delenv(ENV_API_KEYS, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    monkeypatch.setenv(ENV_API_KEY_DEFAULT_TIER, "free")
    _configure_tier_limits(monkeypatch, free=2)
    clear_rate_limit_state()

    app = _build_app()
    with TestClient(app) as client:
        headers = {"X-API-Key": "legacy-secret"}
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 200
        limited = client.get("/ping", headers=headers)
        assert limited.status_code == 429
        assert limited.headers["Retry-After"]
        assert limited.headers["X-RateLimit-Limit"] == "2"
        assert limited.headers["X-RateLimit-Remaining"] == "0"
        assert "X-RateLimit-Reset" in limited.headers


@pytest.mark.parametrize(
    ("tier", "limit"),
    [
        ("free", 2),
        ("pro", 3),
        ("internal", 4),
    ],
)
def test_each_tier_hits_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
    tier: str,
    limit: int,
) -> None:
    plaintext = f"key-for-{tier}"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:{tier}")
    _configure_tier_limits(monkeypatch, free=2, pro=3, internal=4)
    set_redis_client(fake_redis)

    app = _build_app(redis_client=fake_redis)
    headers = {"X-API-Key": plaintext}
    with TestClient(app) as client:
        for _ in range(limit):
            response = client.get("/ping", headers=headers)
            assert response.status_code == 200
            assert response.headers["X-RateLimit-Limit"] == str(limit)
        denied = client.get("/ping", headers=headers)
        assert denied.status_code == 429
        assert denied.headers["X-RateLimit-Limit"] == str(limit)
        assert denied.headers["X-RateLimit-Remaining"] == "0"


def test_bad_key_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_API_KEY, "good-key")
    clear_rate_limit_state()
    app = _build_app()
    with TestClient(app) as client:
        response = client.post("/secure", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_missing_key_on_secure_route_returns_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "good-key")
    clear_rate_limit_state()
    app = _build_app()
    with TestClient(app) as client:
        response = client.post("/secure")
    assert response.status_code == 401


def test_api_keys_file_loads_hashed_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plaintext = "file-key"
    digest = hash_api_key(plaintext)
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"# comment\n{digest}:pro\n")
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEYS, raising=False)
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(keys_file))
    _configure_tier_limits(monkeypatch, pro=2)
    clear_rate_limit_state()

    app = _build_app()
    headers = {"X-API-Key": plaintext}
    with TestClient(app) as client:
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 429


def test_limits_shared_across_two_apps_on_one_fakeredis(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
) -> None:
    plaintext = "shared-key"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:free")
    _configure_tier_limits(monkeypatch, free=3)
    set_redis_client(fake_redis)

    app_a = _build_app(redis_client=fake_redis)
    app_b = _build_app(redis_client=fake_redis)
    headers = {"X-API-Key": plaintext}

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        assert client_a.get("/ping", headers=headers).status_code == 200
        assert client_b.get("/ping", headers=headers).status_code == 200
        assert client_a.get("/ping", headers=headers).status_code == 200
        denied = client_b.get("/ping", headers=headers)
        assert denied.status_code == 429
        assert denied.headers["X-RateLimit-Limit"] == "3"


class _BrokenRedis:
    """Redis stand-in that always fails, forcing the memory fallback."""

    def pipeline(self, *args, **kwargs) -> _BrokenRedis:
        return self

    def watch(self, *args, **kwargs):
        return True

    def unwatch(self):
        return True

    def multi(self):
        return None

    def reset(self):
        return None

    def zcount(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def zrangebyscore(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def zremrangebyscore(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def zcard(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def zadd(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def expire(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def zrange(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def execute(self):
        raise ConnectionError("redis down")

    def zrem(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def ping(self):
        raise ConnectionError("redis down")


def test_redis_down_falls_back_to_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    plaintext = "memory-fallback-key"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:free")
    _configure_tier_limits(monkeypatch, free=2)
    broken = _BrokenRedis()
    set_redis_client(broken)

    first = check_rate_limit(digest, "free", redis_client=broken)
    second = check_rate_limit(digest, "free", redis_client=broken)
    third = check_rate_limit(digest, "free", redis_client=broken)
    assert first.allowed and first.backend == "memory"
    assert second.allowed and second.backend == "memory"
    assert not third.allowed
    assert third.backend == "memory"
    assert third.retry_after >= 1

    app = _build_app(redis_client=broken)
    headers = {"X-API-Key": plaintext}
    with TestClient(app) as client:
        # Memory buckets already hold two hits from check_rate_limit above.
        assert client.get("/ping", headers=headers).status_code == 429


def test_health_is_exempt_from_rate_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "probe-key")
    _configure_tier_limits(monkeypatch, free=1)
    clear_rate_limit_state()
    app = _build_app()
    headers = {"X-API-Key": "probe-key"}
    with TestClient(app) as client:
        assert client.get("/health", headers=headers).status_code == 200
        assert client.get("/health", headers=headers).status_code == 200
        # Non-exempt path still limited.
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 429


def test_main_app_keeps_legacy_api_key(
    monkeypatch: pytest.MonkeyPatch, catalog_db: Path
) -> None:
    from api.main import app

    monkeypatch.setenv(ENV_API_KEY, "test-api-key")
    _configure_tier_limits(monkeypatch, free=100)
    clear_rate_limit_state()
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        response = client.get("/api/v1/catalog/datasets")
    assert response.status_code == 200
    assert "X-RateLimit-Limit" in response.headers


def test_hashed_tier_wins_over_legacy_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plaintext = "shared-secret"
    digest = hash_api_key(plaintext)
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"{digest}:pro\n")
    monkeypatch.setenv(ENV_API_KEY, plaintext)
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(keys_file))
    monkeypatch.setenv(ENV_API_KEY_DEFAULT_TIER, "free")
    clear_rate_limit_state()
    assert load_api_key_store()[digest] == "pro"


def test_same_timestamp_requests_count_separately(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
) -> None:
    plaintext = "same-tick-key"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:free")
    _configure_tier_limits(monkeypatch, free=2)
    now = 1_700_000_000.123456
    first = check_rate_limit(digest, "free", now=now, redis_client=fake_redis)
    second = check_rate_limit(digest, "free", now=now, redis_client=fake_redis)
    third = check_rate_limit(digest, "free", now=now, redis_client=fake_redis)
    assert first.allowed and first.backend == "redis"
    assert second.allowed and second.remaining == 0
    assert not third.allowed
    assert third.backend == "redis"
    assert fake_redis.zcard(f"ratelimit:{digest}") == 2


def test_denied_redis_request_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
) -> None:
    plaintext = "deny-no-record"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:free")
    _configure_tier_limits(monkeypatch, free=1)
    allowed = check_rate_limit(digest, "free", redis_client=fake_redis)
    denied = check_rate_limit(digest, "free", redis_client=fake_redis)
    assert allowed.allowed
    assert not denied.allowed
    assert fake_redis.zcard(f"ratelimit:{digest}") == 1


def test_watch_retry_exhaustion_fails_closed_without_marking_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
) -> None:
    from redis.exceptions import WatchError

    import api.middleware.rate_limit as rate_limit

    plaintext = "watch-contention"
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:free")
    _configure_tier_limits(monkeypatch, free=10)
    set_redis_client(fake_redis)

    class _AlwaysConflictPipeline:
        def __init__(self, client):
            self._client = client

        def watch(self, *args, **kwargs):
            return True

        def zcount(self, *args, **kwargs):
            return 0

        def zrangebyscore(self, *args, **kwargs):
            return []

        def multi(self):
            return None

        def zremrangebyscore(self, *args, **kwargs):
            return 0

        def zadd(self, *args, **kwargs):
            return 1

        def expire(self, *args, **kwargs):
            return True

        def execute(self):
            raise WatchError("simulated contention")

        def unwatch(self):
            return True

        def reset(self):
            return None

    monkeypatch.setattr(
        fake_redis, "pipeline", lambda *a, **k: _AlwaysConflictPipeline(fake_redis)
    )
    monkeypatch.setattr(rate_limit, "_REDIS_WATCH_RETRIES", 3)

    decision = check_rate_limit(digest, "free", redis_client=fake_redis)
    assert not decision.allowed
    assert decision.backend == "redis"
    assert get_redis_client() is fake_redis
    assert fake_redis.zcard(f"ratelimit:{digest}") == 0


def test_redis_reconnects_after_cooldown(
    monkeypatch: pytest.MonkeyPatch,
    fake_redis: fakeredis.FakeRedis,
) -> None:
    import api.middleware.rate_limit as rate_limit

    attempts = {"n": 0}

    class _FlakyRedis:
        @staticmethod
        def from_url(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise ConnectionError("redis starting")
            return fake_redis

    monkeypatch.setattr("redis.Redis", _FlakyRedis)
    clock = {"now": 100.0}
    monkeypatch.setattr(rate_limit.time, "monotonic", lambda: clock["now"])
    clear_rate_limit_state()

    assert get_redis_client() is None
    assert get_redis_client() is None
    assert attempts["n"] == 1

    clock["now"] = 100.0 + rate_limit._REDIS_RETRY_SECONDS + 0.01
    assert get_redis_client() is fake_redis
    assert attempts["n"] == 2
