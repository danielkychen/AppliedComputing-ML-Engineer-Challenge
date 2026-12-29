"""Tiered API keys and the async moving-window rate limiter."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from limits.aio.storage import MemoryStorage, RedisStorage
from limits.errors import StorageError
from prometheus_client import REGISTRY

import api.middleware.rate_limit as rate_limit
import api.services.redis_pool as redis_pool
from api.middleware.auth import hash_api_key, require_api_key
from api.middleware.rate_limit import RateLimitMiddleware, TieredRateLimiter
from api.settings import (
    ENV_API_KEY,
    ENV_API_KEY_DEFAULT_TIER,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    ENV_RATE_LIMIT_TIERS,
    ENV_RATE_LIMIT_WINDOW_SECONDS,
    ApiKeyGrant,
    ApiKeyRole,
    RateLimitSettings,
    load_api_settings,
)


def _configure_tier_limits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    free: int = 2,
    pro: int = 3,
    internal: int = 4,
    window_seconds: int = 60,
) -> None:
    monkeypatch.setenv(
        ENV_RATE_LIMIT_TIERS, f"free:{free},pro:{pro},internal:{internal}"
    )
    monkeypatch.setenv(ENV_RATE_LIMIT_WINDOW_SECONDS, str(window_seconds))


def _use_hashed_key(monkeypatch: pytest.MonkeyPatch, plaintext: str, tier: str) -> str:
    digest = hash_api_key(plaintext)
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{digest}:{tier}")
    return digest


def _redis_storage(server: fakeredis.FakeServer) -> RedisStorage:
    """Return the limiter's real Redis storage, backed by a fakeredis server."""
    pool = fakeredis.FakeAsyncRedis(server=server).connection_pool
    return RedisStorage(
        "async+redis://fake:6379/0",
        implementation="redispy",
        wrap_exceptions=True,
        connection_pool=pool,
    )


class _BrokenStorage(MemoryStorage):
    """Storage that fails like ``RedisStorage`` with Redis down."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def acquire_entry(self, *args, **kwargs) -> bool:
        self.calls += 1
        raise StorageError(ConnectionError("redis down"))


class _SlowStorage(MemoryStorage):
    """Storage whose writes wait until the test releases them."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def acquire_entry(self, *args, **kwargs) -> bool:
        self.entered.set()
        await self.release.wait()
        return await super().acquire_entry(*args, **kwargs)


def _build_app(*, storage=None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware, storage=storage)

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/tier")
    def tier(request: Request) -> dict[str, str | None]:
        return {"user_tier": getattr(request.state, "user_tier", None)}

    @app.post("/secure", dependencies=[Depends(require_api_key)])
    def secure() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


@pytest.fixture
def redis_server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


def test_legacy_api_key_maps_to_default_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "legacy-secret")
    monkeypatch.delenv(ENV_API_KEYS, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    monkeypatch.setenv(ENV_API_KEY_DEFAULT_TIER, "free")
    _configure_tier_limits(monkeypatch, free=2)

    app = _build_app(storage=MemoryStorage())
    headers = {"X-API-Key": "legacy-secret", "X-Request-ID": "req-429"}
    with TestClient(app) as client:
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 200
        limited = client.get("/ping", headers=headers)
    assert limited.status_code == 429
    assert limited.json() == {
        "error": {
            "code": "rate_limited",
            "message": "Rate limit exceeded",
            "request_id": "req-429",
        }
    }
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["X-RateLimit-Limit"] == "2"
    assert limited.headers["X-RateLimit-Remaining"] == "0"
    assert "X-RateLimit-Reset" in limited.headers


@pytest.mark.parametrize(("tier", "limit"), [("free", 2), ("pro", 3), ("internal", 4)])
def test_each_tier_hits_configured_limit(
    monkeypatch: pytest.MonkeyPatch,
    redis_server: fakeredis.FakeServer,
    tier: str,
    limit: int,
) -> None:
    plaintext = f"key-for-{tier}"
    _use_hashed_key(monkeypatch, plaintext, tier)
    _configure_tier_limits(monkeypatch, free=2, pro=3, internal=4)

    app = _build_app(storage=_redis_storage(redis_server))
    headers = {"X-API-Key": plaintext}
    with TestClient(app) as client:
        for used in range(1, limit + 1):
            response = client.get("/ping", headers=headers)
            assert response.status_code == 200
            assert response.headers["X-RateLimit-Limit"] == str(limit)
            assert response.headers["X-RateLimit-Remaining"] == str(limit - used)
            assert "Retry-After" not in response.headers
        denied = client.get("/ping", headers=headers)
        assert denied.status_code == 429
        assert denied.headers["X-RateLimit-Limit"] == str(limit)
        assert denied.headers["X-RateLimit-Remaining"] == "0"
        assert app.state.rate_limiter.redis_available is True


def test_user_tier_is_set_on_request_state(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_hashed_key(monkeypatch, "tier-key", "pro")
    _configure_tier_limits(monkeypatch)
    with TestClient(_build_app(storage=MemoryStorage())) as client:
        response = client.get("/tier", headers={"X-API-Key": "tier-key"})
    assert response.json() == {"user_tier": "pro"}


def test_rejection_increments_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_hashed_key(monkeypatch, "metric-key", "internal")
    _configure_tier_limits(monkeypatch, internal=1)
    labels = {"tier": "internal"}
    before = REGISTRY.get_sample_value("rate_limit_rejections_total", labels) or 0.0

    with TestClient(_build_app(storage=MemoryStorage())) as client:
        headers = {"X-API-Key": "metric-key"}
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 429
        assert client.get("/ping", headers=headers).status_code == 429

    after = REGISTRY.get_sample_value("rate_limit_rejections_total", labels)
    assert after == before + 2


def test_bad_key_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_API_KEY, "good-key")
    with TestClient(_build_app(storage=MemoryStorage())) as client:
        response = client.post("/secure", headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_missing_key_on_secure_route_returns_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "good-key")
    with TestClient(_build_app(storage=MemoryStorage())) as client:
        response = client.post("/secure")
    assert response.status_code == 401


def test_api_keys_file_loads_hashed_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plaintext = "file-key"
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"# comment\n{hash_api_key(plaintext)}:pro\n")
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEYS, raising=False)
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(keys_file))
    _configure_tier_limits(monkeypatch, pro=2)

    headers = {"X-API-Key": plaintext}
    with TestClient(_build_app(storage=MemoryStorage())) as client:
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 200
        assert client.get("/ping", headers=headers).status_code == 429


def test_limits_shared_across_two_apps_on_one_redis(
    monkeypatch: pytest.MonkeyPatch,
    redis_server: fakeredis.FakeServer,
) -> None:
    plaintext = "shared-key"
    _use_hashed_key(monkeypatch, plaintext, "free")
    _configure_tier_limits(monkeypatch, free=3)

    app_a = _build_app(storage=_redis_storage(redis_server))
    app_b = _build_app(storage=_redis_storage(redis_server))
    headers = {"X-API-Key": plaintext}
    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        assert client_a.get("/ping", headers=headers).status_code == 200
        assert client_b.get("/ping", headers=headers).status_code == 200
        assert client_a.get("/ping", headers=headers).status_code == 200
        denied = client_b.get("/ping", headers=headers)
    assert denied.status_code == 429
    assert denied.headers["X-RateLimit-Limit"] == "3"


def test_redis_down_falls_back_to_memory_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plaintext = "memory-fallback-key"
    _use_hashed_key(monkeypatch, plaintext, "free")
    _configure_tier_limits(monkeypatch, free=2)
    clock = {"now": 1000.0}
    monkeypatch.setattr(redis_pool.time, "monotonic", lambda: clock["now"])
    broken = _BrokenStorage()

    app = _build_app(storage=broken)
    headers = {"X-API-Key": plaintext}
    with caplog.at_level(logging.WARNING, logger=rate_limit.__name__):
        with TestClient(app) as client:
            assert client.get("/ping", headers=headers).status_code == 200
            clock["now"] += redis_pool.REDIS_RETRY_SECONDS + 1
            assert client.get("/ping", headers=headers).status_code == 200
            denied = client.get("/ping", headers=headers)
    assert denied.status_code == 429
    assert denied.headers["X-RateLimit-Limit"] == "2"
    # Redis was retried after the cooldown, skipped inside it, and the
    # outage logged once.
    assert broken.calls == 2
    assert app.state.rate_limiter.redis_available is False
    warnings = [r for r in caplog.records if "Redis unreachable" in r.getMessage()]
    assert len(warnings) == 1


def test_redis_recovery_switches_back_from_memory(
    monkeypatch: pytest.MonkeyPatch,
    redis_server: fakeredis.FakeServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr(redis_pool.time, "monotonic", lambda: clock["now"])
    settings = RateLimitSettings(
        window_seconds=60, tier_limits={"free": 5}, redis_url="redis://fake:6379/0"
    )
    limiter = TieredRateLimiter(settings, storage=_redis_storage(redis_server))

    async def scenario() -> list[str]:
        backends = [(await limiter.check("k", "free")).backend]
        redis_server.connected = False
        backends.append((await limiter.check("k", "free")).backend)
        redis_server.connected = True
        backends.append((await limiter.check("k", "free")).backend)
        clock["now"] += redis_pool.REDIS_RETRY_SECONDS + 1
        backends.append((await limiter.check("k", "free")).backend)
        return backends

    with caplog.at_level(logging.INFO, logger=rate_limit.__name__):
        assert asyncio.run(scenario()) == ["redis", "memory", "memory", "redis"]
    assert limiter.redis_available is True
    messages = [r.getMessage() for r in caplog.records]
    assert sum("Redis unreachable" in m for m in messages) == 1
    assert sum("reachable again" in m for m in messages) == 1


def test_slow_redis_does_not_block_other_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plaintext = "slow-redis-key"
    _use_hashed_key(monkeypatch, plaintext, "free")
    _configure_tier_limits(monkeypatch, free=5)

    async def scenario() -> None:
        slow = _SlowStorage()
        transport = httpx.ASGITransport(app=_build_app(storage=slow))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            keyed = asyncio.create_task(
                client.get("/ping", headers={"X-API-Key": plaintext})
            )
            await asyncio.wait_for(slow.entered.wait(), timeout=5)
            # The keyed request is parked inside the limiter; others still run.
            health = await asyncio.wait_for(client.get("/health"), timeout=2)
            unkeyed = await asyncio.wait_for(client.get("/tier"), timeout=2)
            assert health.status_code == 200
            assert unkeyed.status_code == 200
            assert not keyed.done()
            slow.release.set()
            assert (await asyncio.wait_for(keyed, timeout=5)).status_code == 200

    asyncio.run(scenario())


def test_health_is_exempt_from_rate_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "probe-key")
    _configure_tier_limits(monkeypatch, free=1)
    headers = {"X-API-Key": "probe-key"}
    with TestClient(_build_app(storage=MemoryStorage())) as client:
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
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        response = client.get("/api/v1/catalog/datasets")
    assert response.status_code == 200
    assert "X-RateLimit-Limit" in response.headers


def test_hashed_entry_wins_over_legacy_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plaintext = "shared-secret"
    digest = hash_api_key(plaintext)
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"{digest}:pro\n")
    monkeypatch.setenv(ENV_API_KEY, plaintext)
    monkeypatch.setenv(ENV_API_KEYS_FILE, str(keys_file))
    monkeypatch.setenv(ENV_API_KEY_DEFAULT_TIER, "free")
    # The legacy default role is admin; the listed entry must not gain it.
    assert load_api_settings().api_key_store[digest] == ApiKeyGrant(
        "pro", ApiKeyRole.INFERENCE
    )


@pytest.mark.parametrize("raw_key", [b"wrong", "caf\u00e9".encode("latin-1")])
def test_unknown_key_returns_401_with_legacy_key_set(
    monkeypatch: pytest.MonkeyPatch, raw_key: bytes
) -> None:
    monkeypatch.setenv(ENV_API_KEY, "legacy-secret")
    monkeypatch.delenv(ENV_API_KEYS, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    app = _build_app(storage=MemoryStorage())
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/secure", headers={b"X-API-Key": raw_key})
    assert response.status_code == 401


def test_denied_request_is_not_recorded(redis_server: fakeredis.FakeServer) -> None:
    settings = RateLimitSettings(
        window_seconds=60, tier_limits={"free": 1}, redis_url="redis://fake:6379/0"
    )
    limiter = TieredRateLimiter(settings, storage=_redis_storage(redis_server))

    async def scenario() -> list[bool]:
        return [(await limiter.check("k", "free")).allowed for _ in range(3)]

    assert asyncio.run(scenario()) == [True, False, False]
    keys = fakeredis.FakeRedis(server=redis_server).keys("LIMITS:*")
    assert len(keys) == 1
    assert fakeredis.FakeRedis(server=redis_server).llen(keys[0]) == 1
