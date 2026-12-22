"""R4 rate limits and G10 cache entries live in a real Redis server (H2)."""

from __future__ import annotations

import json

import redis
from fastapi.testclient import TestClient

from api.middleware.auth import hash_api_key
from api.services.cache_service import KEY_PREFIX, models_cache_key
from tests.integration.conftest import (
    CACHE_TTL_SECONDS,
    CLASSIFIER,
    ClientFactory,
    RedisKeys,
    image_sha256,
    random_jpeg,
)

_LIMIT = 3


def test_rate_limit_window_is_stored_in_redis_and_survives_a_restart(
    make_client: ClientFactory, api_key: str, redis_keys: RedisKeys
) -> None:
    client = make_client(RATE_LIMIT_TIERS=f"free:{_LIMIT}")

    responses = [client.get("/api/v1/models") for _ in range(_LIMIT)]

    assert [r.status_code for r in responses] == [200] * _LIMIT
    assert [r.headers["X-RateLimit-Remaining"] for r in responses] == ["2", "1", "0"]
    assert client.app.state.rate_limiter.redis_available is True
    window_keys = redis_keys.matching(f"*{hash_api_key(api_key)}*")
    assert window_keys, "the moving window should be a Redis key"
    redis_client = redis_keys.client
    assert sum(redis_client.llen(key) for key in window_keys) == _LIMIT

    # A new lifespan has a new limiter with empty process memory; only the
    # Redis window can still know this key is out of quota.
    client.__exit__(None, None, None)
    restarted = make_client(RATE_LIMIT_TIERS=f"free:{_LIMIT}")
    denied = restarted.get("/api/v1/models")

    assert denied.status_code == 429
    assert denied.json()["error"]["code"] == "rate_limited"
    assert int(denied.headers["Retry-After"]) >= 1


def test_classify_result_is_cached_in_redis_with_a_ttl(
    client: TestClient, redis_keys: RedisKeys
) -> None:
    image = random_jpeg()
    pattern = f"{KEY_PREFIX}:result:*:{CLASSIFIER}:1:fp32:{image_sha256(image)}:*"
    redis_keys.track(pattern)
    assert redis_keys.matching(pattern) == []

    def classify():
        return client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", image, "image/jpeg")},
            data={"model": CLASSIFIER, "top_k": "2"},
        )

    first = classify()

    assert first.status_code == 200, first.text
    assert first.json()["cached"] is False
    keys = redis_keys.matching(pattern)
    assert len(keys) == 1
    redis_client: redis.Redis = redis_keys.client
    assert 0 < redis_client.ttl(keys[0]) <= CACHE_TTL_SECONDS
    stored = json.loads(redis_client.get(keys[0]))
    assert stored["prediction"] == first.json()["prediction"]

    second = classify()

    assert second.status_code == 200, second.text
    assert second.json()["cached"] is True
    assert second.json()["prediction"] == first.json()["prediction"]


def test_model_list_is_cached_in_redis(
    client: TestClient, redis_keys: RedisKeys
) -> None:
    key = models_cache_key(client.app.state.model_service)

    response = client.get("/api/v1/models")

    assert response.status_code == 200, response.text
    redis_client: redis.Redis = redis_keys.client
    assert 0 < redis_client.ttl(key) <= CACHE_TTL_SECONDS
    body = response.json()
    assert body.pop("cached") is False
    assert json.loads(redis_client.get(key)) == body
    assert client.get("/api/v1/models").json()["cached"] is True
