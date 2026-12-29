"""Every inference request writes one prediction row to Postgres."""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from api.middleware.auth import hash_api_key
from api.settings import ENV_API_KEYS
from models.db.repositories.predictions import list_predictions
from models.db.session import get_session
from tests.integration.conftest import (
    CLASSIFIER,
    DETECTOR,
    ClientFactory,
    RedisKeys,
    image_sha256,
    random_jpeg,
)


def _rows(correlation_id: str):
    """Return the prediction rows logged under an ``X-Request-ID`` value."""
    with get_session() as session:
        return list_predictions(session, correlation_id=correlation_id)


def test_each_classify_request_writes_one_row_even_when_cached(
    client: TestClient, serving_bundles: dict[str, str], redis_keys: RedisKeys
) -> None:
    image = random_jpeg()
    redis_keys.track(f"ml-api:cache:result:*:{image_sha256(image)}:*")
    bodies = []
    request_ids = [f"h2-classify-{uuid.uuid4().hex}" for _ in range(2)]
    for request_id in request_ids:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", image, "image/jpeg")},
            data={"model": CLASSIFIER, "top_k": "2"},
            headers={"X-Request-ID": request_id},
        )
        assert response.status_code == 200, response.text
        bodies.append(response.json())

    assert [body["cached"] for body in bodies] == [False, True]
    for request_id, body in zip(request_ids, bodies, strict=True):
        rows = _rows(request_id)
        assert len(rows) == 1
        row = rows[0]
        assert str(row.model_id) == serving_bundles[CLASSIFIER]
        assert str(row.id) == body["prediction_id"]
        assert row.source == "api"
        assert row.prediction == body["prediction"]


def test_detect_request_writes_one_row(
    client: TestClient, serving_bundles: dict[str, str], redis_keys: RedisKeys
) -> None:
    image = random_jpeg()
    redis_keys.track(f"ml-api:cache:result:*:{image_sha256(image)}:*")
    request_id = f"h2-detect-{uuid.uuid4().hex}"

    response = client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", image, "image/jpeg")},
        data={"model": DETECTOR},
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200, response.text
    rows = _rows(request_id)
    assert len(rows) == 1
    assert str(rows[0].id) == response.json()["prediction_id"]
    assert str(rows[0].model_id) == serving_bundles[DETECTOR]
    assert rows[0].model_name == DETECTOR


@pytest.mark.parametrize("field", ["idempotency_key", "request_id"])
def test_retry_keys_are_unique_per_client(
    make_client: ClientFactory, redis_keys: RedisKeys, field: str
) -> None:
    """Two clients share a value under the Postgres unique indexes."""
    other_key = f"h2-{uuid.uuid4().hex}"
    redis_keys.track(f"*{hash_api_key(other_key)}*")
    client = make_client(**{ENV_API_KEYS: f"{hash_api_key(other_key)}:free"})
    image = random_jpeg()
    redis_keys.track(f"ml-api:cache:result:*:{image_sha256(image)}:*")
    # Longer than the column, so it only fits in its stored form.
    value = f"h2-retry-{uuid.uuid4().hex}".ljust(200, "x")

    def classify(headers: dict[str, str]) -> dict:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", image, "image/jpeg")},
            data={"model": CLASSIFIER, field: value},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        return response.json()

    other = {"X-API-Key": other_key}
    first, second = classify({}), classify(other)
    assert first["prediction_id"] and second["prediction_id"]
    assert first["prediction_id"] != second["prediction_id"]
    assert classify({})["prediction_id"] == first["prediction_id"]
    assert classify(other)["prediction_id"] == second["prediction_id"]
    if field == "request_id":
        assert classify({})["request_id"] == value
