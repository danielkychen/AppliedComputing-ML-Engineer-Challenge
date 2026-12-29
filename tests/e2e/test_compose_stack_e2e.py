"""End-to-end tests through the gateway of the Compose stack.

Every request goes to the public gateway, as a client's would: inference,
a similarity query, a batch job run by the worker container, authentication,
tiered rate limits and the blocked metrics path. The Prometheus check goes
through Grafana's datasource proxy, the only monitoring port the stack publishes.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
import requests

from tests.api.bundle_fixtures import (
    SIMILARITY_GALLERY,
    TINY_CLASSIFIER,
    TINY_DETECTOR,
    TINY_SIMILARITY,
    solid_jpeg,
)
from tests.conftest import wait_for
from tests.e2e.conftest import (
    BATCH_INLINE_MAX_IMAGES,
    GRAFANA_USER,
    LIMITED_TIER,
    LIMITED_TIER_LIMIT,
    REQUEST_TIMEOUT_S,
    E2EStack,
)

# The worker loads ONNX Runtime and the bundles before its first task.
_BATCH_TIMEOUT_S = 120.0
# Prometheus resolves ml-api by DNS at start and scrapes every 15 s.
_SCRAPE_TIMEOUT_S = 120.0


def _jpeg_file(name: str = "image.jpg", value: int = 128) -> tuple[str, bytes, str]:
    """Return a ``requests`` multipart file tuple holding a small JPEG.

    Args:
        name: Upload filename.
        value: Grey level of the image.

    Returns:
        ``(filename, bytes, content type)``.
    """
    return (name, solid_jpeg(value=value), "image/jpeg")


@pytest.fixture
def client(e2e_stack: E2EStack) -> Iterator[requests.Session]:
    """Yield a session that sends the unlimited tier's key.

    Args:
        e2e_stack: The running stack.

    Yields:
        HTTP session for the gateway.
    """
    with e2e_stack.client() as session:
        yield session


def test_health_reports_every_dependency_ok(e2e_stack: E2EStack) -> None:
    response = requests.get(e2e_stack.url("/health"), timeout=REQUEST_TIMEOUT_S)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["database"], body["redis"]) == ("ok", "ok", "ok")
    assert {model["model"]: model["status"] for model in body["models"]} == {
        TINY_CLASSIFIER: "ok",
        TINY_DETECTOR: "ok",
        TINY_SIMILARITY: "ok",
    }


def test_classify_through_the_gateway(
    e2e_stack: E2EStack, client: requests.Session
) -> None:
    request_id = f"e2e-{uuid.uuid4().hex}"

    response = client.post(
        e2e_stack.url("/api/v1/classify"),
        files={"file": _jpeg_file()},
        data={"model": TINY_CLASSIFIER, "top_k": "2"},
        headers={"X-Request-ID": request_id},
        timeout=REQUEST_TIMEOUT_S,
    )

    assert response.status_code == 200, response.text
    # The gateway passes the caller's id through and sends one header back.
    assert response.headers["X-Request-ID"] == request_id
    body = response.json()
    assert body["model_name"] == TINY_CLASSIFIER
    assert body["model_id"] == e2e_stack.model_ids[TINY_CLASSIFIER]
    assert body["prediction"]["task"] == "classify"
    assert len(body["prediction"]["top_k"]) == 2
    assert body["prediction_id"] is not None


def test_detect_through_the_gateway(
    e2e_stack: E2EStack, client: requests.Session
) -> None:
    response = client.post(
        e2e_stack.url("/api/v1/detect"),
        files={"file": _jpeg_file()},
        data={"model": TINY_DETECTOR},
        timeout=REQUEST_TIMEOUT_S,
    )

    assert response.status_code == 200, response.text
    # The gateway generates a request id when the caller sends none.
    assert response.headers["X-Request-ID"]
    body = response.json()
    assert body["model_name"] == TINY_DETECTOR
    assert body["model_id"] == e2e_stack.model_ids[TINY_DETECTOR]
    assert body["prediction"]["task"] == "detect"
    assert body["prediction"]["count"] == len(body["prediction"]["detections"])


def test_queued_batch_is_finished_by_the_worker(
    e2e_stack: E2EStack, client: requests.Session
) -> None:
    images = BATCH_INLINE_MAX_IMAGES + 1
    files = [
        ("files", _jpeg_file(f"img-{index}.jpg", value=index * 40))
        for index in range(images)
    ]

    queued = client.post(
        e2e_stack.url("/api/v1/batch"),
        files=files,
        data={"task": "classify", "model": TINY_CLASSIFIER, "top_k": "1"},
        timeout=REQUEST_TIMEOUT_S,
    )

    assert queued.status_code == 202, queued.text
    assert queued.json()["mode"] == "queued"
    job_id = queued.json()["job_id"]
    state: dict = {}

    def finished() -> bool:
        response = client.get(
            e2e_stack.url(f"/api/v1/batch/{job_id}"), timeout=REQUEST_TIMEOUT_S
        )
        assert response.status_code == 200, response.text
        state.update(response.json())
        return state["status"] in {"completed", "failed"}

    if not wait_for(finished, timeout_s=_BATCH_TIMEOUT_S, interval_s=0.5):
        pytest.fail(
            f"Batch job still {state.get('status')} after {_BATCH_TIMEOUT_S}s:\n"
            f"{e2e_stack.project.logs('worker')}"
        )
    assert state["status"] == "completed", e2e_stack.project.logs("worker")
    assert (state["processed"], state["succeeded"]) == (images, images)
    assert [item["status"] for item in state["items"]] == ["succeeded"] * images


def test_missing_api_key_is_rejected(e2e_stack: E2EStack) -> None:
    with e2e_stack.client(tier=None) as anonymous:
        response = anonymous.post(
            e2e_stack.url("/api/v1/classify"),
            files={"file": _jpeg_file()},
            data={"model": TINY_CLASSIFIER},
            timeout=REQUEST_TIMEOUT_S,
        )

    assert response.status_code == 401, response.text
    assert response.json()["error"]["code"] == "unauthorized"


def test_key_without_a_role_cannot_read_the_catalog(e2e_stack: E2EStack) -> None:
    """The run's ``<hash>:<tier>`` keys serve inference, never the catalog."""
    with e2e_stack.client() as inference:
        response = inference.get(
            e2e_stack.url("/api/v1/catalog/models"), timeout=REQUEST_TIMEOUT_S
        )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "forbidden"


def test_low_tier_is_rate_limited_after_its_limit(e2e_stack: E2EStack) -> None:
    url = e2e_stack.url("/api/v1/models")
    with e2e_stack.client(tier=LIMITED_TIER) as limited:
        allowed = [
            limited.get(url, timeout=REQUEST_TIMEOUT_S)
            for _ in range(LIMITED_TIER_LIMIT)
        ]
        rejected = limited.get(url, timeout=REQUEST_TIMEOUT_S)

    assert [response.status_code for response in allowed] == [200] * len(allowed)
    assert allowed[0].headers["X-RateLimit-Limit"] == str(LIMITED_TIER_LIMIT)
    assert rejected.status_code == 429, rejected.text
    # The app's tier limit answered, not the gateway's coarse per-IP limit.
    assert rejected.json()["error"]["code"] == "rate_limited"
    assert int(rejected.headers["Retry-After"]) > 0


@pytest.mark.parametrize("tier", [None, "pro"], ids=["anonymous", "with-key"])
def test_metrics_are_blocked_at_the_gateway(
    e2e_stack: E2EStack, tier: str | None
) -> None:
    with e2e_stack.client(tier=tier) as session:
        response = session.get(
            e2e_stack.url("/api/v1/metrics"), timeout=REQUEST_TIMEOUT_S
        )

    assert response.status_code == 403


def test_prometheus_scrapes_ml_api(e2e_stack: E2EStack) -> None:
    targets_url = (
        f"{e2e_stack.grafana_url}/api/datasources/proxy/uid/prometheus/api/v1/targets"
    )
    auth = (GRAFANA_USER, e2e_stack.grafana_password)
    health: list[str] = []

    def ml_api_up() -> bool:
        response = requests.get(
            targets_url,
            params={"state": "active"},
            auth=auth,
            timeout=REQUEST_TIMEOUT_S,
        )
        assert response.status_code == 200, response.text
        health[:] = [
            target["health"]
            for target in response.json()["data"]["activeTargets"]
            if target["labels"]["job"] == "ml-api"
        ]
        return health == ["up"]

    if not wait_for(ml_api_up, timeout_s=_SCRAPE_TIMEOUT_S, interval_s=2.0):
        pytest.fail(
            f"ml-api target health is {health} after {_SCRAPE_TIMEOUT_S}s:\n"
            f"{e2e_stack.project.logs('prometheus')}"
        )


def test_similarity_query_through_the_gateway(
    e2e_stack: E2EStack, client: requests.Session
) -> None:
    image_id, rgb, label = SIMILARITY_GALLERY[0]

    response = client.post(
        e2e_stack.url("/api/v1/similar"),
        files={"file": ("query.jpg", solid_jpeg(value=rgb), "image/jpeg")},
        data={"model": TINY_SIMILARITY, "k": "2"},
        timeout=REQUEST_TIMEOUT_S,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["model_name"], body["k"]) == (TINY_SIMILARITY, 2)
    assert body["index_size"] == len(SIMILARITY_GALLERY)
    top = body["neighbors"][0]
    # The query is a catalog image, so it is its own nearest neighbour.
    assert (top["image_id"], top["label"]) == (image_id, label)
    assert top["score"] == pytest.approx(1.0, abs=1e-3)
