"""Prometheus scrape endpoint and metric helper labels (G8)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.middleware import monitoring as monitoring_mod
from api.middleware.monitoring import (
    inc_fallback,
    inc_rate_limit_rejection,
    observe_inference_duration,
    record_cache_hit,
    record_cache_miss,
    render_metrics,
    set_batch_queue_depth,
)
from models.db.session import init_db, reset_engine
from models.db.settings import load_database_settings
from tests.api.bundle_fixtures import (
    register_catalog_for_bundle,
    solid_jpeg,
    write_bundle,
)


@pytest.fixture
def serving_bundles(tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Tiny classifier bundle so classify metrics tests can hit ONNX inference."""
    models_dir = tmp_path / "serving" / "models"
    clf_id = register_catalog_for_bundle(
        name="tiny_classifier",
        model_type="classification",
        weights=tmp_path / "clf.pt",
    )
    write_bundle(
        models_dir,
        name="tiny_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=clf_id,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    return {"models_dir": models_dir, "classifier_id": clf_id}


@pytest.fixture
def api_client(catalog_db: Path, serving_bundles: dict) -> TestClient:
    from api.main import app

    assert serving_bundles
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def _metrics_text(client: TestClient) -> str:
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200, response.text
    assert "text/plain" in response.headers.get("content-type", "")
    return response.text


def test_metrics_endpoint_is_open_without_api_key(
    catalog_db: Path,
    serving_bundles: dict,
) -> None:
    from api.main import app

    assert serving_bundles
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        response = client.get("/api/v1/metrics")
    reset_engine()
    assert response.status_code == 200
    assert "# HELP" in response.text or "http_requests_total" in response.text


def test_metrics_after_classify_include_request_and_inference_series(
    api_client: TestClient,
) -> None:
    """Classify traffic is counted; inference helper labels match the plan."""
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data={"name": "tiny_classifier", "idempotency_key": "metrics-classify-1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    # G3 will call this from the ONNX path; exercise the helper with the
    # labels that scrape/Grafana expect after a classify.
    observe_inference_duration(
        model=body["model_name"],
        version="1",
        format="onnx",
        duration_seconds=max(float(body["latency_ms"]) / 1000.0, 0.001),
    )

    text = _metrics_text(api_client)
    assert "http_requests_total" in text
    assert 'route="/api/v1/classify"' in text
    assert 'method="POST"' in text
    assert 'status="200"' in text
    assert "http_request_duration_seconds" in text

    assert "inference_duration_seconds" in text
    assert f'model="{body["model_name"]}"' in text
    assert 'version="1"' in text
    assert 'format="fp32"' in text
    assert 'format="onnx"' in text


def test_helper_metrics_export_expected_labels(api_client: TestClient) -> None:
    """Fallback, cache, rate-limit and queue helpers emit their label sets."""
    inc_fallback(
        model="demo",
        version="1",
        from_format="onnx_int8",
        to_format="onnx",
    )
    record_cache_hit()
    record_cache_miss()
    inc_rate_limit_rejection(tier="free")
    set_batch_queue_depth(depth=3, queue="default")

    text = _metrics_text(api_client)
    assert "model_fallback_total" in text
    assert 'from_format="onnx_int8"' in text
    assert 'to_format="onnx"' in text
    assert "cache_requests_total" in text
    assert 'result="hit"' in text
    assert 'result="miss"' in text
    assert "rate_limit_rejections_total" in text
    assert 'tier="free"' in text
    assert "batch_queue_depth" in text
    assert 'queue="default"' in text


def test_metrics_catalog_slug_uses_template_route(api_client: TestClient) -> None:
    """A by-slug lookup is counted under the templated catalog route."""
    response = api_client.get(
        "/api/v1/catalog/datasets/by-slug/catalog",
        params={"version": 1},
    )
    assert response.status_code in {200, 404, 503}
    text = _metrics_text(api_client)
    assert 'route="/api/v1/catalog/datasets/by-slug/{slug}"' in text
    assert 'route="/api/v1/{slug}/datasets/by-slug/catalog"' not in text
    assert 'route="/api/v1/catalog/datasets/by-slug/catalog"' not in text


@pytest.mark.parametrize(
    ("template", "path", "label"),
    [
        (
            "/datasets/{dataset_id}",
            "/api/v1/catalog/datasets/abc",
            "/api/v1/catalog/datasets/{dataset_id}",
        ),
        ("/models", "/api/v1/models/", "/api/v1/models/"),
        ("/datasets/{dataset_id}", "/api/v1/models/abc", "/api/v1/models/abc"),
        ("/a/b/c/{d}", "/a/b", "/a/b"),
        (None, "/raw/path", "/raw/path"),
        ("/models", "", "unmatched"),
    ],
    ids=[
        "template",
        "trailing-slash",
        "mismatch",
        "too-short",
        "no-template",
        "no-path",
    ],
)
def test_route_label_uses_templates_and_falls_back_to_the_path(
    template: str | None, path: str, label: str
) -> None:
    """IDs collapse into ``{name}``; paths that do not fit keep their own label."""
    scope = {
        "route": SimpleNamespace(path_format=template, path=template),
        "path": path,
    }
    assert monitoring_mod._route_label(scope) == label


def test_render_metrics_multiprocess_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scrape uses MultiProcessCollector when PROMETHEUS_MULTIPROC_DIR is set."""
    multiproc_dir = tmp_path / "prom"
    multiproc_dir.mkdir()
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(multiproc_dir))
    body, content_type = render_metrics()
    assert isinstance(body, bytes)
    assert "text/plain" in content_type
    monitoring_mod.mark_worker_dead()
