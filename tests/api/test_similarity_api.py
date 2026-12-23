"""G14: ``POST /api/v1/similar`` over a tiny F5-style similarity index."""

from __future__ import annotations

import io
import json
import logging
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from api.models.forms import DEFAULT_SIMILAR_K, MAX_SIMILAR_K
from api.services.model_service import (
    BadBundleMetadata,
    ModelService,
    SimilarityBundle,
)
from api.services.serving_settings import load_serving_settings
from api.settings import ENV_API_KEY, ENV_RATE_LIMIT_TIERS
from models.serving_metadata import BUNDLE_FP32_NAME, BUNDLE_INT8_NAME
from models.similarity.index import INDEX_MANIFEST_NAME
from tests.api.bundle_fixtures import (
    SIMILARITY_GALLERY,
    TINY_SIMILARITY,
    TinyEmbedder,
    export_onnx,
    solid_jpeg,
    write_similarity_bundle,
)

SIMILAR = "/api/v1/similar"
RED, GREEN, BLUE, DARK_RED = (entry[0] for entry in SIMILARITY_GALLERY)


@pytest.fixture
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point serving at an empty models directory under ``tmp_path``."""
    root = tmp_path / "serving" / "models"
    root.mkdir(parents=True)
    monkeypatch.setenv("SERVING_MODELS_DIR", str(root))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    return root


@pytest.fixture
def similarity_dir(models_dir: Path) -> Path:
    """Write the tiny similarity index as ``tiny_similarity/1``."""
    return write_similarity_bundle(models_dir)


def _client(api_key: str = "test-api-key") -> TestClient:
    from api.main import app

    return TestClient(app, headers={"X-API-Key": api_key} if api_key else None)


@pytest.fixture
def client(similarity_dir: Path) -> Iterator[TestClient]:
    """Yield an API client serving the tiny similarity index."""
    assert similarity_dir.is_dir()
    with _client() as test_client:
        yield test_client


def _query(
    client: TestClient,
    rgb: tuple[int, int, int],
    **data: str,
) -> dict:
    response = client.post(
        SIMILAR,
        files={"file": ("query.jpg", solid_jpeg(value=rgb), "image/jpeg")},
        data=data,
    )
    assert response.status_code == 200, response.text
    return response.json()


def _load() -> ModelService:
    """Load the registry from ``SERVING_MODELS_DIR``, as startup does."""
    service = ModelService()
    service.load_all(load_serving_settings())
    return service


# --- Search -------------------------------------------------------------------


def test_known_neighbour_comes_first(client: TestClient) -> None:
    body = _query(client, (220, 20, 20), model=TINY_SIMILARITY, k="2")

    assert body["model_name"] == TINY_SIMILARITY
    assert body["version"] == "1"
    assert (body["variant"], body["degraded"], body["cached"]) == ("fp32", False, False)
    assert body["k"] == 2
    assert body["index_size"] == len(SIMILARITY_GALLERY)
    first, second = body["neighbors"]
    assert first == {
        "rank": 1,
        "image_id": RED,
        "score": pytest.approx(1.0, abs=1e-3),
        "label": 0,
        "label_name": "red",
    }
    assert (second["rank"], second["image_id"], second["label"]) == (2, DARK_RED, 0)
    assert second["score"] < first["score"]


def test_each_colour_finds_its_own_image(client: TestClient) -> None:
    for image_id, rgb, label in SIMILARITY_GALLERY:
        top = _query(client, rgb, k="1")["neighbors"][0]
        assert (top["image_id"], top["label"]) == (image_id, label)


def test_default_k_is_capped_at_the_index_size(client: TestClient) -> None:
    assert DEFAULT_SIMILAR_K > len(SIMILARITY_GALLERY)

    body = _query(client, (20, 220, 20))

    assert body["k"] == len(SIMILARITY_GALLERY)
    scores = [item["score"] for item in body["neighbors"]]
    assert scores == sorted(scores, reverse=True)
    assert [item["rank"] for item in body["neighbors"]] == [1, 2, 3, 4]
    assert body["neighbors"][0]["image_id"] == GREEN


@pytest.mark.parametrize("k", ["0", "-1", str(MAX_SIMILAR_K + 1), "many"])
def test_k_out_of_bounds_returns_422(client: TestClient, k: str) -> None:
    response = client.post(
        SIMILAR,
        files={"file": ("query.jpg", solid_jpeg(), "image/jpeg")},
        data={"k": k},
    )

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"


def test_k_at_the_upper_bound_is_accepted(client: TestClient) -> None:
    assert _query(client, (20, 20, 220), k=str(MAX_SIMILAR_K))["k"] == 4


def test_missing_file_returns_422(client: TestClient) -> None:
    response = client.post(SIMILAR, data={"k": "1"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_undecodable_upload_returns_400(client: TestClient) -> None:
    response = client.post(
        SIMILAR,
        files={"file": ("query.jpg", b"not an image", "image/jpeg")},
    )

    # The shared upload validation (G12) answers as it does for classify.
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_access_log_carries_model_version_and_format(
    client: TestClient,
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    _, records, _ = access_log_capture

    _query(client, (220, 20, 20), k="1")

    (record,) = [r for r in records if getattr(r, "path", None) == SIMILAR]
    assert (record.model, record.version, record.format) == (
        TINY_SIMILARITY,
        "1",
        "fp32",
    )
    assert record.cache_hit is False


def test_query_records_inference_duration(client: TestClient) -> None:
    labels = {"model": TINY_SIMILARITY, "version": "1", "format": "fp32"}
    before = REGISTRY.get_sample_value("inference_duration_seconds_count", labels) or 0

    _query(client, (220, 20, 20), k="1")

    after = REGISTRY.get_sample_value("inference_duration_seconds_count", labels)
    assert after == before + 1


# --- Bundle selection and precision ------------------------------------------


def test_format_override_serves_the_int8_embedder(
    similarity_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SERVING_FORMAT_OVERRIDES", f"{TINY_SIMILARITY}=int8")

    with _client() as client:
        body = _query(client, (220, 20, 20), k="1")

    assert (body["variant"], body["degraded"]) == ("int8", False)
    assert body["neighbors"][0]["image_id"] == RED


def test_int8_default_falls_back_to_fp32_when_its_graph_is_missing(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_similarity_bundle(models_dir, formats=("fp32",))
    monkeypatch.setenv("SERVING_FORMAT_OVERRIDES", f"{TINY_SIMILARITY}=int8")

    with _client() as client:
        body = _query(client, (220, 20, 20), k="1")

    assert (body["variant"], body["degraded"]) == ("fp32", True)


def test_no_similarity_bundle_returns_model_not_found(models_dir: Path) -> None:
    with _client() as client:
        response = client.post(
            SIMILAR, files={"file": ("query.jpg", solid_jpeg(), "image/jpeg")}
        )

    assert response.status_code == 404, response.text
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert "similarity" in error["message"]


def test_unknown_model_and_version_return_model_not_found(client: TestClient) -> None:
    upload = {"file": ("query.jpg", solid_jpeg(), "image/jpeg")}

    unknown = client.post(SIMILAR, files=upload, data={"model": "nope"})
    missing_version = client.post(
        SIMILAR, files=upload, data={"model": TINY_SIMILARITY, "version": "9"}
    )

    for response in (unknown, missing_version):
        assert response.status_code == 404, response.text
        assert response.json()["error"]["code"] == "model_not_found"


def test_several_indexes_need_a_model_name(models_dir: Path) -> None:
    write_similarity_bundle(models_dir, name="index_a")
    write_similarity_bundle(models_dir, name="index_b")

    with _client() as client:
        ambiguous = client.post(
            SIMILAR, files={"file": ("q.jpg", solid_jpeg(), "image/jpeg")}
        )
        picked = _query(client, (220, 20, 20), model="index_b", k="1")

    assert ambiguous.status_code == 422
    error = ambiguous.json()["error"]
    assert error["code"] == "validation_error"
    # The hint names the field /similar accepts, not name or model_id.
    assert error["message"].endswith("pass model")
    assert picked["model_name"] == "index_b"


def test_newest_version_answers_unless_pinned(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_similarity_bundle(models_dir, version="1")
    write_similarity_bundle(models_dir, version="2")

    with _client() as client:
        assert _query(client, (220, 20, 20), k="1")["version"] == "2"
    monkeypatch.setenv("SERVING_VERSION_PINS", f"{TINY_SIMILARITY}=1")
    with _client() as client:
        assert _query(client, (220, 20, 20), k="1")["version"] == "1"


# --- Auth and rate limits -----------------------------------------------------


def test_missing_or_wrong_key_returns_401(similarity_dir: Path) -> None:
    assert similarity_dir.is_dir()
    upload = {"file": ("query.jpg", solid_jpeg(), "image/jpeg")}
    for key in ("", "wrong-key"):
        with _client(api_key=key) as client:
            response = client.post(SIMILAR, files=upload)
        assert response.status_code == 401, response.text
        assert response.json()["error"]["code"] == "unauthorized"


def test_rate_limit_applies_to_similar(
    similarity_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert similarity_dir.is_dir()
    # A key of its own, so no other test's window (in Redis or memory) counts.
    key = f"similar-{uuid.uuid4().hex}"
    monkeypatch.setenv(ENV_API_KEY, key)
    monkeypatch.setenv(ENV_RATE_LIMIT_TIERS, "free:2,pro:2,internal:2")

    with _client(api_key=key) as client:
        statuses = [
            client.post(
                SIMILAR, files={"file": ("q.jpg", solid_jpeg(), "image/jpeg")}
            ).status_code
            for _ in range(3)
        ]
        denied = client.post(
            SIMILAR, files={"file": ("q.jpg", solid_jpeg(), "image/jpeg")}
        )

    assert statuses == [200, 200, 429]
    assert denied.json()["error"]["code"] == "rate_limited"
    assert "Retry-After" in denied.headers


# --- Bundle loading -----------------------------------------------------------


def test_registry_loads_the_index_as_a_similarity_bundle(similarity_dir: Path) -> None:
    service = _load()

    (bundle,) = service.bundles
    assert isinstance(bundle, SimilarityBundle)
    assert (bundle.name, bundle.version, bundle.task) == (
        TINY_SIMILARITY,
        "1",
        "similarity",
    )
    assert bundle.default_format == "fp32"
    assert set(bundle.sessions) == {"fp32", "int8"}
    assert bundle.class_labels == ["red", "green", "blue"]
    assert bundle.index.count == len(SIMILARITY_GALLERY)
    assert bundle.input_size == 32
    assert bundle.preprocessing["normalize"]["mean"] == [0.5, 0.5, 0.5]


def test_models_route_lists_the_index(client: TestClient) -> None:
    response = client.get("/api/v1/models")

    assert response.status_code == 200, response.text
    (model,) = response.json()["models"]
    assert (model["name"], model["task"]) == (TINY_SIMILARITY, "similarity")
    (version,) = model["versions"]
    assert version["formats"] == ["fp32", "int8"]
    assert version["load_state"] == "loaded"
    assert version["num_classes"] == 3
    assert version["validate_metrics"] == {}


def test_index_declares_only_the_graphs_it_ships(models_dir: Path) -> None:
    write_similarity_bundle(models_dir, formats=("fp32",))

    (bundle,) = _load().bundles

    assert bundle.declared_formats == ["fp32"]
    assert bundle.load_state == "loaded"


def test_index_missing_a_declared_graph_is_partial(models_dir: Path) -> None:
    bundle_dir = write_similarity_bundle(models_dir)
    (bundle_dir / BUNDLE_INT8_NAME).unlink()

    (bundle,) = _load().bundles

    assert bundle.declared_formats == ["fp32", "int8"]
    assert bundle.load_state == "partial"


def test_registry_can_skip_similarity_indexes(similarity_dir: Path) -> None:
    """The batch worker loads no index: its jobs only classify or detect."""
    service = ModelService(load_similarity=False)
    service.load_all(load_serving_settings())

    assert service.bundles == []


def test_index_with_unsupported_format_version_fails_startup(models_dir: Path) -> None:
    write_similarity_bundle(models_dir, manifest_overrides={"format_version": 99})

    with pytest.raises(BadBundleMetadata, match="format_version"):
        _load()


def test_index_without_resize_fails_startup(models_dir: Path) -> None:
    bundle_dir = write_similarity_bundle(models_dir)
    manifest_path = bundle_dir / INDEX_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    del manifest["preprocessing"]["resize"]
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(BadBundleMetadata, match="index.json preprocessing resize"):
        _load()


def test_index_with_missing_data_file_fails_startup(models_dir: Path) -> None:
    bundle_dir = write_similarity_bundle(models_dir)
    (bundle_dir / "labels.npy").unlink()

    with pytest.raises(BadBundleMetadata, match="Invalid similarity index"):
        _load()


def test_embedder_width_must_match_the_index(models_dir: Path) -> None:
    bundle_dir = write_similarity_bundle(models_dir, formats=("fp32",))
    # A 3-d embedder next to a 12-d index.
    export_onnx(TinyEmbedder(grid=1), bundle_dir / BUNDLE_FP32_NAME, image_size=32)

    with pytest.raises(BadBundleMetadata, match="12-d embeddings"):
        _load()


def test_index_without_embedder_graphs_fails_startup(models_dir: Path) -> None:
    bundle_dir = write_similarity_bundle(models_dir, formats=("fp32",))
    (bundle_dir / BUNDLE_FP32_NAME).unlink()

    with pytest.raises(BadBundleMetadata, match="no loadable ONNX graphs"):
        _load()
