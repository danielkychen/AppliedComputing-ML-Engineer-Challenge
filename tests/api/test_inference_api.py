"""Thin POST /api/v1/classify and /api/v1/detect ONNX inference API."""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from models.db.repositories.predictions import list_predictions
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from tests.api.bundle_fixtures import register_catalog_for_bundle, write_bundle


@pytest.fixture
def serving_bundles(tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Build tiny classifier + YOLO bundles and point SERVING_MODELS_DIR at them."""
    models_dir = tmp_path / "serving" / "models"
    clf_weights = tmp_path / "clf.pt"
    det_weights = tmp_path / "det.pt"
    clf_id = register_catalog_for_bundle(
        name="tiny_classifier",
        model_type="classification",
        weights=clf_weights,
    )
    det_id = register_catalog_for_bundle(
        name="tiny_yolo",
        model_type="object_detection",
        weights=det_weights,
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
    write_bundle(
        models_dir,
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone", "sign"],
        image_size=32,
        model_id=det_id,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    return {
        "models_dir": models_dir,
        "classifier_id": clf_id,
        "detector_id": det_id,
    }


@pytest.fixture
def api_client(catalog_db: Path, serving_bundles: dict) -> TestClient:
    from api.main import app

    assert serving_bundles
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def _jpeg_bytes(*, size: tuple[int, int] = (48, 48)) -> bytes:
    image = Image.fromarray(
        np.zeros((*size, 3), dtype=np.uint8),
        mode="RGB",
    )
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def test_classify_returns_prediction_and_logs_row(
    api_client: TestClient,
    serving_bundles: dict,
) -> None:
    model_id = serving_bundles["classifier_id"]
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={
            "name": "tiny_classifier",
            "idempotency_key": "classify-1",
            "request_id": "req-classify-1",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == model_id
    assert body["model_name"] == "tiny_classifier"
    assert body["architecture"] == "onnx"
    assert body["prediction"]["task"] == "classify"
    assert "label" in body["prediction"]
    assert body["prediction"]["format"] == "fp32"
    assert body["confidence"] is not None
    assert body["prediction_id"]
    assert body["latency_ms"] >= 0

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].idempotency_key == "classify-1"
    assert rows[0].prediction["task"] == "classify"


def test_classify_by_model_id_override(
    api_client: TestClient,
    serving_bundles: dict,
) -> None:
    model_id = serving_bundles["classifier_id"]
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": model_id},
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_id"] == model_id


def test_classify_unknown_model_returns_404(
    api_client: TestClient,
) -> None:
    missing = str(uuid.uuid4())
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": missing},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_classify_ambiguous_request_returns_422(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two classifiers and no name/model_id is a 422 without message matching."""
    models_dir = tmp_path / "serving" / "models"
    first_id = register_catalog_for_bundle(
        name="tiny_classifier_a",
        model_type="classification",
        weights=tmp_path / "clf-a.pt",
    )
    second_id = register_catalog_for_bundle(
        name="tiny_classifier_b",
        model_type="classification",
        weights=tmp_path / "clf-b.pt",
    )
    write_bundle(
        models_dir,
        name="tiny_classifier_a",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=first_id,
    )
    write_bundle(
        models_dir,
        name="tiny_classifier_b",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=second_id,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")

    from api.main import app

    assert catalog_db
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        )
    reset_engine()
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_classify_rejects_bad_upload(
    api_client: TestClient,
) -> None:
    bad_type = api_client.post(
        "/api/v1/classify",
        files={"file": ("notes.txt", b"not-an-image", "text/plain")},
        data={"name": "tiny_classifier"},
    )
    assert bad_type.status_code == 415

    invalid = api_client.post(
        "/api/v1/classify",
        files={"file": ("fake.jpg", b"not-really-jpeg", "image/jpeg")},
        data={"name": "tiny_classifier"},
    )
    assert invalid.status_code == 400

    huge = api_client.post(
        "/api/v1/classify",
        files={
            "file": (
                "big.jpg",
                b"\xff\xd8\xff" + b"0" * (5 * 1024 * 1024 + 8),
                "image/jpeg",
            )
        },
        data={"name": "tiny_classifier"},
    )
    assert huge.status_code == 413


def test_detect_returns_prediction_and_logs_row(
    api_client: TestClient,
    serving_bundles: dict,
) -> None:
    model_id = serving_bundles["detector_id"]
    response = api_client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={
            "name": "tiny_yolo",
            "conf": "0.01",
            "iou": "0.5",
            "idempotency_key": "detect-1",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == model_id
    assert body["prediction"]["task"] == "detect"
    assert "detections" in body["prediction"]
    assert body["prediction"]["format"] == "fp32"
    assert body["prediction_id"]

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].idempotency_key == "detect-1"


def test_detect_rejects_classifier(
    api_client: TestClient,
    serving_bundles: dict,
) -> None:
    response = api_client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": serving_bundles["classifier_id"]},
    )
    assert response.status_code == 404


def test_classify_rejects_detector(
    api_client: TestClient,
    serving_bundles: dict,
) -> None:
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": serving_bundles["detector_id"]},
    )
    assert response.status_code == 404


def test_classify_idempotency_replay_returns_stored_row(
    api_client: TestClient,
    serving_bundles: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import api.services.inference_service as inference_service

    model_id = serving_bundles["classifier_id"]
    payload = {
        "name": "tiny_classifier",
        "idempotency_key": "classify-replay-1",
        "request_id": "req-replay-1",
    }
    first = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data=payload,
    )
    assert first.status_code == 200, first.text
    first_body = first.json()

    call_count = {"n": 0}
    real_run = inference_service.run_classify

    def counted_run(*args: object, **kwargs: object):
        call_count["n"] += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr("api.routers.classification.run_classify", counted_run)

    second = api_client.post(
        "/api/v1/classify",
        files={"file": ("other.jpg", _jpeg_bytes(size=(32, 32)), "image/jpeg")},
        data=payload,
    )
    assert second.status_code == 200, second.text
    second_body = second.json()

    assert call_count["n"] == 0
    assert second_body["prediction_id"] == first_body["prediction_id"]
    assert second_body["prediction"] == first_body["prediction"]
    assert second_body["confidence"] == first_body["confidence"]
    assert second_body["latency_ms"] == first_body["latency_ms"]
    assert second_body["request_id"] == first_body["request_id"]

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].id == uuid.UUID(first_body["prediction_id"])


def test_classify_requires_api_key(
    catalog_db: Path,
    serving_bundles: dict,
) -> None:
    from api.main import app

    assert serving_bundles
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
            data={"name": "tiny_classifier"},
        )
    reset_engine()
    assert response.status_code == 401


def test_classify_rejects_decompression_bomb(
    api_client: TestClient,
) -> None:
    from api.deps import get_settings
    from api.main import app

    loaded = app.state.settings
    app.dependency_overrides[get_settings] = lambda: loaded.model_copy(
        update={
            "api_max_image_pixels": 64,
            "api_max_image_side": 256,
        }
    )
    try:
        huge = Image.fromarray(
            np.zeros((128, 128, 3), dtype=np.uint8),
            mode="RGB",
        )
        buf = io.BytesIO()
        huge.save(buf, format="PNG")

        response = api_client.post(
            "/api/v1/classify",
            files={"file": ("bomb.png", buf.getvalue(), "image/png")},
            data={"name": "tiny_classifier"},
        )
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["code"] == "bad_request"
        assert "dimensions" in error["message"].lower()
        assert "request_id" in error
    finally:
        app.dependency_overrides.pop(get_settings, None)


def test_format_override_via_env_on_detect(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "serving" / "models"
    det_id = register_catalog_for_bundle(
        name="tiny_yolo",
        model_type="object_detection",
        weights=tmp_path / "det.pt",
    )
    write_bundle(
        models_dir,
        name="tiny_yolo",
        version="1",
        task="object_detection",
        class_labels=["cone", "sign"],
        image_size=32,
        model_id=det_id,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_FORMAT_OVERRIDES", "tiny_yolo=int8")
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")

    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        response = client.post(
            "/api/v1/detect",
            files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
            data={"name": "tiny_yolo", "conf": "0.01"},
        )
    reset_engine()
    assert response.status_code == 200, response.text
    assert response.json()["prediction"]["format"] == "int8"
    assert response.json()["variant"] == "int8"


def test_classify_rejects_bundle_missing_catalog_row(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "serving" / "models"
    write_bundle(
        models_dir,
        name="orphan_classifier",
        version="1",
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        model_id=str(uuid.uuid4()),
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")

    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(
        app,
        headers={"X-API-Key": "test-api-key", "X-Request-ID": "req-orphan-1"},
    ) as client:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
            data={
                "name": "orphan_classifier",
                "request_id": "req-orphan-1",
            },
        )
    reset_engine()
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert "catalog model" in error["message"].lower()
    assert error["request_id"] == "req-orphan-1"

    with get_session() as session:
        rows = list_predictions(session, limit=100)
    assert rows == []

