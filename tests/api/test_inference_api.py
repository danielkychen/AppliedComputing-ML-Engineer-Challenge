"""Thin POST /api/v1/classify and /api/v1/detect inference API."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import api.services.inference_service as inference_service
from models.architectures.resnet import ResNetModel
from models.db.catalog_models import register_trained_model
from models.db.repositories.files import store_file
from models.db.repositories.models import set_alias
from models.db.repositories.predictions import list_predictions
from models.db.repositories.training_runs import (
    create_training_run,
    mark_training_run_succeeded,
)
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.loading import LoadedModel
from tests.models.conftest import (
    SMOKE_RECIPE_NAME,
    SMOKE_RECIPE_VERSION,
    publish_smoke_recipe,
)


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def _write_tiny_checkpoint(path: Path, *, num_classes: int = 2) -> None:
    model = ResNetModel(
        variant="resnet18",
        num_classes=num_classes,
        pretrained=False,
        device="cpu",
    )
    model.eval()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
            param.add_(0.01)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))


def _resolved_config(*, num_classes: int = 2) -> dict:
    return {
        "experiment": {"name": "infer_smoke", "device": "cpu"},
        "model": {
            "architecture": "resnet",
            "variant": "resnet18",
            "num_classes": num_classes,
            "pretrained": False,
        },
        "data": {
            "image_size": 64,
            "transforms": {
                "name": SMOKE_RECIPE_NAME,
                "version": SMOKE_RECIPE_VERSION,
            },
        },
        "train": {"epochs": 1},
    }


def _register_classifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str = "infer_smoke",
    alias: str | None = "production_ready",
) -> str:
    publish_smoke_recipe(tmp_path, monkeypatch, image_size=64)
    weights = tmp_path / f"{name}.pt"
    _write_tiny_checkpoint(weights)
    config_path = tmp_path / f"{name}_submitted.yml"
    config_path.write_text("experiment:\n  name: infer_smoke\n")
    resolved = _resolved_config()

    row = register_trained_model(
        name=name,
        model_type="classification",
        artifact_uri=weights,
        architecture="resnet",
        variant="resnet18",
        stage="train",
    )
    assert row is not None
    model_id = str(row.id)

    with get_session() as session:
        config_file = store_file(session, config_path, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            git_sha="deadbeef",
            git_dirty=False,
            reproducible=True,
        )
        weights_file = store_file(session, weights, "weights")
        mark_training_run_succeeded(
            session,
            run.id,
            metrics={"val_accuracy": 1.0},
            model_id=model_id,
            artifact_file_id=weights_file.id,
        )
        if alias:
            set_alias(session, row.id, alias)
    return model_id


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
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = _register_classifier(tmp_path, monkeypatch)
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"idempotency_key": "classify-1", "request_id": "req-classify-1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == model_id
    assert body["model_name"] == "infer_smoke"
    assert body["alias"] == "production_ready"
    assert body["prediction"]["task"] == "classify"
    assert "label" in body["prediction"]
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
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = _register_classifier(
        tmp_path, monkeypatch, name="override_cls", alias=None
    )
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": model_id},
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_id"] == model_id


def test_classify_unknown_model_returns_404(
    api_client: TestClient,
    catalog_db: Path,
) -> None:
    missing = str(uuid4())
    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": missing},
    )
    assert response.status_code == 404


def test_classify_rejects_bad_upload(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_classifier(tmp_path, monkeypatch)
    bad_type = api_client.post(
        "/api/v1/classify",
        files={"file": ("notes.txt", b"not-an-image", "text/plain")},
    )
    assert bad_type.status_code == 415

    invalid = api_client.post(
        "/api/v1/classify",
        files={"file": ("fake.jpg", b"not-really-jpeg", "image/jpeg")},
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
    )
    assert huge.status_code == 413


def test_classify_requires_unique_production_ready(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_classifier(tmp_path, monkeypatch, name="cls_a")
    _register_classifier(tmp_path, monkeypatch, name="cls_b")
    ambiguous = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert ambiguous.status_code == 422

    named = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"name": "cls_a"},
    )
    assert named.status_code == 200, named.text
    assert named.json()["model_name"] == "cls_a"


def test_detect_returns_prediction_and_logs_row(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = tmp_path / "det.pt"
    weights.write_bytes(b"fake-yolo-weights")
    row = register_trained_model(
        name="infer_yolo",
        model_type="object_detection",
        artifact_uri=weights,
        architecture="yolo",
        variant="yolov8n",
        stage="train",
    )
    assert row is not None
    model_id = str(row.id)
    config_path = tmp_path / "det.yml"
    config_path.write_text("experiment:\n  name: infer_yolo\n")
    resolved = {
        "experiment": {"name": "infer_yolo", "device": "cpu"},
        "model": {"architecture": "yolo", "variant": "yolov8n"},
        "data": {},
        "train": {"epochs": 1},
    }
    with get_session() as session:
        config_file = store_file(session, config_path, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            git_sha="deadbeef",
            git_dirty=False,
            reproducible=True,
        )
        weights_file = store_file(session, weights, "weights")
        mark_training_run_succeeded(
            session,
            run.id,
            metrics={"map50": 0.5},
            model_id=model_id,
            artifact_file_id=weights_file.id,
        )
        set_alias(session, row.id, "production_ready")

    fake_module = SimpleNamespace(
        predict=lambda *_args, **_kwargs: [
            SimpleNamespace(
                names={0: "person"},
                boxes=SimpleNamespace(
                    xyxy=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                    conf=torch.tensor([0.9]),
                    cls=torch.tensor([0.0]),
                ),
            )
        ]
    )
    fake_loaded = LoadedModel(
        model_id=model_id,
        name="infer_yolo",
        alias="production_ready",
        architecture="yolo",
        variant="yolov8n",
        num_classes=None,
        weights_path=weights,
        artifact_file_id=str(uuid4()),
        training_run_id=str(uuid4()),
        resolved_config=resolved,
        module=fake_module,
        transforms=None,
        recipe_name=None,
        recipe_version=None,
        image_size=None,
    )
    monkeypatch.setattr(
        "api.services.inference_service.load_model",
        lambda *args, **kwargs: fake_loaded,
    )

    response = api_client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"idempotency_key": "detect-1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == model_id
    assert body["prediction"]["task"] == "detect"
    assert body["prediction"]["count"] == 1
    assert body["prediction"]["detections"][0]["label_name"] == "person"
    assert body["confidence"] == pytest.approx(0.9)

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].idempotency_key == "detect-1"


def test_detect_rejects_classifier(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = _register_classifier(tmp_path, monkeypatch)
    response = api_client.post(
        "/api/v1/detect",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": model_id},
    )
    assert response.status_code == 422


def test_classify_rejects_detector(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = tmp_path / "det_for_classify.pt"
    weights.write_bytes(b"fake-yolo-weights")
    row = register_trained_model(
        name="infer_yolo_misuse",
        model_type="object_detection",
        artifact_uri=weights,
        architecture="yolo",
        variant="yolov8n",
        stage="train",
    )
    assert row is not None
    model_id = str(row.id)
    config_path = tmp_path / "det_misuse.yml"
    config_path.write_text("experiment:\n  name: infer_yolo_misuse\n")
    resolved = {
        "experiment": {"name": "infer_yolo_misuse", "device": "cpu"},
        "model": {"architecture": "yolo", "variant": "yolov8n"},
        "data": {},
        "train": {"epochs": 1},
    }
    with get_session() as session:
        config_file = store_file(session, config_path, "training_config")
        run = create_training_run(
            session,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            git_sha="deadbeef",
            git_dirty=False,
            reproducible=True,
        )
        weights_file = store_file(session, weights, "weights")
        mark_training_run_succeeded(
            session,
            run.id,
            metrics={"map50": 0.5},
            model_id=model_id,
            artifact_file_id=weights_file.id,
        )

    fake_loaded = LoadedModel(
        model_id=model_id,
        name="infer_yolo_misuse",
        alias=None,
        architecture="yolo",
        variant="yolov8n",
        num_classes=None,
        weights_path=weights,
        artifact_file_id=str(uuid4()),
        training_run_id=str(uuid4()),
        resolved_config=resolved,
        module=SimpleNamespace(predict=lambda *_a, **_k: []),
        transforms=None,
        recipe_name=None,
        recipe_version=None,
        image_size=None,
    )
    monkeypatch.setattr(
        "api.services.inference_service.load_model",
        lambda *args, **kwargs: fake_loaded,
    )

    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"model_id": model_id},
    )
    assert response.status_code == 422


def test_classify_idempotency_replay_returns_stored_row(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = _register_classifier(tmp_path, monkeypatch)
    payload = {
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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.main import app
    from models.db.session import init_db, reset_engine
    from models.db.settings import load_database_settings

    _register_classifier(tmp_path, monkeypatch)
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/classify",
            files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
        )
    reset_engine()
    assert response.status_code == 401


def test_classify_rejects_decompression_bomb(
    api_client: TestClient,
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.utils import validators

    _register_classifier(tmp_path, monkeypatch)
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_PIXELS, "64")
    monkeypatch.setenv(validators.ENV_MAX_IMAGE_SIDE, "256")

    huge = Image.fromarray(
        np.zeros((128, 128, 3), dtype=np.uint8),
        mode="RGB",
    )
    buf = io.BytesIO()
    huge.save(buf, format="PNG")

    response = api_client.post(
        "/api/v1/classify",
        files={"file": ("bomb.png", buf.getvalue(), "image/png")},
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "bad_request"
    assert "dimensions" in error["message"].lower()
    assert "request_id" in error
