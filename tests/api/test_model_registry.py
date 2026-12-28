"""G4: model registry, version selection and ``GET /api/v1/models``."""

from __future__ import annotations

import logging
import shutil
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.services.model_service import (
    AmbiguousBundleRequest,
    BadBundleMetadata,
    BundleNotFound,
    ModelService,
    ModelServiceError,
)
from api.services.serving_settings import ServingSettings, parse_version_pins
from api.settings import ApiSettings
from models.db.session import init_db, reset_engine
from models.db.settings import load_database_settings
from models.serving_metadata import BUNDLE_FP32_NAME, BUNDLE_INT8_NAME, METADATA_NAME
from tests.api.bundle_fixtures import (
    register_catalog_for_bundle,
    solid_jpeg,
    write_bundle,
)

V1_METRICS = {"top1": 0.71, "top5": 0.9}
V2_METRICS = {"top1": 0.78, "top5": 0.93}


def _settings(models_dir: Path, **pins: str) -> ServingSettings:
    return ServingSettings(
        models_dir=models_dir,
        intra_op_num_threads=1,
        format_overrides={},
        version_pins=dict(pins),
    )


def _write_classifier(models_dir: Path, version: str = "1", **kwargs) -> Path:
    return write_bundle(
        models_dir,
        name="tiny_classifier",
        version=version,
        task="classification",
        class_labels=["cat", "dog"],
        image_size=32,
        **kwargs,
    )


def _write_two_versions(
    models_dir: Path,
    *,
    ids: tuple[str | None, str | None] = (None, None),
) -> None:
    for version, model_id, metrics in (
        ("1", ids[0], V1_METRICS),
        ("2", ids[1], V2_METRICS),
    ):
        _write_classifier(
            models_dir, version, model_id=model_id, validate_metrics=metrics
        )


# --- Settings -------------------------------------------------------------


def test_parse_version_pins() -> None:
    assert parse_version_pins(None) == {}
    assert parse_version_pins("  ") == {}
    assert parse_version_pins("resnet50=2, yolov8n = 1,") == {
        "resnet50": "2",
        "yolov8n": "1",
    }


@pytest.mark.parametrize("raw", ["resnet50", "=2", "resnet50=", "a=1,a=2"])
def test_parse_version_pins_rejects_malformed(raw: str) -> None:
    with pytest.raises(ValueError, match="SERVING_VERSION_PINS"):
        parse_version_pins(raw)


def test_api_settings_reads_version_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVING_VERSION_PINS", "resnet50=2")
    assert ApiSettings().serving.version_pins == {"resnet50": "2"}
    monkeypatch.delenv("SERVING_VERSION_PINS")
    assert ApiSettings().serving.version_pins == {}


def test_api_settings_rejects_bad_version_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SERVING_VERSION_PINS", "resnet50")
    with pytest.raises(ValueError, match="SERVING_VERSION_PINS"):
        ApiSettings()


# --- Registry -------------------------------------------------------------


def test_two_versions_load_side_by_side_and_newest_is_default(
    tmp_path: Path,
) -> None:
    _write_two_versions(tmp_path)
    service = ModelService()
    service.load_all(_settings(tmp_path))

    assert [b.version for b in service.versions_of("tiny_classifier")] == ["1", "2"]
    assert service.get(task="classification").version == "2"
    assert service.get(task="classification", name="tiny_classifier").version == "2"
    chosen = service.get(task="classification", name="tiny_classifier", version="1")
    assert chosen.version == "1"
    # With one classifier loaded, a version alone is enough.
    assert service.get(task="classification", version="1").version == "1"


def test_pinned_version_is_default(tmp_path: Path) -> None:
    _write_two_versions(tmp_path)
    service = ModelService()
    service.load_all(_settings(tmp_path, tiny_classifier="1"))

    assert service.get(task="classification", name="tiny_classifier").version == "1"
    assert service.default_version("tiny_classifier").version == "1"
    pinned_override = service.get(
        task="classification", name="tiny_classifier", version="2"
    )
    assert pinned_override.version == "2"


def test_pin_to_missing_version_fails_startup(tmp_path: Path) -> None:
    _write_two_versions(tmp_path)
    service = ModelService()
    with pytest.raises(ModelServiceError, match=r"available=\['1', '2'\]"):
        service.load_all(_settings(tmp_path, tiny_classifier="7"))


def test_pin_for_unloaded_model_only_warns(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _write_two_versions(tmp_path)
    service = ModelService()
    with caplog.at_level(logging.WARNING, logger="api.services.model_service"):
        service.load_all(_settings(tmp_path, resnet50="3"))
    assert "resnet50" in caplog.text
    assert service.get(task="classification").version == "2"


def test_numeric_versions_sort_by_value(tmp_path: Path) -> None:
    for version in ("9", "10"):
        _write_classifier(tmp_path, version)
    service = ModelService()
    service.load_all(_settings(tmp_path))
    assert service.get(task="classification").version == "10"


def test_unknown_model_or_version_lists_choices(tmp_path: Path) -> None:
    _write_two_versions(tmp_path)
    service = ModelService()
    service.load_all(_settings(tmp_path))

    with pytest.raises(BundleNotFound, match=r"available=\['1', '2'\]"):
        service.get(task="classification", name="tiny_classifier", version="3")
    with pytest.raises(BundleNotFound, match=r"available=\['tiny_classifier'\]"):
        service.get(task="classification", name="resnet50")
    with pytest.raises(BundleNotFound, match=r"available=\['tiny_classifier'\]"):
        service.get(task="classification", model_id="not-a-loaded-id")
    v1_id = service.versions_of("tiny_classifier")[0].model_id
    with pytest.raises(BundleNotFound, match=r"available=\['tiny_classifier/1'\]"):
        service.get(task="classification", model_id=v1_id, version="2")
    with pytest.raises(BundleNotFound, match=r"available=\['tiny_classifier/1'\]"):
        service.get(task="classification", model_id=v1_id, name="resnet50")


def test_version_without_name_is_ambiguous_with_two_models(tmp_path: Path) -> None:
    _write_two_versions(tmp_path)
    write_bundle(
        tmp_path,
        name="other_classifier",
        version="1",
        task="classification",
        class_labels=["a", "b"],
        image_size=32,
    )
    service = ModelService()
    service.load_all(_settings(tmp_path))
    with pytest.raises(AmbiguousBundleRequest, match="name with version"):
        service.get(task="classification", version="1")


def test_broken_metadata_fails_startup_naming_the_file(tmp_path: Path) -> None:
    bundle_dir = _write_classifier(tmp_path, metadata_overrides={"task": "segment"})
    service = ModelService()
    with pytest.raises(BadBundleMetadata, match=r"metadata\.json.*task"):
        service.load_all(_settings(tmp_path))

    (bundle_dir / METADATA_NAME).write_text("{not json")
    with pytest.raises(BadBundleMetadata, match="Invalid JSON in .*metadata.json"):
        service.load_all(_settings(tmp_path))


def test_missing_int8_default_serves_fp32_and_records_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bundle_dir = _write_classifier(tmp_path, default_format="int8")
    (bundle_dir / BUNDLE_INT8_NAME).unlink()
    service = ModelService()
    with caplog.at_level(logging.WARNING, logger="api.services.model_service"):
        service.load_all(_settings(tmp_path))

    bundle = service.get(task="classification")
    assert sorted(bundle.sessions) == ["fp32"]
    assert bundle.load_errors == {"int8": f"{BUNDLE_INT8_NAME} not found"}
    assert bundle.load_state == "partial"
    assert "serving the fallback format" in caplog.text


def test_fp32_default_is_never_replaced_by_int8_at_startup(tmp_path: Path) -> None:
    bundle_dir = _write_classifier(tmp_path)
    (bundle_dir / BUNDLE_FP32_NAME).unlink()
    with pytest.raises(
        BadBundleMetadata, match="'fp32' is missing and has no fallback"
    ):
        ModelService().load_all(_settings(tmp_path))


def test_bundle_without_onnx_graphs_fails_startup(tmp_path: Path) -> None:
    bundle_dir = _write_classifier(tmp_path)
    for name in (BUNDLE_FP32_NAME, BUNDLE_INT8_NAME):
        (bundle_dir / name).unlink()
    with pytest.raises(BadBundleMetadata, match="no loadable ONNX graphs"):
        ModelService().load_all(_settings(tmp_path))


def test_two_directories_for_one_version_fail_startup(tmp_path: Path) -> None:
    bundle_dir = _write_classifier(tmp_path)
    shutil.copytree(bundle_dir, bundle_dir.with_name("1-copy"))
    with pytest.raises(ModelServiceError, match="Duplicate serving bundle"):
        ModelService().load_all(_settings(tmp_path))


@pytest.mark.parametrize("make_dir", [False, True], ids=["missing", "empty"])
def test_no_bundles_loads_an_empty_registry_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, make_dir: bool
) -> None:
    models_dir = tmp_path / "models"
    if make_dir:
        models_dir.mkdir()
    service = ModelService()
    with caplog.at_level(logging.WARNING, logger="api.services.model_service"):
        service.load_all(_settings(models_dir))

    assert service.bundles == []
    assert "make serving-bundle" in caplog.text
    with pytest.raises(BundleNotFound, match="No loaded classification"):
        service.get(task="classification")
    with pytest.raises(BundleNotFound, match=r"available=\[\]"):
        service.default_version("tiny_classifier")


def test_non_numeric_versions_sort_after_numeric_ones(tmp_path: Path) -> None:
    for version in ("2", "beta"):
        _write_classifier(tmp_path, version)
    service = ModelService()
    service.load_all(_settings(tmp_path))
    assert [b.version for b in service.versions_of("tiny_classifier")] == [
        "2",
        "beta",
    ]
    assert service.default_version("tiny_classifier").version == "beta"


def test_bundles_without_declared_formats_report_every_known_format(
    tmp_path: Path,
) -> None:
    """Bundles written before ``formats`` was recorded still list formats."""
    _write_classifier(tmp_path, metadata_overrides={"formats": None})
    service = ModelService()
    service.load_all(_settings(tmp_path))
    [summary] = service.list_models()
    assert summary.versions[0].formats == ["fp32", "int8"]


def test_list_models_reports_versions_formats_state_and_metrics(
    tmp_path: Path,
) -> None:
    _write_two_versions(tmp_path)
    (tmp_path / "tiny_classifier" / "1" / BUNDLE_INT8_NAME).unlink()
    service = ModelService()
    service.load_all(_settings(tmp_path, tiny_classifier="1"))

    [summary] = service.list_models()
    assert summary.name == "tiny_classifier"
    assert summary.task == "classification"
    assert summary.default_version == "1"
    assert summary.pinned_version == "1"
    v1, v2 = summary.versions
    assert (v1.version, v2.version) == ("1", "2")
    assert v1.is_default and not v2.is_default
    assert v1.formats == ["fp32", "int8"]
    assert v1.loaded_formats == ["fp32"]
    assert v1.load_state == "partial"
    assert v2.loaded_formats == ["fp32", "int8"]
    assert v2.load_state == "loaded"
    assert v1.default_format == "fp32"
    assert v1.input_size == 32
    assert v1.num_classes == 2
    assert v1.validate_metrics == V1_METRICS
    assert v2.validate_metrics == V2_METRICS


# --- HTTP -----------------------------------------------------------------


@pytest.fixture
def two_version_bundles(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, str]:
    """Two catalog-backed versions of ``tiny_classifier`` under one models dir."""
    models_dir = tmp_path / "serving" / "models"
    v1_id = register_catalog_for_bundle(
        name="tiny_classifier",
        model_type="classification",
        weights=tmp_path / "v1.pt",
        alias=None,
    )
    v2_id = register_catalog_for_bundle(
        name="tiny_classifier",
        model_type="classification",
        weights=tmp_path / "v2.pt",
    )
    _write_two_versions(models_dir, ids=(v1_id, v2_id))
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    monkeypatch.delenv("SERVING_VERSION_PINS", raising=False)
    return {"1": v1_id, "2": v2_id}


def _client(headers: dict[str, str] | None = None):
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    return TestClient(app, headers=headers or {})


def _classify(client: TestClient, **data: str):
    return client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data=data,
    )


def test_get_models_lists_versions_without_api_key(
    two_version_bundles: dict[str, str],
) -> None:
    with _client() as client:
        response = client.get("/api/v1/models")
    reset_engine()

    assert response.status_code == 200, response.text
    [model] = response.json()["models"]
    assert model["name"] == "tiny_classifier"
    assert model["task"] == "classification"
    assert model["default_version"] == "2"
    assert model["pinned_version"] is None
    versions = {item["version"]: item for item in model["versions"]}
    assert set(versions) == {"1", "2"}
    assert versions["1"]["model_id"] == two_version_bundles["1"]
    assert versions["2"]["validate_metrics"] == V2_METRICS
    assert versions["2"]["is_default"] is True
    assert versions["2"]["formats"] == ["fp32", "int8"]
    assert versions["2"]["load_state"] == "loaded"
    assert versions["2"]["input_size"] == 32


def test_classify_routes_to_requested_version(
    two_version_bundles: dict[str, str],
) -> None:
    with _client({"X-API-Key": "test-api-key"}) as client:
        default = _classify(client, model="tiny_classifier")
        old = _classify(client, model="tiny_classifier", version="1")
        legacy_field = _classify(client, name="tiny_classifier", version="1")
    reset_engine()

    for response in (default, old, legacy_field):
        assert response.status_code == 200, response.text
    assert default.json()["version"] == "2"
    assert default.json()["model_id"] == two_version_bundles["2"]
    assert old.json()["version"] == "1"
    assert old.json()["model_id"] == two_version_bundles["1"]
    assert old.json()["prediction"]["version"] == "1"
    assert legacy_field.json()["version"] == "1"


def test_default_version_follows_config_pin(
    two_version_bundles: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SERVING_VERSION_PINS", "tiny_classifier=1")
    with _client({"X-API-Key": "test-api-key"}) as client:
        listed = client.get("/api/v1/models")
        response = _classify(client, model="tiny_classifier")
    reset_engine()

    assert listed.json()["models"][0]["default_version"] == "1"
    assert listed.json()["models"][0]["pinned_version"] == "1"
    assert response.status_code == 200, response.text
    assert response.json()["version"] == "1"
    assert response.json()["model_id"] == two_version_bundles["1"]


def test_unknown_model_or_version_returns_404_with_choices(
    two_version_bundles: dict[str, str],
) -> None:
    with _client({"X-API-Key": "test-api-key"}) as client:
        bad_version = _classify(client, model="tiny_classifier", version="9")
        bad_model = _classify(client, model="resnet50")
        conflict = _classify(client, model="tiny_classifier", name="resnet50")
    reset_engine()

    assert bad_version.status_code == 404
    assert bad_version.json()["error"]["code"] == "model_not_found"
    assert "available=['1', '2']" in bad_version.json()["error"]["message"]
    assert bad_model.status_code == 404
    assert bad_model.json()["error"]["code"] == "model_not_found"
    assert "available=['tiny_classifier']" in bad_model.json()["error"]["message"]
    assert conflict.status_code == 422
    assert conflict.json()["error"]["code"] == "validation_error"


def test_prediction_reads_require_api_key(
    two_version_bundles: dict[str, str],
) -> None:
    with _client({"X-API-Key": "test-api-key"}) as client:
        created = _classify(client, model="tiny_classifier")
        prediction_id = created.json()["prediction_id"]
        with_key_list = client.get("/api/v1/catalog/predictions")
        with_key_one = client.get(f"/api/v1/catalog/predictions/{prediction_id}")
    with _client() as anon:
        no_key_list = anon.get("/api/v1/catalog/predictions")
        no_key_one = anon.get(f"/api/v1/catalog/predictions/{prediction_id}")
        datasets = anon.get("/api/v1/catalog/datasets")
        catalog_models = anon.get("/api/v1/catalog/models")
    reset_engine()

    assert created.status_code == 200, created.text
    assert with_key_list.status_code == 200
    assert with_key_one.status_code == 200
    assert with_key_one.json()["id"] == prediction_id
    for response in (no_key_list, no_key_one):
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "unauthorized"
    # Dataset and model catalog listings stay open.
    assert datasets.status_code == 200
    assert catalog_models.status_code == 200


@pytest.mark.parametrize(
    ("setting", "cores", "expected"), [(0, 6, 6), (3, 6, 3), (0, None, 0)]
)
def test_session_thread_count_is_set_explicitly(
    tmp_path: Path, setting: int, cores: int | None, expected: int
) -> None:
    # ORT pins its workers to cores only when the count is left at 0.
    _write_classifier(tmp_path)
    settings = replace(_settings(tmp_path), intra_op_num_threads=setting)
    with patch("api.services.model_service.psutil.cpu_count", return_value=cores):
        service = ModelService()
        service.load_all(settings)
    session = service.bundles[0].sessions["fp32"].session
    assert session.get_session_options().intra_op_num_threads == expected
