"""The app loads ONNX serving bundles from disk at startup (H2)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from models.serving_metadata import BUNDLE_FP32_NAME, BUNDLE_INT8_NAME
from tests.api.bundle_fixtures import write_bundle
from tests.integration.conftest import (
    CLASSIFIER,
    DETECTOR,
    ClientFactory,
    RedisKeys,
    image_sha256,
    random_jpeg,
)


def test_startup_loads_every_bundle_and_format_from_disk(
    client: TestClient, serving_bundles: dict[str, str]
) -> None:
    service = client.app.state.model_service
    loaded = {(bundle.name, bundle.version): bundle for bundle in service.bundles}

    assert set(loaded) == {(CLASSIFIER, "1"), (DETECTOR, "1")}
    for (name, _version), bundle in loaded.items():
        assert bundle.metadata["model_id"] == serving_bundles[name]
        assert set(bundle.sessions) == {"fp32", "int8"}

    listing = client.get("/api/v1/models")
    assert listing.status_code == 200, listing.text
    names = {model["name"] for model in listing.json()["models"]}
    assert names == {CLASSIFIER, DETECTOR}


def test_bundle_added_on_disk_is_served_after_a_restart(
    make_client: ClientFactory,
    serving_bundles: dict[str, str],
    tmp_path: Path,
    redis_keys: RedisKeys,
) -> None:
    first = make_client()
    assert first.app.state.model_service.bundles
    first.__exit__(None, None, None)

    models_dir = tmp_path / "serving" / "models"
    bundle_dir = write_bundle(
        models_dir,
        name=CLASSIFIER,
        version="2",
        task="classification",
        class_labels=["ant", "bee", "wasp"],
        image_size=32,
        model_id=serving_bundles[CLASSIFIER],
    )
    assert (bundle_dir / BUNDLE_FP32_NAME).is_file()
    assert (bundle_dir / BUNDLE_INT8_NAME).is_file()

    client = make_client()
    image = random_jpeg()
    redis_keys.track(f"ml-api:cache:result:*:{image_sha256(image)}:*")
    response = client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", image, "image/jpeg")},
        data={"model": CLASSIFIER, "top_k": "3"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"] == "2"
    labels = {item["label_name"] for item in body["prediction"]["top_k"]}
    assert labels == {"ant", "bee", "wasp"}
