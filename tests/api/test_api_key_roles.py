"""Key roles: the catalog needs an admin key, inference works with either role."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.middleware.auth import API_KEY_HEADER, hash_api_key
from api.openapi import FORBIDDEN, UNAUTHORIZED
from api.settings import (
    ENV_API_KEY,
    ENV_API_KEY_DEFAULT_ROLE,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    ENV_MODELS_DIR,
)
from models.db.session import reset_engine
from scripts.export_postman import Operation, iter_operations
from tests.api.bundle_fixtures import (
    TINY_CLASSIFIER,
    TINY_DETECTOR,
    TINY_SIMILARITY,
    solid_jpeg,
    write_registered_bundles,
    write_similarity_bundle,
)

CATALOG_PREFIX = "/api/v1/catalog/"
# Every catalog route in the spec, so a new one is covered without a change here.
CATALOG_OPERATIONS = [
    op for op in iter_operations(app.openapi()) if op.path.startswith(CATALOG_PREFIX)
]
INFERENCE_KEY = "roles-inference-key"
ADMIN_KEY = "roles-admin-key"

each_catalog_route = pytest.mark.parametrize(
    "operation",
    CATALOG_OPERATIONS,
    ids=[f"{op.method.upper()} {op.path}" for op in CATALOG_OPERATIONS],
)


@pytest.fixture
def models_dir(catalog_db: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure one key of each role and an empty serving models directory."""
    root = catalog_db / "serving"
    root.mkdir()
    monkeypatch.setenv(ENV_MODELS_DIR, str(root))
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    # The inference key has no role, as in entries written before roles existed.
    monkeypatch.setenv(
        ENV_API_KEYS,
        f"{hash_api_key(INFERENCE_KEY)}:internal,"
        f"{hash_api_key(ADMIN_KEY)}:internal:admin",
    )
    return root


@pytest.fixture
def tiny_bundles(models_dir: Path, catalog_db: Path) -> None:
    """Serve the tiny classifier, detector and similarity index."""
    write_registered_bundles(models_dir, weights_dir=catalog_db)
    write_similarity_bundle(models_dir)


@pytest.fixture
def client(models_dir: Path) -> Iterator[TestClient]:
    """Yield a client of the full app, which sends no key by default."""
    assert models_dir.is_dir()
    with TestClient(app) as test_client:
        yield test_client
    reset_engine()


def _call(client: TestClient, operation: Operation, key: str | None = None):
    """Send ``operation`` without a body, with a random UUID per path parameter."""
    path = re.sub(r"\{\w+\}", str(uuid.uuid4()), operation.path)
    headers = {API_KEY_HEADER: key} if key else {}
    return client.request(operation.method, path, headers=headers)


def test_catalog_operations_cover_every_catalog_area() -> None:
    tags = {tag for op in CATALOG_OPERATIONS for tag in op.spec["tags"]}
    assert tags == {"datasets", "catalog models", "predictions"}


@each_catalog_route
def test_catalog_route_needs_an_admin_key(
    client: TestClient, operation: Operation
) -> None:
    missing = _call(client, operation)
    unknown = _call(client, operation, "not-a-key")
    inference = _call(client, operation, INFERENCE_KEY)
    admin = _call(client, operation, ADMIN_KEY)

    for response in (missing, unknown):
        assert response.status_code == 401
        assert response.json()["error"]["code"] == UNAUTHORIZED.code
        assert response.json()["error"]["message"] == UNAUTHORIZED.message
    assert inference.status_code == 403
    error = inference.json()["error"]
    # The documented example is the body the API really sends.
    assert (error["code"], error["message"]) == (FORBIDDEN.code, FORBIDDEN.message)
    assert error["request_id"] == inference.headers["X-Request-ID"]
    # Past the role check: an empty list, an unknown id or a missing body.
    assert admin.status_code in {200, 404, 422}, admin.text


@pytest.mark.parametrize("key", [INFERENCE_KEY, ADMIN_KEY])
def test_either_role_can_run_inference(
    tiny_bundles: None, client: TestClient, key: str
) -> None:
    headers = {API_KEY_HEADER: key}
    image = ("sample.jpg", solid_jpeg(), "image/jpeg")
    for path, model in [
        ("/api/v1/classify", TINY_CLASSIFIER),
        ("/api/v1/detect", TINY_DETECTOR),
        ("/api/v1/similar", TINY_SIMILARITY),
    ]:
        response = client.post(
            path, headers=headers, files={"file": image}, data={"model": model}
        )
        assert response.status_code == 200, response.text

    batch = client.post(
        "/api/v1/batch",
        headers=headers,
        files=[("files", image)],
        data={"task": "classify", "model": TINY_CLASSIFIER},
    )
    assert batch.status_code == 200, batch.text
    assert batch.json()["status"] == "completed"
    # Unknown job, or no Redis to look it up in; never a role error.
    job = client.get(f"/api/v1/batch/{uuid.uuid4()}", headers=headers)
    assert job.status_code in {404, 503}, job.text


@pytest.mark.parametrize(("role", "status"), [("", 200), ("inference", 403)])
def test_default_role_decides_what_the_legacy_key_may_call(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch, role: str, status: int
) -> None:
    """``API_KEY`` is an admin key unless ``API_KEY_DEFAULT_ROLE`` says otherwise."""
    assert models_dir.is_dir()
    monkeypatch.setenv(ENV_API_KEY, "roles-legacy-key")
    monkeypatch.setenv(ENV_API_KEY_DEFAULT_ROLE, role)
    with TestClient(app, headers={API_KEY_HEADER: "roles-legacy-key"}) as client:
        response = client.get(f"{CATALOG_PREFIX}models")
    reset_engine()
    assert response.status_code == status, response.text
