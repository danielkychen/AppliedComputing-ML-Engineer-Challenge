"""Upload routes check the API key before they read the request body."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from api.deps import get_settings
from api.main import app
from api.middleware.auth import (
    API_KEY_HEADER,
    ApiKeyIdentity,
    api_key_header,
    hash_api_key,
    require_api_key,
)
from api.middleware.rate_limit import TieredRateLimiter
from api.openapi import API_KEYS_NOT_CONFIGURED, UNAUTHORIZED
from api.settings import (
    ENV_API_KEY,
    ENV_API_KEYS,
    ENV_API_KEYS_FILE,
    ENV_MODELS_DIR,
    ApiKeyRole,
    load_api_settings,
)
from models.db.session import reset_engine
from tests.api.bundle_fixtures import (
    TINY_CLASSIFIER,
    TINY_DETECTOR,
    TINY_SIMILARITY,
    solid_jpeg,
    write_registered_bundles,
    write_similarity_bundle,
)

VALID_KEY = "upload-auth-key"
REQUEST_ID = "upload-auth-request"
# Path -> (file field, form fields) of a request that succeeds with a valid key.
UPLOAD_ROUTES: dict[str, tuple[str, dict[str, str]]] = {
    "/api/v1/classify": ("file", {"model": TINY_CLASSIFIER}),
    "/api/v1/detect": ("file", {"model": TINY_DETECTOR}),
    "/api/v1/similar": ("file", {"model": TINY_SIMILARITY}),
    "/api/v1/batch": ("files", {"task": "classify", "model": TINY_CLASSIFIER}),
}

each_upload_route = pytest.mark.parametrize("path", list(UPLOAD_ROUTES))


@dataclass
class Exchange:
    """Response to one ASGI request and how often the app read its body."""

    response: httpx.Response
    body_reads: int


def _send(client: TestClient, path: str, key: str | None = None) -> Exchange:
    """POST a valid upload to ``path`` through the ASGI app, counting body reads."""
    field, data = UPLOAD_ROUTES[path]
    headers = {"X-Request-ID": REQUEST_ID}
    if key is not None:
        headers[API_KEY_HEADER] = key
    request = httpx.Request(
        "POST",
        f"http://testserver{path}",
        headers=headers,
        files={field: ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data=data,
    )
    body = request.read()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }
    reads = 0
    messages: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        if reads == 1:
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    assert client.portal is not None
    client.portal.call(app, scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    content = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    response = httpx.Response(
        start["status"], headers=start["headers"], content=content
    )
    return Exchange(response, reads)


@pytest.fixture
def models_dir(catalog_db: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure one key and an empty serving models directory."""
    root = catalog_db / "serving"
    root.mkdir()
    monkeypatch.setenv(ENV_MODELS_DIR, str(root))
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    monkeypatch.delenv(ENV_API_KEYS_FILE, raising=False)
    monkeypatch.setenv(ENV_API_KEYS, f"{hash_api_key(VALID_KEY)}:internal")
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


@pytest.fixture
def override() -> Iterator[Callable[[Callable[..., Any], Callable[..., Any]], None]]:
    """Set dependency overrides on the app and remove them afterwards."""
    added: list[Callable[..., Any]] = []

    def _override(dependency: Callable[..., Any], replacement: Callable[..., Any]):
        app.dependency_overrides[dependency] = replacement
        added.append(dependency)

    yield _override
    for dependency in added:
        app.dependency_overrides.pop(dependency, None)


def _assert_rejected_unread(exchange: Exchange, status: int, expected: Any) -> None:
    response = exchange.response
    assert response.status_code == status, response.text
    assert exchange.body_reads == 0
    assert response.headers["X-Request-ID"] == REQUEST_ID
    assert response.json() == {
        "error": {
            "code": expected.code,
            "message": expected.message,
            "request_id": REQUEST_ID,
        }
    }


def test_every_multipart_route_is_covered() -> None:
    multipart = {
        path
        for path, operations in app.openapi()["paths"].items()
        for operation in operations.values()
        if "multipart/form-data" in operation.get("requestBody", {}).get("content", {})
    }
    assert multipart == set(UPLOAD_ROUTES)


@each_upload_route
@pytest.mark.parametrize("key", [None, "not-a-key"], ids=["missing", "unknown"])
def test_invalid_key_is_rejected_before_the_body_is_read(
    client: TestClient, path: str, key: str | None
) -> None:
    _assert_rejected_unread(_send(client, path, key), 401, UNAUTHORIZED)


def test_no_configured_keys_is_rejected_before_the_body_is_read(
    models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert models_dir.is_dir()
    monkeypatch.delenv(ENV_API_KEYS)
    with TestClient(app) as client:
        for path in UPLOAD_ROUTES:
            exchange = _send(client, path, VALID_KEY)
            _assert_rejected_unread(exchange, 503, API_KEYS_NOT_CONFIGURED)
    reset_engine()


def _recording(calls: list[Any], value: Any) -> Callable[[], Any]:
    def replacement() -> Any:
        calls.append(value)
        return value

    return replacement


def test_valid_key_and_overrides_still_serve_uploads(
    tiny_bundles: None,
    client: TestClient,
    override: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks: list[str] = []
    original = TieredRateLimiter.check

    async def counting_check(self: TieredRateLimiter, key_hash: str, tier: str):
        checks.append(key_hash)
        return await original(self, key_hash, tier)

    monkeypatch.setattr(TieredRateLimiter, "check", counting_check)
    for path in UPLOAD_ROUTES:
        checks.clear()
        labels = {"method": "POST", "route": path, "status": "200"}
        before = REGISTRY.get_sample_value("http_requests_total", labels) or 0.0

        exchange = _send(client, path, VALID_KEY)

        assert exchange.response.status_code == 200, (path, exchange.response.text)
        assert exchange.body_reads >= 1, path
        assert exchange.response.headers["X-Request-ID"] == REQUEST_ID
        assert checks == [hash_api_key(VALID_KEY)], path
        after = REGISTRY.get_sample_value("http_requests_total", labels)
        assert after == before + 1, path

    monkeypatch.setenv(ENV_API_KEYS, f"{hash_api_key('override-key')}:internal")
    settings = load_api_settings()
    override(get_settings, lambda: settings)
    for path in UPLOAD_ROUTES:
        _assert_rejected_unread(_send(client, path, VALID_KEY), 401, UNAUTHORIZED)
        accepted = _send(client, path, "override-key")
        assert accepted.response.status_code == 200, (path, accepted.response.text)

    identity = ApiKeyIdentity(
        key_hash=hash_api_key("stand-in"), tier="internal", role=ApiKeyRole.INFERENCE
    )
    for dependency, value in [
        (require_api_key, identity),
        (api_key_header, "override-key"),
    ]:
        calls: list[Any] = []
        override(dependency, _recording(calls, value))
        for path in UPLOAD_ROUTES:
            calls.clear()
            exchange = _send(client, path)
            assert exchange.response.status_code == 200, (path, exchange.response.text)
            assert calls == [value], path
        app.dependency_overrides.pop(dependency)
