"""Public route layout for the versioned API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

# FastAPI docs helpers sit beside the unversioned health alias.
_UNVERSIONED_PUBLIC_PATHS = frozenset(
    {
        "/health",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/docs/oauth2-redirect",
    }
)


def _app_route_paths() -> set[str]:
    """Return every registered path, including FastAPI docs helpers."""
    return {path for route in app.routes if (path := getattr(route, "path", None))}


def test_public_routes_are_versioned_except_health_and_docs() -> None:
    """Every public route starts with ``/api/v1`` except health and docs."""
    public_paths = set(app.openapi()["paths"]) | _app_route_paths()
    assert public_paths, "expected the app to register public routes"

    unexpected = sorted(
        path
        for path in public_paths
        if path not in _UNVERSIONED_PUBLIC_PATHS and not path.startswith("/api/v1")
    )
    assert unexpected == []

    assert "/health" in public_paths
    assert "/api/v1/health" in public_paths
    assert "/api/v1/classify" in public_paths
    assert "/api/v1/detect" in public_paths
    assert "/api/v1/metrics" in public_paths
    assert "/api/v1/catalog/datasets" in public_paths
    assert "/api/v1/catalog/models" in public_paths
    assert "/api/v1/catalog/predictions" in public_paths
    assert "/docs" in public_paths
    assert "/redoc" in public_paths
    assert "/openapi.json" in public_paths


def test_unversioned_inference_and_catalog_paths_are_gone() -> None:
    """The pre-G1 unversioned inference and catalog paths return 404."""
    with TestClient(app) as client:
        assert client.post("/classify").status_code == 404
        assert client.post("/detect").status_code == 404
        assert client.get("/datasets").status_code == 404
        assert client.get("/models").status_code == 404
        assert client.get("/predictions").status_code == 404
        assert client.get("/health").status_code in {200, 503}
        assert client.get("/api/v1/health").status_code in {200, 503}
