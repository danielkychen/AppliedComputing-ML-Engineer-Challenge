"""Canonical API error envelope and exception mapping."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.exceptions import (
    APIError,
    InvalidImage,
    ModelNotFound,
    ModelUnavailable,
    RateLimited,
    register_exception_handlers,
)


def _error_app() -> FastAPI:
    """Minimal app that raises each mapped exception for handler tests."""
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/raise/{kind}")
    def raise_kind(kind: str) -> dict[str, str]:
        mapping: dict[str, Exception] = {
            "model_not_found": ModelNotFound("Model abc was not found"),
            "invalid_image": InvalidImage("Upload is not a valid image"),
            "rate_limited": RateLimited("Too many requests"),
            "model_unavailable": ModelUnavailable("Model circuit open"),
            "api_error": APIError("Generic API failure", code="custom_code", status_code=409),
            "http_404": HTTPException(status_code=404, detail="missing row"),
            "http_dict": HTTPException(
                status_code=503,
                detail={"status": "degraded", "database": "unreachable"},
            ),
            "unexpected": RuntimeError("boom"),
        }
        exc = mapping.get(kind)
        if exc is None:
            raise HTTPException(status_code=400, detail=f"unknown kind {kind}")
        raise exc

    @app.post("/echo")
    def echo(payload: dict[str, str]) -> dict[str, str]:
        return payload

    return app


@pytest.fixture
def client() -> TestClient:
    with TestClient(_error_app(), raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("kind", "status_code", "code", "message_substr"),
    [
        ("model_not_found", 404, "model_not_found", "not found"),
        ("invalid_image", 400, "invalid_image", "valid image"),
        ("rate_limited", 429, "rate_limited", "Too many"),
        ("model_unavailable", 503, "model_unavailable", "circuit"),
        ("api_error", 409, "custom_code", "Generic API"),
        ("http_404", 404, "not_found", "missing row"),
    ],
)
def test_each_exception_maps_to_status_and_code(
    client: TestClient,
    kind: str,
    status_code: int,
    code: str,
    message_substr: str,
) -> None:
    response = client.get(
        f"/raise/{kind}",
        headers={"X-Request-ID": f"req-{kind}"},
    )
    assert response.status_code == status_code
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert error["code"] == code
    assert message_substr in error["message"]
    assert error["request_id"] == f"req-{kind}"


def test_http_exception_dict_detail_is_json_message(client: TestClient) -> None:
    response = client.get(
        "/raise/http_dict",
        headers={"X-Request-ID": "req-dict"},
    )
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "service_unavailable"
    assert "unreachable" in error["message"]
    assert "degraded" in error["message"]
    assert error["request_id"] == "req-dict"


def test_validation_error_uses_canonical_shape(client: TestClient) -> None:
    response = client.post(
        "/echo",
        json=["not", "an", "object"],
        headers={"X-Request-ID": "req-validation"},
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"] == "req-validation"
    assert isinstance(error["message"], str)
    assert error["message"]


def test_unexpected_error_returns_500_with_request_id_and_logs_trace(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR, logger="api.exceptions"):
        response = client.get(
            "/raise/unexpected",
            headers={"X-Request-ID": "req-boom"},
        )
    assert response.status_code == 500
    error = response.json()["error"]
    assert error == {
        "code": "internal_error",
        "message": "An unexpected error occurred",
        "request_id": "req-boom",
    }
    assert "RuntimeError" not in error["message"]
    assert "Traceback" not in response.text
    assert any("Unhandled API error" in record.message for record in caplog.records)
    assert any(record.exc_info is not None for record in caplog.records)


def test_request_id_falls_back_to_header_when_g6_absent(client: TestClient) -> None:
    response = client.get(
        "/raise/http_404",
        headers={"X-Request-ID": "from-header"},
    )
    assert response.json()["error"]["request_id"] == "from-header"


def test_request_id_prefers_g6_context_variable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
    fake_mod = types.ModuleType("api.utils.logging")
    fake_mod.request_id_ctx = request_id_ctx  # type: ignore[attr-defined]
    fake_mod.get_request_id = lambda: request_id_ctx.get()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "api.utils.logging", fake_mod)

    token = request_id_ctx.set("from-g6-context")
    try:
        response = client.get(
            "/raise/http_404",
            headers={"X-Request-ID": "from-header"},
        )
    finally:
        request_id_ctx.reset(token)

    assert response.json()["error"]["request_id"] == "from-g6-context"


def test_main_app_errors_use_canonical_shape(catalog_db: Path) -> None:
    from api.main import app
    from models.db.session import init_db, reset_engine
    from models.db.settings import load_database_settings

    _ = catalog_db
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, raise_server_exceptions=False) as main_client:
        response = main_client.get(
            "/api/v1/catalog/datasets/not-a-uuid",
            headers={"X-Request-ID": "main-validation"},
        )
    reset_engine()
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"] == "main-validation"
