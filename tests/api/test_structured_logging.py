"""G6: structured JSON logs and X-Request-ID correlation."""

from __future__ import annotations

import io
import json
import logging
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse, StreamingResponse

from api.middleware.request_logging import RequestLoggingMiddleware
from api.utils.logging import (
    ACCESS_LOGGER_NAME,
    REQUEST_ID_HEADER,
    JsonFormatter,
    RequestIdFilter,
    get_request_id,
    normalize_incoming_request_id,
    request_id_ctx,
    setup_logging,
)
from tests.api.bundle_fixtures import solid_jpeg


@pytest.fixture
def access_log_capture() -> Any:
    """Capture ``api.access`` records with the JSON formatter applied."""
    records: list[logging.LogRecord] = []
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    collect = _Collect()
    logger = logging.getLogger(ACCESS_LOGGER_NAME)
    previous_level = logger.level
    previous_propagate = logger.propagate
    previous_disabled = logger.disabled
    logger.disabled = False
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    logger.addHandler(collect)
    try:
        yield logger, records, stream
    finally:
        logger.removeHandler(handler)
        logger.removeHandler(collect)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        logger.disabled = previous_disabled


def _build_probe_app() -> FastAPI:
    """Minimal app that returns the active request id from the context var."""
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/probe")
    def probe() -> dict[str, Any]:
        return {"request_id": get_request_id()}

    @app.get("/health")
    def health() -> PlainTextResponse:
        return PlainTextResponse("ok")

    return app


def test_setup_logging_emits_json_with_request_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Root JSON handler includes the context request id on every line."""
    setup_logging()
    token = request_id_ctx.set("ctx-json-1")
    try:
        logging.getLogger("api.test").info("hello structured")
    finally:
        request_id_ctx.reset(token)

    captured = capsys.readouterr().out.strip().splitlines()
    assert captured, "expected at least one JSON log line"
    payload = json.loads(captured[-1])
    assert payload["message"] == "hello structured"
    assert payload["request_id"] == "ctx-json-1"
    assert payload["level"] == "INFO"


def test_setup_logging_routes_uvicorn_loggers_through_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Uvicorn access/error loggers emit JSON lines with ``request_id``."""
    # Simulate Uvicorn's default non-propagating handlers + a raised log level.
    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.addHandler(logging.StreamHandler(io.StringIO()))
        logger.propagate = False
        logger.setLevel(logging.WARNING)

    setup_logging()
    token = request_id_ctx.set("uvicorn-corr-9")
    try:
        logging.getLogger("uvicorn.access").info('127.0.0.1 - "GET /health" 200')
        logging.getLogger("uvicorn.error").warning("worker starting")
    finally:
        request_id_ctx.reset(token)

    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        assert logger.propagate is True
        assert logger.handlers == []
        assert logger.level == logging.WARNING

    lines = [
        json.loads(line)
        for line in capsys.readouterr().out.strip().splitlines()
        if line.startswith("{")
    ]
    by_logger = {row["logger"]: row for row in lines}
    assert "uvicorn.access" not in by_logger  # WARNING threshold suppresses INFO
    assert by_logger["uvicorn.error"]["request_id"] == "uvicorn-corr-9"
    assert by_logger["uvicorn.error"]["level"] == "WARNING"


def test_setup_logging_follows_replaced_stdout() -> None:
    """Root handler writes to the live ``sys.stdout`` after it is replaced."""
    setup_logging()
    replacement = io.StringIO()
    previous = sys.stdout
    sys.stdout = replacement
    try:
        token = request_id_ctx.set("stdout-live-1")
        try:
            logging.getLogger("api.test").info("after stdout swap")
        finally:
            request_id_ctx.reset(token)
        payload = json.loads(replacement.getvalue().strip().splitlines()[-1])
    finally:
        sys.stdout = previous

    assert payload["message"] == "after stdout swap"
    assert payload["request_id"] == "stdout-live-1"


def test_incoming_request_id_echoed_in_header_and_log(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """An ``X-Request-ID`` is returned and appears on the access log line."""
    _, records, stream = access_log_capture
    client = TestClient(_build_probe_app())
    response = client.get("/probe", headers={REQUEST_ID_HEADER: "client-req-42"})

    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == "client-req-42"
    assert response.json()["request_id"] == "client-req-42"

    assert records, "expected an access log record"
    access = records[-1]
    assert access.request_id == "client-req-42"
    assert access.method == "GET"
    assert access.path == "/probe"
    assert access.status == 200
    assert isinstance(access.latency_ms, float)

    line = stream.getvalue().strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["request_id"] == "client-req-42"
    assert payload["method"] == "GET"
    assert payload["path"] == "/probe"
    assert payload["status"] == 200
    assert "latency_ms" in payload


def test_missing_request_id_generates_uuid(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """Requests without ``X-Request-ID`` receive a generated UUID4."""
    _, records, _ = access_log_capture
    client = TestClient(_build_probe_app())
    response = client.get("/health")

    assert response.status_code == 200
    generated = response.headers[REQUEST_ID_HEADER]
    uuid.UUID(generated)  # raises if not a valid UUID
    assert records[-1].request_id == generated
    assert response.headers[REQUEST_ID_HEADER] == records[-1].request_id


def test_api_key_header_never_appears_in_access_logs(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """Access logs must not echo API keys from request headers."""
    _, records, stream = access_log_capture
    secret = "super-secret-api-key-do-not-leak"
    client = TestClient(_build_probe_app())
    response = client.get(
        "/health",
        headers={
            REQUEST_ID_HEADER: "no-leak",
            "X-API-Key": secret,
            "Authorization": f"Bearer {secret}",
        },
    )

    assert response.status_code == 200
    assert records, "expected an access log record"
    blob = stream.getvalue()
    assert secret not in blob
    assert "X-API-Key" not in blob
    assert "Authorization" not in blob
    assert "Bearer" not in blob

    # Record attributes should also stay free of secrets.
    for record in records:
        assert secret not in str(record.__dict__)
        assert secret not in record.getMessage()


def test_json_formatter_omits_redacted_extras() -> None:
    """Known secret/image extra keys are not serialized into JSON lines."""
    record = logging.LogRecord(
        name="api.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="safe message",
        args=(),
        exc_info=None,
    )
    record.request_id = "r1"
    record.api_key = "should-not-appear"
    record.image_bytes = b"\xff\xd8not-an-image"
    record.method = "GET"

    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["message"] == "safe message"
    assert payload["request_id"] == "r1"
    assert payload["method"] == "GET"
    assert "api_key" not in payload
    assert "image_bytes" not in payload
    assert "should-not-appear" not in line


def test_main_app_returns_request_id_header() -> None:
    """The real FastAPI app echoes or generates ``X-Request-ID``."""
    from api.main import app

    with TestClient(app) as client:
        echoed = client.get("/api/v1/health", headers={REQUEST_ID_HEADER: "main-1"})
        assert echoed.headers[REQUEST_ID_HEADER] == "main-1"

        generated = client.get("/health")
        uuid.UUID(generated.headers[REQUEST_ID_HEADER])


def test_normalize_incoming_request_id_rejects_blank_and_overlong() -> None:
    """Blank or overlong ``X-Request-ID`` values are replaced by a generated id."""
    assert normalize_incoming_request_id("gw-1") == "gw-1"
    assert normalize_incoming_request_id("  ") is None
    assert normalize_incoming_request_id("x" * 129) is None
    assert normalize_incoming_request_id("x" * 128) == "x" * 128


def test_unhandled_error_response_includes_request_id(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """Unhandled exceptions return the canonical JSON 500 with request id."""
    _, records, _ = access_log_capture
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("explode")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/boom", headers={REQUEST_ID_HEADER: "err-corr-1"})

    assert response.status_code == 500
    assert response.headers[REQUEST_ID_HEADER] == "err-corr-1"
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "An unexpected error occurred",
            "request_id": "err-corr-1",
        }
    }
    assert records[-1].request_id == "err-corr-1"
    assert records[-1].status == 500


def test_error_after_response_started_is_reraised_not_answered_twice(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """Once headers are sent, a second (500) response would break ASGI."""
    _, records, _ = access_log_capture
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    def chunks() -> Iterator[bytes]:
        yield b"partial"
        raise RuntimeError("stream broke")

    @app.get("/stream")
    def stream() -> StreamingResponse:
        return StreamingResponse(chunks(), media_type="text/plain")

    client = TestClient(app)
    with pytest.raises(RuntimeError, match="stream broke"):
        client.get("/stream", headers={REQUEST_ID_HEADER: "stream-corr-1"})

    # The access line still records the status that was already sent.
    assert records[-1].request_id == "stream-corr-1"
    assert records[-1].status == 200


def test_access_log_reads_fields_routes_set_on_request_state(
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    _, records, _ = access_log_capture
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)

    @app.get("/tagged")
    def tagged(request: Request) -> dict[str, str]:
        request.state.model = "tiny"
        request.state.cache_hit = True
        request.state.not_logged = "secret"
        return {}

    TestClient(app).get("/tagged")

    record = records[-1]
    assert (record.model, record.cache_hit) == ("tiny", True)
    assert not hasattr(record, "not_logged")
    assert not hasattr(record, "version")


@pytest.fixture
def classify_client(
    tmp_path: Path,
    catalog_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """ONNX classify client with a tiny catalog-backed serving bundle."""
    from api.main import app
    from models.db.session import init_db, reset_engine
    from models.db.settings import load_database_settings
    from tests.api.bundle_fixtures import register_catalog_for_bundle, write_bundle

    assert catalog_db
    models_dir = tmp_path / "serving" / "models"
    model_id = register_catalog_for_bundle(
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
        model_id=model_id,
    )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client, model_id
    reset_engine()


def test_classify_persists_header_request_id_on_prediction_row(
    classify_client: tuple[TestClient, str],
) -> None:
    """Classify without a form request_id stores ``X-Request-ID`` as correlation_id."""
    from models.db.repositories.predictions import list_predictions
    from models.db.session import get_session

    client, model_id = classify_client
    correlation_id = "gw-classify-corr"
    response = client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data={"name": "tiny_classifier"},
        headers={REQUEST_ID_HEADER: correlation_id},
    )
    listed = client.get(
        "/api/v1/catalog/predictions",
        params={"correlation_id": correlation_id},
    )

    assert response.status_code == 200, response.text
    assert response.headers[REQUEST_ID_HEADER] == correlation_id
    assert response.json()["request_id"] is None

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].correlation_id == correlation_id
    assert rows[0].request_id is None
    assert listed.status_code == 200, listed.text
    assert len(listed.json()) == 1
    assert listed.json()[0]["correlation_id"] == correlation_id


def test_classify_access_log_includes_model_version_and_format(
    classify_client: tuple[TestClient, str],
    access_log_capture: tuple[logging.Logger, list[logging.LogRecord], io.StringIO],
) -> None:
    """A classify request writes model, version and format on the access line."""
    _, records, _ = access_log_capture
    client, _model_id = classify_client
    response = client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data={"name": "tiny_classifier"},
    )
    assert response.status_code == 200, response.text
    access_records = [
        record
        for record in records
        if getattr(record, "path", None) == "/api/v1/classify"
    ]
    assert access_records
    record = access_records[-1]
    assert record.model == "tiny_classifier"
    assert record.version == "1"
    assert record.format == "fp32"


def test_reused_correlation_id_does_not_replay_a_new_image(
    classify_client: tuple[TestClient, str],
) -> None:
    """A reused ``X-Request-ID`` must not short-circuit a different classify."""
    from models.db.repositories.predictions import list_predictions
    from models.db.session import get_session

    client, model_id = classify_client
    headers = {REQUEST_ID_HEADER: "reused-corr"}
    first = client.post(
        "/api/v1/classify",
        files={"file": ("a.jpg", solid_jpeg(size=(48, 48)), "image/jpeg")},
        data={"name": "tiny_classifier"},
        headers=headers,
    )
    second = client.post(
        "/api/v1/classify",
        files={"file": ("b.jpg", solid_jpeg(size=(32, 32)), "image/jpeg")},
        data={"name": "tiny_classifier"},
        headers=headers,
    )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["prediction_id"] != second.json()["prediction_id"]

    with get_session() as session:
        rows = list_predictions(session, correlation_id="reused-corr")
    assert len(rows) == 2
    assert {str(row.model_id) for row in rows} == {model_id}


def test_overlong_request_id_is_replaced_and_classify_succeeds(
    classify_client: tuple[TestClient, str],
) -> None:
    """Headers longer than 128 characters are replaced before persistence."""
    from models.db.repositories.predictions import list_predictions
    from models.db.session import get_session

    client, model_id = classify_client
    long_id = "L" * 129
    response = client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", solid_jpeg(), "image/jpeg")},
        data={"name": "tiny_classifier"},
        headers={REQUEST_ID_HEADER: long_id},
    )

    assert response.status_code == 200, response.text
    generated = response.headers[REQUEST_ID_HEADER]
    uuid.UUID(generated)
    assert generated != long_id

    with get_session() as session:
        rows = list_predictions(session, model_id=model_id)
    assert len(rows) == 1
    assert rows[0].correlation_id == generated
