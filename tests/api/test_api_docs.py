"""The committed OpenAPI file, its examples and the Postman collection."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from api.exceptions import ErrorResponse, error_body
from api.main import app
from api.models import examples
from api.models.batch import BatchJobResponse
from api.models.responses import (
    InferenceResponse,
    ModelListResponse,
    SimilarityResponse,
)
from api.models.schemas import (
    DatasetCreate,
    HealthResponse,
    ModelAliasRequest,
    PredictionBatchCreate,
    PredictionCreate,
)
from api.openapi import ErrorExample, error_responses
from models.db.tables.datasets import DatasetRead
from models.db.tables.models import ModelRecordRead
from models.db.tables.predictions import PredictionRead
from scripts.export_openapi import OPENAPI_PATH, REPO_ROOT, render_json
from scripts.export_postman import (
    COLLECTION_PATH,
    DEFAULT_BASE_URL,
    INTERNAL_PATHS,
    POSTMAN_SCHEMA,
    SAMPLE_IMAGE,
    build_collection,
    iter_operations,
)

STALE = "run `make postman` (it also refreshes the OpenAPI file) and commit the result"


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    return app.openapi()


@pytest.fixture(scope="module")
def collection() -> dict[str, Any]:
    return json.loads(COLLECTION_PATH.read_text(encoding="utf-8"))


def _operations(spec: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (method, path, op)
        for path, item in spec["paths"].items()
        for method, op in item.items()
    ]


def _requests(collection: dict[str, Any]) -> list[dict[str, Any]]:
    return [item["request"] for folder in collection["item"] for item in folder["item"]]


def _spec_path(url: dict[str, Any]) -> str:
    """Turn Postman's ``:name`` segments back into OpenAPI ``{name}``."""
    return "/" + "/".join(
        f"{{{part[1:]}}}" if part.startswith(":") else part for part in url["path"]
    )


# --- OpenAPI file ------------------------------------------------------------


def test_committed_openapi_matches_app(spec: dict[str, Any]) -> None:
    committed = OPENAPI_PATH.read_text(encoding="utf-8")
    assert committed == render_json(spec), f"docs/api/openapi.json is stale; {STALE}"


def test_every_success_response_has_an_example(spec: dict[str, Any]) -> None:
    schemas = spec["components"]["schemas"]
    missing = []
    for method, path, op in _operations(spec):
        for code, response in op["responses"].items():
            if not code.startswith("2"):
                continue
            for media in response.get("content", {}).values():
                ref = media.get("schema", {}).get("$ref", "")
                schema = schemas.get(ref.rsplit("/", 1)[-1], {})
                if not ({"example", "examples"} & media.keys() or "examples" in schema):
                    missing.append(f"{method.upper()} {path} {code}")
    assert not missing


def test_every_json_request_body_has_an_example(spec: dict[str, Any]) -> None:
    for method, path, op in _operations(spec):
        media = op.get("requestBody", {}).get("content", {}).get("application/json")
        if media is not None:
            assert "examples" in media, f"{method.upper()} {path}"


def test_error_responses_use_the_g7_body(spec: dict[str, Any]) -> None:
    """Every documented error is the canonical body, never FastAPI's default."""
    assert "HTTPValidationError" not in spec["components"]["schemas"]
    for method, path, op in _operations(spec):
        for code, response in op["responses"].items():
            if int(code) < 400 or "content" not in response:
                continue  # the gateway's 403 on /metrics has no JSON body
            media = response["content"]["application/json"]
            if path.endswith("/health"):
                continue  # 503 "unavailable" sends the health report itself
            assert media["schema"] == {"$ref": "#/components/schemas/ErrorResponse"}
            for example in media["examples"].values():
                error = ErrorResponse.model_validate(example["value"]).error
                assert code == "500" or error.code != "internal_error", (method, path)


def test_keyed_routes_declare_the_api_key_scheme(spec: dict[str, Any]) -> None:
    scheme = spec["components"]["securitySchemes"]["ApiKey"]
    assert scheme == {**scheme, "type": "apiKey", "in": "header", "name": "X-API-Key"}
    keyed = {
        (method, path)
        for method, path, op in _operations(spec)
        if op.get("security") == [{"ApiKey": []}]
    }
    assert ("post", "/api/v1/classify") in keyed
    assert ("post", "/api/v1/similar") in keyed
    # The serving model list and health stay open by design.
    for open_route in [("get", "/api/v1/models"), ("get", "/api/v1/health")]:
        assert open_route not in keyed
    # A keyed route still answers 401 without a key and documents it. Only
    # catalog routes, all of them keyed, also document the 403 for the role.
    for method, path, op in _operations(spec):
        in_catalog = path.startswith("/api/v1/catalog/")
        assert (method, path) in keyed or not in_catalog
        if (method, path) in keyed:
            assert "401" in op["responses"]
            assert ("403" in op["responses"]) == in_catalog, (method, path)


@pytest.mark.parametrize(
    ("model", "example"),
    [
        (InferenceResponse, examples.CLASSIFY_RESPONSE),
        (InferenceResponse, examples.DETECT_RESPONSE),
        (InferenceResponse, examples.DETECT_DEGRADED_RESPONSE),
        (SimilarityResponse, examples.SIMILAR_RESPONSE),
        (ModelListResponse, examples.MODEL_LIST_RESPONSE),
        (HealthResponse, examples.HEALTH_OK),
        (HealthResponse, examples.HEALTH_DEGRADED),
        (HealthResponse, examples.HEALTH_UNAVAILABLE),
        (BatchJobResponse, examples.BATCH_INLINE_RESPONSE),
        (BatchJobResponse, examples.BATCH_QUEUED_RESPONSE),
        (BatchJobResponse, examples.BATCH_RUNNING_RESPONSE),
        (DatasetCreate, examples.DATASET_CREATE),
        (DatasetRead, examples.DATASET_READ),
        (ModelRecordRead, examples.MODEL_RECORD_READ),
        (ModelAliasRequest, examples.MODEL_ALIAS_REQUEST),
        (PredictionCreate, examples.PREDICTION_CREATE),
        (PredictionRead, examples.PREDICTION_READ),
        (PredictionBatchCreate, examples.PREDICTION_BATCH_CREATE),
    ],
)
def test_examples_validate_against_their_models(
    model: type[BaseModel], example: dict[str, Any]
) -> None:
    model.model_validate(example)
    # No field in the example is unknown to the model.
    assert set(example) <= set(model.model_fields)


def test_error_examples_render_the_handler_body() -> None:
    example = ErrorExample.http(404, summary="s", message="m", name="x")
    responses = error_responses(example)
    value = responses[404]["content"]["application/json"]["examples"]["x"]["value"]
    assert value == error_body(
        code="not_found", message="m", request_id=examples.REQUEST_ID
    )
    with pytest.raises(ValueError, match="Duplicate"):
        error_responses(example, example)


# --- Postman collection ------------------------------------------------------


def test_committed_collection_matches_the_spec() -> None:
    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    committed = COLLECTION_PATH.read_text(encoding="utf-8")
    assert committed == render_json(build_collection(spec)), (
        f"docs/api/postman_collection.json is stale; {STALE}"
    )


def test_collection_is_postman_v21_with_gateway_variables(
    collection: dict[str, Any],
) -> None:
    assert collection["info"]["schema"] == POSTMAN_SCHEMA
    variables = {var["key"]: var["value"] for var in collection["variable"]}
    assert variables["baseUrl"] == DEFAULT_BASE_URL == "http://localhost:8000"
    assert "apiKey" in variables
    apikey = {entry["key"]: entry["value"] for entry in collection["auth"]["apikey"]}
    assert apikey == {"key": "X-API-Key", "value": "{{apiKey}}", "in": "header"}


def test_every_request_exists_in_the_spec(
    collection: dict[str, Any], spec: dict[str, Any]
) -> None:
    for request in _requests(collection):
        url = request["url"]
        assert url["host"] == ["{{baseUrl}}"]
        path = _spec_path(url)
        assert path in spec["paths"], path
        assert request["method"].lower() in spec["paths"][path], (
            request["method"],
            path,
        )


def test_collection_covers_every_public_route(
    collection: dict[str, Any], spec: dict[str, Any]
) -> None:
    covered = {
        (request["method"].lower(), _spec_path(request["url"]))
        for request in _requests(collection)
    }
    public = {(op.method, op.path) for op in iter_operations(spec)}
    assert covered == public
    assert INTERNAL_PATHS == {"/api/v1/metrics"}
    assert not any(path in INTERNAL_PATHS for _method, path in covered)


def test_open_routes_send_no_key(
    collection: dict[str, Any], spec: dict[str, Any]
) -> None:
    for request in _requests(collection):
        op = spec["paths"][_spec_path(request["url"])][request["method"].lower()]
        sends_key = request.get("auth", {}).get("type") != "noauth"
        assert sends_key == bool(op.get("security")), _spec_path(request["url"])


def test_uploads_use_the_committed_sample_image(collection: dict[str, Any]) -> None:
    assert (REPO_ROOT / SAMPLE_IMAGE).is_file()
    uploads = [
        field
        for request in _requests(collection)
        for field in request.get("body", {}).get("formdata", [])
        if field["type"] == "file"
    ]
    assert {field["key"] for field in uploads} == {"file", "files"}
    for field in uploads:
        sources = field["src"] if isinstance(field["src"], list) else [field["src"]]
        assert set(sources) == {SAMPLE_IMAGE}
