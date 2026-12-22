"""Generate ``docs/api/postman_collection.json`` from the OpenAPI spec (G13).

``make postman`` refreshes ``docs/api/openapi.json`` first, then runs
``python -m scripts.export_postman``, so the collection cannot drift from the
spec. The output is a Postman v2.1 collection:

* one folder per OpenAPI tag, in the spec's tag order;
* collection variables ``baseUrl`` (the gateway, ``http://localhost:8000``),
  ``apiKey``, and one per path parameter, seeded with the spec's example;
* collection-level API key auth from the spec's security scheme, with
  ``noauth`` on routes that need no key;
* request bodies from the spec's examples: JSON bodies use the request
  example, multipart forms send required fields and fields with an example
  (others are present but switched off), and file fields upload
  ``docs/api/sample.jpg``;
* a test on every request that the status is one the spec documents, and a
  script on ``POST /api/v1/batch`` that saves a queued job's id for
  ``GET /api/v1/batch/{job_id}``.

Routes the gateway blocks (``/api/v1/metrics``) are left out.

A generator such as ``openapi-to-postmanv2`` would need Node.js and still
miss the gateway variables, sample upload and status tests, so this short
script maps the parts of OpenAPI the API uses.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.export_openapi import OPENAPI_PATH, REPO_ROOT, render_json

COLLECTION_PATH = REPO_ROOT / "docs" / "api" / "postman_collection.json"
POSTMAN_SCHEMA = "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
DEFAULT_BASE_URL = "http://localhost:8000"
# Relative to the repo root; run Newman with ``--working-dir .``.
SAMPLE_IMAGE = "docs/api/sample.jpg"
# Uploads per multipart file array, so a batch request has two images.
FILES_PER_ARRAY = 2
# The gateway (I3) answers 403 on these; Prometheus scrapes ml-api directly.
INTERNAL_PATHS = frozenset({"/api/v1/metrics"})
HTTP_METHODS = ("get", "post", "put", "patch", "delete")


@dataclass(frozen=True)
class Capture:
    """Save a response field as a collection variable for later requests.

    Attributes:
        status_code: Response status that carries the field.
        field: Top-level field of the JSON response.
        variable: Collection variable to set.
    """

    status_code: int
    field: str
    variable: str


CAPTURES: dict[tuple[str, str], Capture] = {
    ("post", "/api/v1/batch"): Capture(202, "job_id", "job_id"),
}


@dataclass(frozen=True)
class Operation:
    """One OpenAPI operation."""

    path: str
    method: str
    spec: dict[str, Any]

    @property
    def tag(self) -> str:
        """Return the operation's first tag, which names its folder."""
        return (self.spec.get("tags") or ["default"])[0]


def iter_operations(spec: dict[str, Any]) -> Iterator[Operation]:
    """Yield the spec's operations in path order, skipping internal paths."""
    for path, item in spec["paths"].items():
        if path in INTERNAL_PATHS:
            continue
        for method in HTTP_METHODS:
            if method in item:
                yield Operation(path, method, item[method])


def resolve(spec: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Follow a local ``$ref`` such as ``#/components/schemas/Name``."""
    while "$ref" in schema:
        node: Any = spec
        for part in schema["$ref"].removeprefix("#/").split("/"):
            node = node[part]
        schema = node
    return schema


def example_of(schema: dict[str, Any]) -> tuple[bool, Any]:
    """Return ``(has_example, value)`` from a schema's examples or default."""
    if schema.get("examples"):
        return True, schema["examples"][0]
    if "example" in schema:
        return True, schema["example"]
    if "default" in schema:
        return False, schema["default"]
    if schema.get("enum"):
        return False, schema["enum"][0]
    return False, None


def as_text(value: Any) -> str:
    """Render a parameter value as Postman text."""
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value)


def is_binary(schema: dict[str, Any]) -> bool:
    """Return whether a schema describes an uploaded file."""
    return schema.get("format") == "binary" or "contentMediaType" in schema


def _api_key_auth(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Return Postman API key auth for the spec's header API key scheme."""
    for scheme in spec.get("components", {}).get("securitySchemes", {}).values():
        if scheme.get("type") == "apiKey":
            return {
                "type": "apikey",
                "apikey": [
                    {"key": "key", "value": scheme["name"], "type": "string"},
                    {"key": "value", "value": "{{apiKey}}", "type": "string"},
                    {"key": "in", "value": scheme["in"], "type": "string"},
                ],
            }
    return None


def _parameters(op: Operation, location: str) -> list[dict[str, Any]]:
    """Return the operation's parameters in one location (path or query)."""
    return [p for p in op.spec.get("parameters", []) if p["in"] == location]


def _url(op: Operation) -> dict[str, Any]:
    """Build the Postman URL with path variables and query parameters."""
    segments = [
        f":{part[1:-1]}" if part.startswith("{") else part
        for part in op.path.strip("/").split("/")
    ]
    query = []
    for param in _parameters(op, "query"):
        has_example, value = example_of(param.get("schema", {}))
        query.append(
            {
                "key": param["name"],
                "value": as_text(value),
                "description": param.get("description", ""),
                "disabled": not (param.get("required") or has_example),
            }
        )
    raw_query = "&".join(
        f"{item['key']}={item['value']}" for item in query if not item["disabled"]
    )
    url: dict[str, Any] = {
        "raw": "{{baseUrl}}/"
        + "/".join(segments)
        + (f"?{raw_query}" if raw_query else ""),
        "host": ["{{baseUrl}}"],
        "path": segments,
    }
    if query:
        url["query"] = query
    variables = [
        {
            "key": param["name"],
            "value": "{{" + param["name"] + "}}",
            "description": param.get("description", ""),
        }
        for param in _parameters(op, "path")
    ]
    if variables:
        url["variable"] = variables
    return url


def _form_fields(spec: dict[str, Any], schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Map a multipart schema to Postman ``formdata`` entries."""
    required = set(schema.get("required", []))
    fields = []
    for name, prop in schema.get("properties", {}).items():
        prop = resolve(spec, prop)
        entry: dict[str, Any] = {
            "key": name,
            "description": prop.get("description", ""),
        }
        if is_binary(prop):
            entry.update(type="file", src=SAMPLE_IMAGE)
        elif prop.get("type") == "array" and is_binary(prop.get("items", {})):
            entry.update(type="file", src=[SAMPLE_IMAGE] * FILES_PER_ARRAY)
        else:
            has_example, value = example_of(prop)
            entry.update(
                type="text",
                value=as_text(value),
                disabled=not (name in required or has_example),
            )
        fields.append(entry)
    return fields


def _json_example(spec: dict[str, Any], media: dict[str, Any]) -> Any:
    """Return the first example of a JSON request body."""
    if media.get("examples"):
        return next(iter(media["examples"].values()))["value"]
    if "example" in media:
        return media["example"]
    return example_of(resolve(spec, media.get("schema", {})))[1] or {}


def _body(
    spec: dict[str, Any], op: Operation
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Return the Postman body and the headers it needs."""
    content = op.spec.get("requestBody", {}).get("content", {})
    if "multipart/form-data" in content:
        schema = resolve(spec, content["multipart/form-data"]["schema"])
        return {"mode": "formdata", "formdata": _form_fields(spec, schema)}, []
    if "application/json" in content:
        example = _json_example(spec, content["application/json"])
        body = {
            "mode": "raw",
            "raw": json.dumps(example, indent=2),
            "options": {"raw": {"language": "json"}},
        }
        return body, [{"key": "Content-Type", "value": "application/json"}]
    return None, []


def _test_script(op: Operation) -> list[str]:
    """Return the request's Postman test script lines."""
    documented = sorted(int(code) for code in op.spec["responses"] if code != "500")
    lines = [
        'pm.test("status is documented in the OpenAPI spec", function () {',
        f"    pm.expect(pm.response.code).to.be.oneOf({json.dumps(documented)});",
        "});",
    ]
    capture = CAPTURES.get((op.method, op.path))
    if capture is not None:
        lines += [
            f"if (pm.response.code === {capture.status_code}) {{",
            f'    pm.collectionVariables.set("{capture.variable}", '
            f"pm.response.json().{capture.field});",
            "}",
        ]
    return lines


def _item(spec: dict[str, Any], op: Operation, name: str) -> dict[str, Any]:
    """Build one Postman request item."""
    body, headers = _body(spec, op)
    request: dict[str, Any] = {
        "method": op.method.upper(),
        "header": headers,
        "url": _url(op),
        "description": op.spec.get("description", ""),
    }
    if body is not None:
        request["body"] = body
    if not op.spec.get("security"):
        request["auth"] = {"type": "noauth"}
    return {
        "name": name,
        "request": request,
        "event": [
            {
                "listen": "test",
                "script": {"type": "text/javascript", "exec": _test_script(op)},
            }
        ],
    }


def _variables(
    spec: dict[str, Any], operations: list[Operation]
) -> list[dict[str, Any]]:
    """Return collection variables: gateway, key, and one per path parameter."""
    variables = [
        {
            "key": "baseUrl",
            "value": DEFAULT_BASE_URL,
            "description": "Gateway base URL (make api-up publishes it on port 8000)",
        },
        {
            "key": "apiKey",
            "value": "",
            "description": "Plaintext API key from API_KEY or one hashed in API_KEYS",
        },
    ]
    seen = {"baseUrl", "apiKey"}
    for op in operations:
        for param in _parameters(op, "path"):
            if param["name"] in seen:
                continue
            seen.add(param["name"])
            variables.append(
                {
                    "key": param["name"],
                    "value": as_text(example_of(param.get("schema", {}))[1]),
                    "description": f"Path parameter, first used by {op.path}",
                }
            )
    return variables


def build_collection(spec: dict[str, Any]) -> dict[str, Any]:
    """Build a Postman v2.1 collection from an OpenAPI 3 spec.

    Args:
        spec: Parsed OpenAPI document.

    Returns:
        The collection as a JSON-serialisable dict.
    """
    operations = list(iter_operations(spec))
    tag_order = [tag["name"] for tag in spec.get("tags", [])]
    tag_order += sorted({op.tag for op in operations} - set(tag_order))
    summaries = [op.spec.get("summary") or op.path for op in operations]
    folders = []
    for tag in tag_order:
        items = [
            _item(spec, op, f"{name} {op.path}" if summaries.count(name) > 1 else name)
            for op, name in zip(operations, summaries, strict=True)
            if op.tag == tag
        ]
        if items:
            folders.append({"name": tag, "item": items})
    collection: dict[str, Any] = {
        "info": {
            "name": spec["info"]["title"],
            "description": spec["info"].get("description", ""),
            "version": spec["info"]["version"],
            "schema": POSTMAN_SCHEMA,
        },
        "item": folders,
        "variable": _variables(spec, operations),
    }
    auth = _api_key_auth(spec)
    if auth is not None:
        collection["auth"] = auth
    return collection


def main(argv: list[str] | None = None) -> int:
    """Write the collection built from ``--spec`` to ``--output``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, default=OPENAPI_PATH)
    parser.add_argument("--output", type=Path, default=COLLECTION_PATH)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    args.output.write_text(render_json(build_collection(spec)), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
