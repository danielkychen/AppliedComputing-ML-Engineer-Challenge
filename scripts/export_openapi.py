"""Write the API's OpenAPI spec to ``docs/api/openapi.json`` (G13).

``make openapi`` runs ``python -m scripts.export_openapi``. The spec comes
from ``app.openapi()``, so it is exactly what ``/openapi.json`` serves.
:func:`render_json` fixes the formatting (two-space indent, UTF-8, trailing
newline), and ``tests/api/test_api_docs.py`` fails when the committed file
differs from a fresh render.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENAPI_PATH = REPO_ROOT / "docs" / "api" / "openapi.json"


def render_json(document: Any) -> str:
    """Serialise a JSON document the way the committed API docs store it."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def openapi_spec() -> dict[str, Any]:
    """Return the OpenAPI spec of the production FastAPI app."""
    from api.main import app

    return app.openapi()


def main(argv: list[str] | None = None) -> int:
    """Write the spec to ``--output`` (default ``docs/api/openapi.json``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OPENAPI_PATH)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_json(openapi_spec()), encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
