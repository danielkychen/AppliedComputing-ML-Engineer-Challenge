"""Locust load test for ``/api/v1/classify``, ``/api/v1/detect`` and ``/batch``.

Run it through ``make load-test`` (``scripts/run_load_test.py``), which runs
Locust headless once per image mode and writes CSV and HTML results under
``benchmarks/load/``. Settings come from ``LOAD_*`` environment variables;
see :mod:`tests.performance.load_support`.

Each simulated user loops over three weighted tasks: classify (6), detect (3)
and an inline batch of ``LOAD_BATCH_SIZE`` classify images (1). Requests are
named by endpoint and model, so the Locust tables show latency per model.

The cache effect is measured two ways and written to ``LOAD_CACHE_SUMMARY``
when the run stops:

* client side, by counting results whose ``cached`` field (G10) is true
  (batch items count one each);
* server side, from the ``cache_requests_total`` counter scraped from
  ``/api/v1/metrics`` at start and stop.
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from locust import HttpUser, constant, events, task

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    # ``locust -f`` puts only this file's folder on sys.path.
    sys.path.insert(0, str(REPO_ROOT))

from tests.performance.load_support import (  # noqa: E402
    METRICS_PATH,
    MODELS_PATH,
    ImageSource,
    LoadConfig,
    cache_counts,
    cache_delta,
    load_config,
    models_by_task,
)

CONFIG: LoadConfig = load_config()
IMAGES = ImageSource(CONFIG.image_mode, CONFIG.image_side)
_logger = logging.getLogger("load_test")

# Client-side counts of results (one per image) by request name, and of
# those whose ``cached`` field is true.
_CACHED: Counter[str] = Counter()
_ANSWERED: Counter[str] = Counter()
_METRICS_AT_START: dict[str, float] | None = None
# Models each task rotates through; filled from GET /api/v1/models when the
# LOAD_*_MODELS settings are blank. ``(None,)`` lets the API pick.
_MODELS: dict[str, tuple[str | None, ...]] = {
    "classification": CONFIG.classify_models,
    "object_detection": CONFIG.detect_models,
}


def _discover_models(base_url: str) -> None:
    """Fill blank model lists from ``GET /api/v1/models``."""
    import requests

    try:
        response = requests.get(f"{base_url}{MODELS_PATH}", timeout=10)
        response.raise_for_status()
        listed = models_by_task(response.json())
    except (requests.RequestException, ValueError) as exc:
        _logger.warning("could not list models from %s: %s", MODELS_PATH, exc)
        listed = {}
    for kind, configured in _MODELS.items():
        if not configured:
            _MODELS[kind] = listed.get(kind) or (None,)
    _logger.info("load-test models: %s", _MODELS)


def _scrape_cache_counts(base_url: str) -> dict[str, float] | None:
    """Return ``cache_requests_total`` result counts, or ``None`` on failure."""
    import requests

    try:
        response = requests.get(f"{base_url}{METRICS_PATH}", timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        _logger.warning("could not scrape %s: %s", METRICS_PATH, exc)
        return None
    return cache_counts(response.text)


@events.test_start.add_listener
def _on_test_start(environment: Any, **_kwargs: Any) -> None:
    """Pick the models and record the server's cache counters."""
    global _METRICS_AT_START
    base_url = (environment.host or CONFIG.target_url).rstrip("/")
    _discover_models(base_url)
    _METRICS_AT_START = _scrape_cache_counts(base_url)
    if not CONFIG.api_key:
        _logger.warning("no LOAD_API_KEY or API_KEY set; requests will get 401")


@events.test_stop.add_listener
def _on_test_stop(environment: Any, **_kwargs: Any) -> None:
    """Write the client- and server-side cache summary."""
    base_url = (environment.host or CONFIG.target_url).rstrip("/")
    endpoints = sorted(_ANSWERED)
    summary = {
        "image_mode": CONFIG.image_mode,
        "client": {
            name: {
                "results": _ANSWERED[name],
                "cached": _CACHED[name],
                "cached_rate": _CACHED[name] / max(_ANSWERED[name], 1),
            }
            for name in endpoints
        },
        "server": cache_delta(_METRICS_AT_START, _scrape_cache_counts(base_url)),
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    if CONFIG.cache_summary_path:
        path = Path(CONFIG.cache_summary_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    _logger.info("cache summary: %s", text)


class ApiUser(HttpUser):
    """Simulated client calling classify, detect and batch in a closed loop."""

    host = CONFIG.target_url
    wait_time = constant(CONFIG.wait_seconds)

    def on_start(self) -> None:
        """Give each user its own rotation through the models of each task."""
        self._classify_models = itertools.cycle(_MODELS["classification"] or (None,))
        self._detect_models = itertools.cycle(_MODELS["object_detection"] or (None,))

    def _post(
        self,
        path: str,
        *,
        name: str,
        files: list[tuple[str, tuple[str, bytes, str]]],
        data: dict[str, str],
    ) -> None:
        """POST a multipart request and check the response shape."""
        with self.client.post(
            path,
            name=name,
            files=files,
            data=data,
            headers=CONFIG.headers,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")
                return
            try:
                body = response.json()
            except ValueError:
                response.failure("response is not JSON")
                return
            if path.endswith("/batch"):
                if body.get("status") != "completed" or body.get("failed"):
                    response.failure(f"batch not completed: {body.get('status')}")
                    return
                results = [item.get("result") or {} for item in body["items"]]
            elif "cached" not in body:
                response.failure("response has no 'cached' field")
                return
            else:
                results = [body]
            _ANSWERED[name] += len(results)
            _CACHED[name] += sum(1 for result in results if result.get("cached"))
            response.success()

    @staticmethod
    def _image_part(field: str = "file") -> tuple[str, tuple[str, bytes, str]]:
        """Return one multipart image part."""
        return field, ("load.jpg", IMAGES.next(), "image/jpeg")

    @task(6)
    def classify(self) -> None:
        """POST one image to ``/api/v1/classify``."""
        model = next(self._classify_models)
        data = {"model": model} if model else {}
        name = f"/api/v1/classify [{model}]" if model else "/api/v1/classify"
        self._post("/api/v1/classify", name=name, files=[self._image_part()], data=data)

    @task(3)
    def detect(self) -> None:
        """POST one image to ``/api/v1/detect``."""
        model = next(self._detect_models)
        data = {"model": model} if model else {}
        name = f"/api/v1/detect [{model}]" if model else "/api/v1/detect"
        self._post("/api/v1/detect", name=name, files=[self._image_part()], data=data)

    @task(1)
    def batch(self) -> None:
        """POST an inline batch of classify images to ``/api/v1/batch``."""
        model = next(self._classify_models)
        data = {"task": "classify"}
        if model:
            data["model"] = model
        name = f"/api/v1/batch [{model}]" if model else "/api/v1/batch"
        files = [self._image_part("files") for _ in range(CONFIG.batch_size)]
        self._post("/api/v1/batch", name=name, files=files, data=data)
