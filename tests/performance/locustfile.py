"""Locust load test for classify, detect, similar and batch requests.

Run it through ``make load-test`` (``scripts/run_load_test.py``), which runs
Locust headless once per image mode and writes CSV and HTML results under
``benchmarks/load/``. Settings come from ``LOAD_*`` environment variables;
see :mod:`tests.performance.load_support`.

Each simulated user loops over four weighted tasks: classify (6), detect (3),
similar (2; skipped when no similarity index is loaded) and an inline batch of
``LOAD_BATCH_SIZE`` classify images (1). Requests are named by endpoint and
model, so the Locust tables show latency per model.
For smoke tests, ``LOAD_SEQUENTIAL=1`` swaps in a user that sends a fixed
sequence over every model and then ends the run.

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

import gevent
from locust import HttpUser, constant, events, task
from locust.exception import StopUser

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    # ``locust -f`` puts only this file's folder on sys.path.
    sys.path.insert(0, str(REPO_ROOT))

from tests.performance.load_support import (  # noqa: E402
    BATCH_PATH,
    CLASSIFY_PATH,
    DETECT_PATH,
    METRICS_PATH,
    MODELS_PATH,
    SIMILAR_PATH,
    ImageSource,
    LoadConfig,
    cache_counts,
    cache_delta,
    load_config,
    models_by_task,
    request_name,
    sequential_plan,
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
# LOAD_*_MODELS settings are blank. ``(None,)`` lets the API pick; an empty
# similarity list means no index is loaded, so ``/similar`` is not called.
_MODELS: dict[str, tuple[str | None, ...]] = {
    "classification": CONFIG.classify_models,
    "object_detection": CONFIG.detect_models,
    "similarity": CONFIG.similar_models,
}
_OPTIONAL_KINDS = frozenset({"similarity"})


def _discover_models(base_url: str) -> bool:
    """Fill blank model lists from ``GET /api/v1/models``.

    Returns:
        ``False`` when a list was blank and the API could not be asked, so
        the run would cover only the default model instead of every model.
    """
    import requests

    blank = [kind for kind, configured in _MODELS.items() if not configured]
    if not blank:
        return True
    try:
        response = requests.get(f"{base_url}{MODELS_PATH}", timeout=10)
        response.raise_for_status()
        listed = models_by_task(response.json())
    except (requests.RequestException, ValueError) as exc:
        _logger.error(
            "could not list models from %s (%s); set LOAD_CLASSIFY_MODELS, "
            "LOAD_DETECT_MODELS and LOAD_SIMILAR_MODELS to run without discovery",
            MODELS_PATH,
            exc,
        )
        return False
    for kind in blank:
        _MODELS[kind] = listed.get(kind) or (() if kind in _OPTIONAL_KINDS else (None,))
    _logger.info("load-test models: %s", _MODELS)
    return True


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
    if not _discover_models(base_url):
        # 2, not 1: run_load_test reads 1 as "ran, some requests failed".
        environment.process_exit_code = 2
        # quit() from a listener would stop the run before it starts cleanly;
        # run it in its own greenlet.
        gevent.spawn(environment.runner.quit)
        return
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


class _ApiClient(HttpUser):
    """Shared request code for both user classes (never spawned itself)."""

    abstract = True
    host = CONFIG.target_url
    wait_time = constant(CONFIG.wait_seconds)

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
            if path == BATCH_PATH:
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

    def send(self, path: str, model: str | None) -> None:
        """POST one request for ``path`` (classify, detect, similar or batch)."""
        data = {"model": model} if model else {}
        if path == BATCH_PATH:
            data["task"] = "classify"
            files = [self._image_part("files") for _ in range(CONFIG.batch_size)]
        else:
            files = [self._image_part()]
        self._post(path, name=request_name(path, model), files=files, data=data)


class ApiUser(_ApiClient):
    """Simulated client calling classify, detect, similar and batch in a loop.

    Tasks are weighted 6:3:2:1 and picked at random; each task rotates through
    the models for its endpoint. Disabled when ``LOAD_SEQUENTIAL`` is set.
    """

    abstract = CONFIG.sequential

    def on_start(self) -> None:
        """Give each user its own rotation through the models of each task."""
        self._classify_models = itertools.cycle(_MODELS["classification"] or (None,))
        self._detect_models = itertools.cycle(_MODELS["object_detection"] or (None,))
        similar = _MODELS["similarity"]
        self._similar_models = itertools.cycle(similar) if similar else None

    @task(6)
    def classify(self) -> None:
        """POST one image to ``/api/v1/classify``."""
        self.send(CLASSIFY_PATH, next(self._classify_models))

    @task(3)
    def detect(self) -> None:
        """POST one image to ``/api/v1/detect``."""
        self.send(DETECT_PATH, next(self._detect_models))

    @task(2)
    def similar(self) -> None:
        """POST one image to ``/api/v1/similar`` when an index is loaded."""
        if self._similar_models is not None:
            self.send(SIMILAR_PATH, next(self._similar_models))

    @task(1)
    def batch(self) -> None:
        """POST an inline batch of classify images to ``/api/v1/batch``."""
        self.send(BATCH_PATH, next(self._classify_models))


class SequentialApiUser(_ApiClient):
    """Test-only user that sends :func:`sequential_plan` once, then stops.

    Enabled by ``LOAD_SEQUENTIAL=1`` (with one user), so a short smoke run
    covers every endpoint and model a known number of times. When the plan
    is done it stops itself and quits the runner, which fires ``test_stop``
    (the cache summary) and writes the stats.
    """

    abstract = not CONFIG.sequential

    def on_start(self) -> None:
        """Build this user's fixed request sequence."""
        self._plan = iter(
            sequential_plan(
                _MODELS["classification"],
                _MODELS["object_detection"],
                CONFIG.sequence_rounds,
                similarity=tuple(m for m in _MODELS["similarity"] if m),
            )
        )

    @task
    def step(self) -> None:
        """Send the next planned request, or end the run when none are left."""
        planned = next(self._plan, None)
        if planned is None:
            # Quit from another greenlet: stopping the runner kills every
            # user greenlet, and calling it from this one would kill the
            # call half-way, before test_stop fires and stats are written.
            gevent.spawn(self.environment.runner.quit)
            raise StopUser()
        self.send(*planned)
