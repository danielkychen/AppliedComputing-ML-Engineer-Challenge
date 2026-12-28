"""Helpers for the H3 Locust file, kept free of Locust imports.

Locust patches the standard library with gevent when it is imported, so the
pytest process must not import ``locustfile.py``. Everything the load test
needs that can be checked without Locust lives here: settings read from the
environment, the built-in test images, and parsing of the API's
``cache_requests_total`` metric.

Environment variables (all optional):

* ``LOAD_TARGET_URL``: API base URL (default ``http://localhost:8000``).
* ``LOAD_API_KEY``: plaintext key sent as ``X-API-Key``. When unset, the
  legacy ``API_KEY`` from the API settings (and the repo ``.env``) is used.
* ``LOAD_IMAGE_MODE``: ``repeat`` sends the same image every time (cache
  hits after the first request per model); ``unique`` makes every image's
  bytes unique (always a cache miss).
* ``LOAD_IMAGE_SIDE``: width and height of the generated image in pixels.
* ``LOAD_CLASSIFY_MODELS``: comma-separated serving names for ``/classify``
  and ``/batch``; requests rotate through them. Blank means every
  classifier listed by ``GET /api/v1/models``.
* ``LOAD_DETECT_MODELS``: the same for ``/detect``.
* ``LOAD_SIMILAR_MODELS``: the same for ``/similar`` (G14). Blank means every
  similarity index listed; with none loaded, no ``/similar`` requests are sent.
* ``LOAD_BATCH_SIZE``: images per ``/batch`` request. Keep it at or below
  ``BATCH_INLINE_MAX_IMAGES`` so batches run inline and need no worker.
* ``LOAD_WAIT_SECONDS``: think time between a user's requests.
* ``LOAD_CACHE_SUMMARY``: path of the JSON cache summary written at the end.
* ``LOAD_SEQUENTIAL``: test-only. ``1`` replaces the weighted random tasks
  with a fixed sequence (see :func:`sequential_plan`) that ends the run once
  done, so a short smoke run covers every endpoint and model. Use it with
  one user; real runs keep the weighted mix.
* ``LOAD_SEQUENCE_ROUNDS``: how many times the fixed sequence repeats
  (default 2, so the second request per model can hit the cache).
"""

from __future__ import annotations

import io
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families

from api.middleware.auth import API_KEY_HEADER
from api.settings import load_api_settings

ImageMode = Literal["repeat", "unique"]
IMAGE_MODES: tuple[ImageMode, ...] = ("repeat", "unique")

ENV_TARGET_URL = "LOAD_TARGET_URL"
ENV_LOAD_API_KEY = "LOAD_API_KEY"
ENV_IMAGE_MODE = "LOAD_IMAGE_MODE"
ENV_IMAGE_SIDE = "LOAD_IMAGE_SIDE"
ENV_CLASSIFY_MODELS = "LOAD_CLASSIFY_MODELS"
ENV_DETECT_MODELS = "LOAD_DETECT_MODELS"
ENV_SIMILAR_MODELS = "LOAD_SIMILAR_MODELS"
ENV_BATCH_SIZE = "LOAD_BATCH_SIZE"
ENV_WAIT_SECONDS = "LOAD_WAIT_SECONDS"
ENV_CACHE_SUMMARY = "LOAD_CACHE_SUMMARY"
ENV_SEQUENTIAL = "LOAD_SEQUENTIAL"
ENV_SEQUENCE_ROUNDS = "LOAD_SEQUENCE_ROUNDS"

DEFAULT_TARGET_URL = "http://localhost:8000"
DEFAULT_IMAGE_SIDE = 224
DEFAULT_BATCH_SIZE = 4
DEFAULT_SEQUENCE_ROUNDS = 2
CLASSIFY_PATH = "/api/v1/classify"
DETECT_PATH = "/api/v1/detect"
SIMILAR_PATH = "/api/v1/similar"
BATCH_PATH = "/api/v1/batch"
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})
METRICS_PATH = "/api/v1/metrics"
MODELS_PATH = "/api/v1/models"
CACHE_METRIC = "cache_requests_total"

_JPEG_SOI = b"\xff\xd8"
_JPEG_COM = b"\xff\xfe"


@dataclass(frozen=True)
class LoadConfig:
    """Load-test settings resolved from the environment.

    Attributes:
        target_url: API base URL, without a trailing slash.
        api_key: Plaintext key for the ``X-API-Key`` header, or ``None``.
        image_mode: ``repeat`` or ``unique``.
        image_side: Generated image width and height in pixels.
        classify_models: Serving names ``/classify`` and ``/batch`` rotate
            through; empty means discover them from ``GET /api/v1/models``.
        detect_models: The same for ``/detect``.
        similar_models: The same for ``/similar``.
        batch_size: Images per ``/batch`` request.
        wait_seconds: Think time between a user's requests.
        cache_summary_path: Where the cache summary JSON goes, or ``None``.
        sequential: Run the fixed sequence instead of weighted tasks.
        sequence_rounds: Repeats of the fixed sequence.
    """

    target_url: str
    api_key: str | None
    image_mode: ImageMode
    image_side: int
    classify_models: tuple[str, ...]
    detect_models: tuple[str, ...]
    similar_models: tuple[str, ...]
    batch_size: int
    wait_seconds: float
    cache_summary_path: str | None
    sequential: bool = False
    sequence_rounds: int = DEFAULT_SEQUENCE_ROUNDS

    @property
    def headers(self) -> dict[str, str]:
        """Return request headers carrying the API key, if one is set."""
        return {API_KEY_HEADER: self.api_key} if self.api_key else {}


def _text(env: Mapping[str, str], name: str) -> str | None:
    """Return a stripped env value, or ``None`` when unset or blank."""
    value = (env.get(name) or "").strip()
    return value or None


def _names(env: Mapping[str, str], name: str) -> tuple[str, ...]:
    """Split a comma-separated env value into stripped, non-empty names."""
    raw = _text(env, name) or ""
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    """Parse a positive integer env value, using ``default`` when unset."""
    raw = _text(env, name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _flag(env: Mapping[str, str], name: str) -> bool:
    """Parse a boolean env value; unset or blank is ``False``."""
    raw = (_text(env, name) or "false").lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"{name} must be a boolean (1/0, true/false), got {raw!r}")


def resolve_api_key(env: Mapping[str, str]) -> str | None:
    """Return the load-test key: ``LOAD_API_KEY``, else the API's ``API_KEY``.

    The fallback goes through :func:`api.settings.load_api_settings`,
    so the client reads the key the same way the API does (process env,
    then the repo ``.env``).

    Args:
        env: Environment mapping to read ``LOAD_API_KEY`` from.

    Returns:
        The plaintext key, or ``None`` when no key is configured.
    """
    explicit = _text(env, ENV_LOAD_API_KEY)
    if explicit is not None:
        return explicit
    try:
        return load_api_settings().legacy_api_key
    except (ValueError, FileNotFoundError):
        # A server-side setting the client does not need (for example an
        # API_KEYS_FILE path that only exists in the container) is invalid
        # here; the load test then runs without a key and reports the 401s.
        return None


def load_config(env: Mapping[str, str] | None = None) -> LoadConfig:
    """Read :class:`LoadConfig` from the environment.

    Args:
        env: Mapping to read; defaults to ``os.environ``.

    Returns:
        Resolved settings.

    Raises:
        ValueError: A value is malformed.
    """
    source = os.environ if env is None else env
    mode = (_text(source, ENV_IMAGE_MODE) or "repeat").lower()
    if mode not in IMAGE_MODES:
        raise ValueError(f"{ENV_IMAGE_MODE} must be one of {IMAGE_MODES}, got {mode!r}")
    wait_raw = _text(source, ENV_WAIT_SECONDS) or "0"
    try:
        wait_seconds = float(wait_raw)
    except ValueError as exc:
        raise ValueError(f"{ENV_WAIT_SECONDS} must be a number >= 0") from exc
    if wait_seconds < 0:
        raise ValueError(f"{ENV_WAIT_SECONDS} must be a number >= 0")
    return LoadConfig(
        target_url=(_text(source, ENV_TARGET_URL) or DEFAULT_TARGET_URL).rstrip("/"),
        api_key=resolve_api_key(source),
        image_mode=mode,  # type: ignore[arg-type]  # checked against IMAGE_MODES
        image_side=_positive_int(source, ENV_IMAGE_SIDE, DEFAULT_IMAGE_SIDE),
        classify_models=_names(source, ENV_CLASSIFY_MODELS),
        detect_models=_names(source, ENV_DETECT_MODELS),
        similar_models=_names(source, ENV_SIMILAR_MODELS),
        batch_size=_positive_int(source, ENV_BATCH_SIZE, DEFAULT_BATCH_SIZE),
        wait_seconds=wait_seconds,
        cache_summary_path=_text(source, ENV_CACHE_SUMMARY),
        sequential=_flag(source, ENV_SEQUENTIAL),
        sequence_rounds=_positive_int(
            source, ENV_SEQUENCE_ROUNDS, DEFAULT_SEQUENCE_ROUNDS
        ),
    )


def request_name(path: str, model: str | None) -> str:
    """Return the Locust request name: the path, plus the model if any."""
    return f"{path} [{model}]" if model else path


def sequential_plan(
    classifiers: tuple[str | None, ...],
    detectors: tuple[str | None, ...],
    rounds: int = DEFAULT_SEQUENCE_ROUNDS,
    *,
    similarity: tuple[str, ...] = (),
) -> list[tuple[str, str | None]]:
    """Return the fixed ``(path, model)`` sequence for ``LOAD_SEQUENTIAL``.

    Each round classifies with every classifier, detects with every
    detector, queries every similarity index, then sends one batch per
    classifier. With the same image and ``rounds >= 2``, every classify,
    detect and similar request after the first round should be a cache hit.

    Args:
        classifiers: Classifier names; ``(None,)`` lets the API pick.
        detectors: Detector names; ``(None,)`` lets the API pick.
        rounds: Times the sequence repeats.
        similarity: Similarity index names; empty sends no ``/similar``
            requests, since a stack without an index answers 404.

    Returns:
        Requests in order.
    """
    classifiers = classifiers or (None,)
    detectors = detectors or (None,)
    one_round = (
        [(CLASSIFY_PATH, model) for model in classifiers]
        + [(DETECT_PATH, model) for model in detectors]
        + [(SIMILAR_PATH, model) for model in similarity]
        + [(BATCH_PATH, model) for model in classifiers]
    )
    return one_round * rounds


def base_image_bytes(side: int = DEFAULT_IMAGE_SIDE) -> bytes:
    """Return a deterministic JPEG test image.

    The image is a smooth colour gradient with a fixed noise pattern, so it
    looks like a photo to the preprocessing code but needs no file on disk.

    Args:
        side: Width and height in pixels.

    Returns:
        JPEG bytes.
    """
    ramp = np.linspace(0, 255, side, dtype=np.float32)
    red = np.tile(ramp, (side, 1))
    green = red.T
    blue = np.full((side, side), 128, dtype=np.float32)
    noise = np.random.default_rng(0).normal(0, 12, size=(side, side, 3))
    array = np.clip(np.stack([red, green, blue], axis=-1) + noise, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=90
    )
    return buf.getvalue()


def unique_image_bytes(base: bytes, token: str | None = None) -> bytes:
    """Return ``base`` with a unique JPEG comment segment after the SOI marker.

    The pixels stay identical, so inference costs the same as for ``base``,
    but the bytes (and the API's SHA-256 cache key) differ every call.

    Args:
        base: JPEG bytes from :func:`base_image_bytes`.
        token: Comment text; a random UUID when omitted.

    Returns:
        JPEG bytes with a ``COM`` segment holding ``token``.

    Raises:
        ValueError: ``base`` is not a JPEG.
    """
    if not base.startswith(_JPEG_SOI):
        raise ValueError("unique_image_bytes needs JPEG input")
    payload = (token or uuid.uuid4().hex).encode("ascii")
    segment = _JPEG_COM + (len(payload) + 2).to_bytes(2, "big") + payload
    return _JPEG_SOI + segment + base[len(_JPEG_SOI) :]


class ImageSource:
    """Hand out the load-test image for the configured mode.

    Args:
        mode: ``repeat`` or ``unique``.
        side: Width and height of the generated image.
    """

    def __init__(self, mode: ImageMode, side: int = DEFAULT_IMAGE_SIDE) -> None:
        self.mode = mode
        self.base = base_image_bytes(side)

    def next(self) -> bytes:
        """Return the next image's JPEG bytes."""
        if self.mode == "repeat":
            return self.base
        return unique_image_bytes(self.base)


def models_by_task(body: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
    """Group serving model names by task from a ``GET /api/v1/models`` body.

    Args:
        body: Parsed JSON with a ``models`` list of ``{name, task, ...}``.

    Returns:
        ``{"classification": (...), "object_detection": (...),
        "similarity": (...)}``, sorted.
    """
    grouped: dict[str, list[str]] = {
        "classification": [],
        "object_detection": [],
        "similarity": [],
    }
    models = body.get("models")
    for model in models if isinstance(models, list) else []:
        task = model.get("task") if isinstance(model, dict) else None
        if task in grouped:
            grouped[task].append(str(model["name"]))
    return {task: tuple(sorted(names)) for task, names in grouped.items()}


def cache_counts(metrics_text: str, *, cache: str = "result") -> dict[str, float]:
    """Return ``{"hit": n, "miss": n}`` from ``cache_requests_total``.

    Args:
        metrics_text: Prometheus text from ``GET /api/v1/metrics``.
        cache: ``cache`` label to read (``result`` or ``models``).

    Returns:
        Counter totals by outcome; ``0.0`` for an outcome with no sample.
    """
    counts = {"hit": 0.0, "miss": 0.0}
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name != CACHE_METRIC:
                continue
            if sample.labels.get("cache") != cache:
                continue
            outcome = sample.labels.get("result")
            if outcome in counts:
                counts[outcome] += float(sample.value)
    return counts


def cache_delta(
    before: Mapping[str, float] | None, after: Mapping[str, float] | None
) -> dict[str, float] | None:
    """Return server-side cache hits, misses and hit rate between two scrapes.

    Args:
        before: :func:`cache_counts` at test start, or ``None``.
        after: :func:`cache_counts` at test stop, or ``None``.

    Returns:
        ``{"hit", "miss", "hit_rate"}``, or ``None`` when a scrape failed.
    """
    if before is None or after is None:
        return None
    hit = after.get("hit", 0.0) - before.get("hit", 0.0)
    miss = after.get("miss", 0.0) - before.get("miss", 0.0)
    total = hit + miss
    return {"hit": hit, "miss": miss, "hit_rate": hit / total if total else 0.0}
