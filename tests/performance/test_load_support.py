"""Tests for the Locust helpers in ``tests/performance/load_support.py``."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from PIL import Image
from prometheus_client import CollectorRegistry, Counter, generate_latest

from tests.performance import load_support
from tests.performance.load_support import (
    ImageSource,
    base_image_bytes,
    cache_counts,
    cache_delta,
    load_config,
    models_by_task,
    request_name,
    sequential_plan,
    unique_image_bytes,
)


def _pixels(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def test_base_image_is_deterministic_jpeg_of_requested_size() -> None:
    data = base_image_bytes(64)

    assert data == base_image_bytes(64)
    image = Image.open(io.BytesIO(data))
    assert image.format == "JPEG"
    assert image.size == (64, 64)


def test_unique_images_differ_in_bytes_but_not_pixels() -> None:
    base = base_image_bytes(48)
    first = unique_image_bytes(base)
    second = unique_image_bytes(base)

    digests = {hashlib.sha256(item).hexdigest() for item in (base, first, second)}
    assert len(digests) == 3
    np.testing.assert_array_equal(_pixels(first), _pixels(base))
    assert b"load-test-token" in unique_image_bytes(base, "load-test-token")
    with pytest.raises(ValueError):
        unique_image_bytes(b"\x89PNG not a jpeg")


def test_image_source_repeats_or_varies_by_mode() -> None:
    repeat = ImageSource("repeat", side=32)
    unique = ImageSource("unique", side=32)

    assert repeat.next() == repeat.next() == repeat.base
    assert unique.next() != unique.next()


def _metrics_text(hits: int, misses: int, model_hits: int = 0) -> str:
    registry = CollectorRegistry()
    counter = Counter(
        "cache_requests_total",
        "Cache lookups by cache and outcome.",
        labelnames=("cache", "result"),
        registry=registry,
    )
    counter.labels(cache="result", result="hit").inc(hits)
    counter.labels(cache="result", result="miss").inc(misses)
    counter.labels(cache="models", result="hit").inc(model_hits)
    return generate_latest(registry).decode()


def test_cache_counts_reads_result_cache_only() -> None:
    text = _metrics_text(hits=7, misses=3, model_hits=50)

    assert cache_counts(text) == {"hit": 7.0, "miss": 3.0}
    assert cache_counts(text, cache="models") == {"hit": 50.0, "miss": 0.0}
    assert cache_counts("# nothing here\n") == {"hit": 0.0, "miss": 0.0}


def test_cache_delta_computes_hit_rate_between_scrapes() -> None:
    before = {"hit": 10.0, "miss": 5.0}
    after = {"hit": 40.0, "miss": 15.0}

    assert cache_delta(before, after) == {"hit": 30.0, "miss": 10.0, "hit_rate": 0.75}
    assert cache_delta(before, before)["hit_rate"] == 0.0
    assert cache_delta(None, after) is None


def test_models_by_task_groups_listed_models() -> None:
    body = {
        "models": [
            {"name": "resnet50", "task": "classification"},
            {"name": "yolov8n", "task": "object_detection"},
            {"name": "efficientnet_b0", "task": "classification"},
            {"name": "effnet_similarity", "task": "similarity"},
            {"name": "odd", "task": "segmentation"},
        ],
        "cached": False,
    }

    assert models_by_task(body) == {
        "classification": ("efficientnet_b0", "resnet50"),
        "object_detection": ("yolov8n",),
        "similarity": ("effnet_similarity",),
    }
    assert models_by_task({}) == {
        "classification": (),
        "object_detection": (),
        "similarity": (),
    }


def test_load_config_reads_environment() -> None:
    config = load_config(
        {
            "LOAD_TARGET_URL": "http://gateway:8080/",
            "LOAD_API_KEY": "secret-key",
            "LOAD_IMAGE_MODE": "UNIQUE",
            "LOAD_IMAGE_SIDE": "96",
            "LOAD_CLASSIFY_MODELS": "efficientnet_b0, resnet50 ,",
            "LOAD_DETECT_MODELS": "yolov8n",
            "LOAD_SIMILAR_MODELS": "effnet_similarity",
            "LOAD_BATCH_SIZE": "8",
            "LOAD_WAIT_SECONDS": "0.5",
            "LOAD_CACHE_SUMMARY": "/tmp/cache.json",
        }
    )

    assert config.target_url == "http://gateway:8080"
    assert config.headers == {"X-API-Key": "secret-key"}
    assert config.image_mode == "unique"
    assert config.image_side == 96
    assert config.classify_models == ("efficientnet_b0", "resnet50")
    assert config.detect_models == ("yolov8n",)
    assert config.similar_models == ("effnet_similarity",)
    assert config.batch_size == 8
    assert config.wait_seconds == 0.5
    assert config.cache_summary_path == "/tmp/cache.json"


def test_load_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY", raising=False)

    config = load_config({})

    assert config.target_url == "http://localhost:8000"
    assert config.api_key is None
    assert config.headers == {}
    assert config.image_mode == "repeat"
    assert config.classify_models == ()
    assert config.detect_models == ()
    assert config.batch_size == load_support.DEFAULT_BATCH_SIZE


@pytest.mark.parametrize(
    "env",
    [
        {"LOAD_IMAGE_MODE": "warm"},
        {"LOAD_IMAGE_SIDE": "0"},
        {"LOAD_BATCH_SIZE": "many"},
        {"LOAD_WAIT_SECONDS": "-1"},
        {"LOAD_WAIT_SECONDS": "soon"},
    ],
)
def test_load_config_rejects_bad_values(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        load_config(env)


def test_api_key_falls_back_to_api_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "server-legacy-key")

    assert load_support.resolve_api_key({}) == "server-legacy-key"
    assert load_support.resolve_api_key({"LOAD_API_KEY": "explicit"}) == "explicit"


def test_api_key_fallback_tolerates_server_only_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "server-legacy-key")
    monkeypatch.setenv("API_KEYS_FILE", "/run/secrets/only-in-container")

    assert load_support.resolve_api_key({}) is None


def test_sequential_plan_cycles_every_endpoint_and_model() -> None:
    plan = sequential_plan(("clf_a", "clf_b"), ("det",), rounds=2)

    one_round = [
        ("/api/v1/classify", "clf_a"),
        ("/api/v1/classify", "clf_b"),
        ("/api/v1/detect", "det"),
        ("/api/v1/batch", "clf_a"),
        ("/api/v1/batch", "clf_b"),
    ]
    assert plan == one_round * 2
    assert sequential_plan((), (), rounds=1) == [
        ("/api/v1/classify", None),
        ("/api/v1/detect", None),
        ("/api/v1/batch", None),
    ]
    assert sequential_plan(("clf",), ("det",), rounds=1, similarity=("idx",)) == [
        ("/api/v1/classify", "clf"),
        ("/api/v1/detect", "det"),
        ("/api/v1/similar", "idx"),
        ("/api/v1/batch", "clf"),
    ]


def test_request_name_adds_model() -> None:
    assert request_name("/api/v1/detect", "yolov8n") == "/api/v1/detect [yolov8n]"
    assert request_name("/api/v1/detect", None) == "/api/v1/detect"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, False), ("", False), ("0", False), ("1", True), ("TRUE", True)],
)
def test_load_config_sequential_flag(raw: str | None, expected: bool) -> None:
    env = {} if raw is None else {"LOAD_SEQUENTIAL": raw}

    config = load_config({**env, "LOAD_API_KEY": "k"})

    assert config.sequential is expected
    assert config.sequence_rounds == load_support.DEFAULT_SEQUENCE_ROUNDS


def test_load_config_sequence_rounds_and_bad_flag() -> None:
    config = load_config({"LOAD_SEQUENCE_ROUNDS": "3", "LOAD_API_KEY": "k"})

    assert config.sequence_rounds == 3
    with pytest.raises(ValueError):
        load_config({"LOAD_SEQUENTIAL": "maybe", "LOAD_API_KEY": "k"})
    with pytest.raises(ValueError):
        load_config({"LOAD_SEQUENCE_ROUNDS": "0", "LOAD_API_KEY": "k"})
