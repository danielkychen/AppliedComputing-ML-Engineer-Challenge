"""Fixtures for the H3 load-test smoke runs: tiny bundles, Redis and a live API.

The API runs as a real Uvicorn subprocess, because Locust (also a
subprocess) needs an HTTP server to call. It serves the tiny ONNX bundles
from ``tests/api/bundle_fixtures.py`` with the shared SQLite catalog
(``catalog_db`` in ``tests/conftest.py``), so no trained models are needed.
Redis is fakeredis's TCP server, so the result cache and rate limiter run
over the real Redis protocol.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import fakeredis
import pytest
import requests

from models.db.settings import ENV_DATABASE_ENABLED, ENV_LOAD_DOTENV
from tests.api.bundle_fixtures import register_catalog_for_bundle, write_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_API_KEY = "load-smoke-key"
# High enough that a smoke run never sees 429s, whatever the key's tier.
SMOKE_RATE_LIMIT_TIERS = "free:1000000,pro:1000000,internal:1000000"
_STARTUP_TIMEOUT_S = 90.0
# Each endpoint and model gets this many requests per phase.
SMOKE_SEQUENCE_ROUNDS = 2


def free_port() -> int:
    """Return a TCP port that is free on 127.0.0.1 right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(autouse=True)
def _no_developer_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep these tests off the repo ``.env`` (a real ``API_KEY``, Postgres)."""
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")


@pytest.fixture
def tiny_serving_bundles(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """One tiny classifier and one tiny detector, registered in the catalog."""
    models_dir = tmp_path / "serving" / "models"
    for name, task, model_type, labels in (
        ("tiny_classifier", "classification", "classification", ["cat", "dog"]),
        ("tiny_yolo", "object_detection", "object_detection", ["cone", "sign"]),
    ):
        model_id = register_catalog_for_bundle(
            name=name, model_type=model_type, weights=tmp_path / f"{name}.pt"
        )
        write_bundle(
            models_dir,
            name=name,
            version="1",
            task=task,
            class_labels=labels,
            image_size=32,
            model_id=model_id,
        )
    monkeypatch.setenv("SERVING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SERVING_INTRA_OP_NUM_THREADS", "1")
    return models_dir


@pytest.fixture
def tcp_redis_url() -> Iterator[str]:
    """Serve fakeredis over TCP on a free port and yield its URL."""
    server = fakeredis.TcpFakeServer(("127.0.0.1", 0))
    server.daemon_threads = True
    server.block_on_close = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"redis://{host}:{port}/0"
    finally:
        server.shutdown()
        server.server_close()


@dataclass(frozen=True)
class SmokeApi:
    """A running API for smoke tests.

    Attributes:
        url: Base URL.
        api_key: Plaintext key the API accepts.
    """

    url: str
    api_key: str


@pytest.fixture
def smoke_env(
    tiny_serving_bundles: Path,
    tcp_redis_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, str]:
    """Environment for an API process serving the tiny bundles with a cache."""
    monkeypatch.setenv("API_KEY", SMOKE_API_KEY)
    monkeypatch.setenv("LOAD_API_KEY", SMOKE_API_KEY)
    monkeypatch.setenv("RATE_LIMIT_TIERS", SMOKE_RATE_LIMIT_TIERS)
    monkeypatch.setenv("REDIS_URL", tcp_redis_url)
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    # Fixed request order over every model, ending the run when done, so
    # coverage and cache hits do not depend on random task picks.
    monkeypatch.setenv("LOAD_SEQUENTIAL", "1")
    monkeypatch.setenv("LOAD_SEQUENCE_ROUNDS", str(SMOKE_SEQUENCE_ROUNDS))
    return dict(os.environ)


def wait_for_health(url: str, process: subprocess.Popen[bytes] | None = None) -> None:
    """Poll ``/health`` until it answers 200, or fail the test.

    Args:
        url: API base URL.
        process: The server process; failing fast if it exits.
    """
    deadline = time.monotonic() + _STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            pytest.fail(f"API process exited with code {process.returncode}")
        try:
            if requests.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    pytest.fail(f"API at {url} did not become healthy in {_STARTUP_TIMEOUT_S}s")


@pytest.fixture
def smoke_api(smoke_env: dict[str, str], tmp_path: Path) -> Iterator[SmokeApi]:
    """Start ``api.main:app`` under Uvicorn in a subprocess and yield its URL."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path / "uvicorn.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=REPO_ROOT,
            env=smoke_env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_health(url, process)
            yield SmokeApi(url=url, api_key=SMOKE_API_KEY)
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
