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
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import fakeredis
import pytest

from models.db.settings import ENV_DATABASE_ENABLED, ENV_LOAD_DOTENV
from tests.api.bundle_fixtures import write_registered_bundles, write_similarity_bundle
from tests.conftest import free_port, wait_for_health

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_API_KEY = "load-smoke-key"
# High enough that a smoke run never sees 429s, whatever the key's tier.
SMOKE_RATE_LIMIT_TIERS = "free:1000000,pro:1000000,internal:1000000"
# Each endpoint and model gets this many requests per phase.
SMOKE_SEQUENCE_ROUNDS = 2


@pytest.fixture(autouse=True)
def _no_developer_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep these tests off the repo ``.env`` (a real ``API_KEY``, Postgres)."""
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")


@pytest.fixture
def tiny_serving_bundles(
    tmp_path: Path, catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A tiny classifier and detector in the catalog, and a tiny similarity index."""
    models_dir = tmp_path / "serving" / "models"
    write_registered_bundles(models_dir, weights_dir=tmp_path)
    write_similarity_bundle(models_dir)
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
