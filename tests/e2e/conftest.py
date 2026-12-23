"""Fixtures that run the end-to-end tests through the I4 Compose stack (H4).

One stack serves the whole session: ``docker-compose.yml`` with the
``monitoring`` profile (gateway, ml-api, worker, Redis, Postgres, Prometheus
and Grafana), built from the working tree. The tests call it only as a client
would, through the gateway, plus Grafana for the Prometheus check.

Isolation from a developer's stack matters: Part 1 training may be using the
default project's Postgres on port 5432 and its ``pgdata`` volume. So the
stack runs under its own project name (``E2E_COMPOSE_PROJECT``, default
``ml-e2e``) on free host ports, with an env file of its own instead of the
repo ``.env``. Leftovers of an interrupted run are removed first, and
``down --volumes`` runs at the end even when setup or a test fails.

The catalog rows and tiny bundles come from ``tests/api/bundle_fixtures.py``:
Postgres starts first, the host process registers the rows in it, and then
the rest of the stack starts with the bundle directory mounted read-only.

The whole module skips when Docker is not available (and fails instead when
``TESTS_REQUIRE_SERVICES`` is set, as in CI).
"""

from __future__ import annotations

import os
import subprocess
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
import requests

from api.middleware.auth import hash_api_key
from models.db.session import init_db, reset_engine
from models.db.settings import (
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    load_database_settings,
)
from tests.api.bundle_fixtures import write_registered_bundles, write_similarity_bundle
from tests.conftest import free_port, skip_or_fail, wait_for_health
from tests.e2e.compose import ComposeProject, docker_unavailable_reason

ENV_E2E_PROJECT = "E2E_COMPOSE_PROJECT"
DEFAULT_E2E_PROJECT = "ml-e2e"
# The tier whose low limit the 429 test passes; the other key never sees one.
LIMITED_TIER = "free"
UNLIMITED_TIER = "pro"
LIMITED_TIER_LIMIT = 5
BATCH_INLINE_MAX_IMAGES = 2
GRAFANA_USER = "admin"
REQUEST_TIMEOUT_S = 30.0

_POSTGRES_USER = "mlops"
_POSTGRES_DB = "mlops"
# A first build of the three images takes several minutes on a laptop.
_BUILD_AND_START_TIMEOUT_S = 1800.0
_POSTGRES_START_TIMEOUT_S = 300.0
# nginx re-resolves ml-api every 10 s, so the gateway can answer 502 for a
# few seconds after ml-api (re)starts; wait on health instead of sleeping.
_GATEWAY_HEALTH_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class E2EStack:
    """The running stack, as the tests reach it from the host.

    Attributes:
        project: The Compose project, for logs in failure messages.
        gateway_url: Base URL of the public gateway.
        grafana_url: Base URL of Grafana (loopback only).
        grafana_password: Grafana admin password for this run.
        api_keys: Plaintext API keys by tier.
        model_ids: Catalog model ids of the tiny bundles, by bundle name.
    """

    project: ComposeProject
    gateway_url: str
    grafana_url: str
    grafana_password: str
    api_keys: Mapping[str, str]
    model_ids: Mapping[str, str]

    def client(self, tier: str | None = UNLIMITED_TIER) -> requests.Session:
        """Return an HTTP session that sends the API key of ``tier``.

        Args:
            tier: Key tier, or ``None`` for a session without a key.

        Returns:
            A new ``requests`` session; close it when done.
        """
        session = requests.Session()
        if tier is not None:
            session.headers["X-API-Key"] = self.api_keys[tier]
        return session

    def url(self, path: str) -> str:
        """Return the gateway URL of ``path``.

        Args:
            path: Absolute request path, such as ``/api/v1/classify``.

        Returns:
            Full URL.
        """
        return f"{self.gateway_url}{path}"


def _stack_env(
    *, models_dir: Path, api_keys: Mapping[str, str], secret: str
) -> dict[str, str]:
    """Return every variable the run sets for ``docker-compose.yml``.

    Settings that a developer's environment could set, and that would change
    what the tests exercise, are pinned here, some to blank (the file's
    default).

    Args:
        models_dir: Host directory of the tiny bundles.
        api_keys: Plaintext API keys by tier.
        secret: Random value for this run's passwords.

    Returns:
        Variable names and values.
    """
    return {
        # Free host ports, so the developer's stack can keep its own.
        "GATEWAY_PORT": str(free_port()),
        "POSTGRES_PORT": str(free_port()),
        "GRAFANA_PORT": str(free_port()),
        "POSTGRES_USER": _POSTGRES_USER,
        "POSTGRES_PASSWORD": secret,
        "POSTGRES_DB": _POSTGRES_DB,
        "DATABASE_ENABLED": "true",
        "SERVING_MODELS_HOST_DIR": str(models_dir),
        "SERVING_FORMAT_OVERRIDES": "",
        "SERVING_VERSION_PINS": "",
        "API_KEY": "",
        "API_KEY_DEFAULT_TIER": "",
        "API_KEYS": ",".join(
            f"{hash_api_key(key)}:{tier}" for tier, key in api_keys.items()
        ),
        "RATE_LIMIT_WINDOW_SECONDS": "60",
        "RATE_LIMIT_TIERS": (
            f"{LIMITED_TIER}:{LIMITED_TIER_LIMIT},"
            f"{UNLIMITED_TIER}:100000,internal:100000"
        ),
        "BATCH_INLINE_MAX_IMAGES": str(BATCH_INLINE_MAX_IMAGES),
        "STACK_REDIS_URL": "",
        "STACK_CELERY_BROKER_URL": "",
        "STACK_CELERY_RESULT_BACKEND": "",
        "GRAFANA_ADMIN_USER": GRAFANA_USER,
        "GRAFANA_ADMIN_PASSWORD": secret,
    }


def _make_readable(root: Path) -> None:
    """Let the containers' non-root user read the bundle tree under ``root``.

    Args:
        root: Directory mounted into ml-api and the worker.
    """
    for path in (root, *root.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)


def _register_bundles(
    project: ComposeProject, *, models_dir: Path, weights_dir: Path
) -> dict[str, str]:
    """Migrate the stack's Postgres and register the tiny bundles in it.

    The tiny similarity index (G14) is written next to them; it has no
    catalog row.

    Args:
        project: The Compose project; its Postgres must be healthy.
        models_dir: Host directory for the bundles.
        weights_dir: Host directory for the placeholder weights.

    Returns:
        Catalog model ids by bundle name.
    """
    env = project.env
    catalog_url = (
        f"postgresql+psycopg://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@127.0.0.1:{env['POSTGRES_PORT']}/{env['POSTGRES_DB']}"
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
        monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
        monkeypatch.setenv(ENV_DATABASE_URL, catalog_url)
        reset_engine()
        try:
            init_db(load_database_settings())
            model_ids = write_registered_bundles(models_dir, weights_dir=weights_dir)
        finally:
            reset_engine()
    write_similarity_bundle(models_dir)
    _make_readable(models_dir)
    return model_ids


def _failure_report(project: ComposeProject, exc: Exception) -> str:
    """Describe a failed Compose command with the stack's recent logs.

    Args:
        project: The Compose project.
        exc: The error raised by the command.

    Returns:
        Text for ``pytest.fail``.
    """
    output = ""
    if isinstance(exc, subprocess.CalledProcessError):
        output = f"{exc.stdout or ''}{exc.stderr or ''}"[-4000:]
    return f"{exc}\n{output}\n--- compose logs ---\n{project.logs()}"


@pytest.fixture(scope="session")
def e2e_stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[E2EStack]:
    """Build and start the Compose stack with tiny bundles; remove it after.

    Args:
        tmp_path_factory: Session temp directories for the bundles and the
            env file.

    Yields:
        The healthy stack.
    """
    reason = docker_unavailable_reason()
    if reason is not None:
        skip_or_fail(f"Docker is not available: {reason}")

    workdir = tmp_path_factory.mktemp("e2e")
    models_dir = workdir / "serving" / "models"
    models_dir.mkdir(parents=True)
    secret = uuid.uuid4().hex
    api_keys = {
        tier: f"e2e-{tier}-{uuid.uuid4().hex}"
        for tier in (LIMITED_TIER, UNLIMITED_TIER)
    }
    project = ComposeProject.create(
        os.environ.get(ENV_E2E_PROJECT, "").strip() or DEFAULT_E2E_PROJECT,
        _stack_env(models_dir=models_dir, api_keys=api_keys, secret=secret),
        workdir=workdir,
        profiles=("monitoring",),
    )
    env = project.env
    gateway_url = f"http://127.0.0.1:{env['GATEWAY_PORT']}"

    # A run killed before its teardown leaves this project behind.
    project.down()
    try:
        try:
            project.up("postgres", timeout_s=_POSTGRES_START_TIMEOUT_S)
            model_ids = _register_bundles(
                project, models_dir=models_dir, weights_dir=workdir
            )
            project.up(build=True, timeout_s=_BUILD_AND_START_TIMEOUT_S)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            pytest.fail(f"Compose stack did not start: {_failure_report(project, exc)}")
        wait_for_health(gateway_url, timeout_s=_GATEWAY_HEALTH_TIMEOUT_S)
        yield E2EStack(
            project=project,
            gateway_url=gateway_url,
            grafana_url=f"http://127.0.0.1:{env['GRAFANA_PORT']}",
            grafana_password=secret,
            api_keys=api_keys,
            model_ids=model_ids,
        )
    finally:
        project.down()
