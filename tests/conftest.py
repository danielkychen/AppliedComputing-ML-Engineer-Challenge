"""Shared fixtures for unit, integration, end-to-end, and performance tests.

Existing suites under ``tests/models`` and ``tests/api`` keep their own
fixtures. New layers should use the helpers here: SQLite catalog, fakeredis,
a throwaway Postgres database, a real Redis server, free ports, and polling
(``wait_for``, ``wait_for_health``).
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NoReturn

import fakeredis
import pytest
import redis
import requests
import yaml
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from models.db.migrate import upgrade_head_url
from models.db.session import reset_engine
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    load_database_settings,
)

_LAYER_MARKERS = {
    "integration": "integration",
    "e2e": "e2e",
    "performance": "performance",
}
_POSTGRES_CONNECT_TIMEOUT_S = 2
_REDIS_CONNECT_TIMEOUT_S = 2
ENV_REDIS_URL = "REDIS_URL"
# CI sets this in the jobs that start Postgres, Redis or Docker for the tests,
# so a service that is missing fails the job instead of skipping every test.
ENV_REQUIRE_SERVICES = "TESTS_REQUIRE_SERVICES"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_THROWAWAY_DB_PREFIX = "mlops_test_"
_HEALTH_TIMEOUT_S = 90.0
_HEALTH_REQUEST_TIMEOUT_S = 2.0


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Apply layer markers from the folder a test lives in.

    Args:
        config: Pytest config (unused; required by the hook signature).
        items: Collected test items, mutated in place.
    """
    del config
    tests_root = Path(__file__).resolve().parent
    for item in items:
        item_path = Path(str(item.path)).resolve()
        try:
            relative = item_path.relative_to(tests_root)
        except ValueError:
            continue
        if not relative.parts:
            continue
        marker_name = _LAYER_MARKERS.get(relative.parts[0])
        if marker_name is not None:
            item.add_marker(getattr(pytest.mark, marker_name))


def services_required() -> bool:
    """Return whether ``TESTS_REQUIRE_SERVICES`` asks for real services.

    Returns:
        ``True`` when the variable is ``1``, ``true``, ``yes`` or ``on``.
    """
    return os.environ.get(ENV_REQUIRE_SERVICES, "").strip().lower() in _TRUE_VALUES


def skip_or_fail(reason: str) -> NoReturn:
    """Skip because a service is missing, or fail when services are required.

    Machines without Postgres, Redis or Docker skip the tests that need them.
    CI jobs that start those services set ``TESTS_REQUIRE_SERVICES``, so a
    service that did not come up fails the job instead of passing it with
    every test skipped.

    Args:
        reason: Why the service can't be used.

    Raises:
        pytest.fail.Exception: When ``TESTS_REQUIRE_SERVICES`` is set.
        pytest.skip.Exception: Otherwise.
    """
    if services_required():
        pytest.fail(f"{reason} ({ENV_REQUIRE_SERVICES} is set)", pytrace=False)
    pytest.skip(reason)


def free_port() -> int:
    """Return a TCP port that is free on 127.0.0.1 right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for(
    predicate: Callable[[], bool], *, timeout_s: float, interval_s: float = 0.25
) -> bool:
    """Poll ``predicate`` until it returns ``True`` or ``timeout_s`` passes.

    Args:
        predicate: Condition to poll.
        timeout_s: Seconds to wait in total.
        interval_s: Seconds between polls.

    Returns:
        Whether the predicate became true in time.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return predicate()


def wait_for_health(
    url: str,
    process: subprocess.Popen[bytes] | None = None,
    *,
    timeout_s: float = _HEALTH_TIMEOUT_S,
) -> None:
    """Poll ``GET {url}/health`` until it answers 200, or fail the test.

    Args:
        url: Base URL of the API, or of a gateway in front of it.
        process: The server process, when the test started one; the wait
            fails fast if it exits.
        timeout_s: Seconds to wait in total.
    """

    def healthy() -> bool:
        if process is not None and process.poll() is not None:
            pytest.fail(f"API process exited with code {process.returncode}")
        try:
            response = requests.get(f"{url}/health", timeout=_HEALTH_REQUEST_TIMEOUT_S)
        except requests.RequestException:
            return False
        return response.status_code == 200

    if not wait_for(healthy, timeout_s=timeout_s):
        pytest.fail(f"API at {url} did not become healthy in {timeout_s}s")


def postgres_url_is_configured() -> bool:
    """Return whether catalog settings point at an enabled Postgres URL.

    Returns:
        ``True`` when ``DATABASE_ENABLED`` is true and the URL is PostgreSQL.
    """
    settings = load_database_settings()
    return settings.enabled and settings.url.startswith("postgresql")


def require_postgres_url() -> str:
    """Return the configured Postgres URL, or skip when none is configured.

    Returns:
        SQLAlchemy URL for the configured Postgres server.

    Raises:
        pytest.skip.Exception: When Postgres is disabled or the URL is not
            PostgreSQL (a failure instead under ``TESTS_REQUIRE_SERVICES``).
    """
    settings = load_database_settings()
    if not settings.enabled:
        skip_or_fail("Postgres server is not configured (DATABASE_ENABLED is false)")
    if not settings.url.startswith("postgresql"):
        skip_or_fail(
            "Postgres server is not configured (catalog URL is not PostgreSQL)"
        )
    return settings.url


def _replace_database(url: str, database: str) -> str:
    """Return ``url`` with the database name replaced.

    Args:
        url: SQLAlchemy database URL.
        database: Database name to put in the URL.

    Returns:
        URL string including the password.
    """
    return make_url(url).set(database=database).render_as_string(hide_password=False)


def _postgres_engine(url: str):
    """Build a short-timeout engine for admin statements.

    Args:
        url: SQLAlchemy Postgres URL.

    Returns:
        Engine using AUTOCOMMIT so ``CREATE DATABASE`` can run.
    """
    return create_engine(
        url,
        isolation_level="AUTOCOMMIT",
        pool_pre_ping=True,
        connect_args={"connect_timeout": _POSTGRES_CONNECT_TIMEOUT_S},
    )


def _postgres_server_unreachable(exc: OperationalError) -> bool:
    """Return whether ``exc`` means the server never accepted a session.

    Connection refused, DNS failure, and connect timeouts have no SQLSTATE.
    Authentication failures and a missing catalog database do, and must fail
    the run instead of skipping.

    Args:
        exc: SQLAlchemy error raised while probing Postgres.

    Returns:
        ``True`` when the probe never reached a live Postgres session.
    """
    orig = exc.orig
    sqlstate = getattr(orig, "sqlstate", None) if orig is not None else None
    return not sqlstate


def ping_postgres_or_skip(url: str) -> None:
    """Skip when the configured Postgres server cannot be reached.

    Args:
        url: SQLAlchemy Postgres URL to probe.

    Raises:
        pytest.skip.Exception: When the server refuses the connection (a
            failure instead under ``TESTS_REQUIRE_SERVICES``).
        OperationalError: When Postgres is reachable but rejects the session
            (bad credentials, missing database, and similar).
    """
    engine = _postgres_engine(url)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except OperationalError as exc:
        if _postgres_server_unreachable(exc):
            skip_or_fail("Postgres server is not configured or is unreachable")
        raise
    finally:
        engine.dispose()


def _create_database(admin_url: str, db_name: str) -> None:
    """Create an empty throwaway database.

    Args:
        admin_url: URL of an existing database on the same server.
        db_name: New database name (letters, digits, underscore only).
    """
    engine = _postgres_engine(admin_url)
    try:
        with engine.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{db_name}"'))
    finally:
        engine.dispose()


def _drop_database(admin_url: str, db_name: str) -> None:
    """Drop a throwaway database, disconnecting leftover sessions.

    Args:
        admin_url: URL of an existing database on the same server.
        db_name: Database name to drop.
    """
    engine = _postgres_engine(admin_url)
    try:
        with engine.connect() as connection:
            connection.execute(
                text(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
            )
    finally:
        engine.dispose()


def configured_redis_url() -> str:
    """Return ``REDIS_URL``, or the API's default when it is unset or blank.

    Returns:
        Redis URL the API would use with the current environment.
    """
    from api.settings import DEFAULT_REDIS_URL

    return os.environ.get(ENV_REDIS_URL, "").strip() or DEFAULT_REDIS_URL


def ping_redis_or_skip(url: str) -> None:
    """Skip when the Redis server at ``url`` cannot be reached.

    Args:
        url: Redis URL to probe.

    Raises:
        pytest.skip.Exception: When the connection is refused or times out
            (a failure instead under ``TESTS_REQUIRE_SERVICES``).
        redis.AuthenticationError: When Redis is reachable but rejects the
            credentials, so a misconfigured server fails the run.
    """
    client = redis.Redis.from_url(
        url,
        socket_connect_timeout=_REDIS_CONNECT_TIMEOUT_S,
        socket_timeout=_REDIS_CONNECT_TIMEOUT_S,
    )
    try:
        client.ping()
    except redis.AuthenticationError:
        raise
    except (redis.ConnectionError, redis.TimeoutError):
        skip_or_fail("Redis server is not configured or is unreachable")
    finally:
        client.close()


@pytest.fixture
def catalog_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Enable an isolated SQLite model/dataset catalog under ``tmp_path``.

    Args:
        tmp_path: Pytest temp directory for the SQLite file and YAML config.
        monkeypatch: Pytest monkeypatch used to point catalog settings at SQLite.

    Yields:
        ``tmp_path`` after the catalog schema is applied.
    """
    from models.db.session import init_db
    from models.db.settings import load_database_settings as load_settings

    db_path = tmp_path / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{db_path}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    init_db(load_settings())
    yield tmp_path
    reset_engine()


@pytest.fixture
def fake_redis() -> Iterator[fakeredis.FakeRedis]:
    """Yield an in-memory Redis client for tests that should not need a server.

    Yields:
        Connected ``FakeRedis`` instance with decoded string responses.
    """
    client = fakeredis.FakeRedis(decode_responses=True)
    try:
        yield client
    finally:
        client.flushall()
        client.close()


@pytest.fixture
def redis_url(monkeypatch: pytest.MonkeyPatch) -> str:
    """Return the URL of a reachable Redis server, or skip.

    Reads ``REDIS_URL`` (the API default when unset) and skips when the
    server is unreachable, like the Postgres fixtures. The server is shared,
    not throwaway: tests use their own keys and delete them, and never flush.

    Args:
        monkeypatch: Pytest monkeypatch used to export the resolved URL, so
            the API and worker processes started by the test use it.

    Returns:
        Redis URL of the reachable server.
    """
    url = configured_redis_url()
    ping_redis_or_skip(url)
    monkeypatch.setenv(ENV_REDIS_URL, url)
    return url


@pytest.fixture
def empty_postgres_db(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Create an empty throwaway Postgres database, then drop it.

    Skips when no Postgres server is configured or the server is unreachable,
    so the default unit job and machines without Postgres stay green.

    Args:
        monkeypatch: Pytest monkeypatch used to point catalog settings at the
            throwaway database.

    Yields:
        SQLAlchemy URL of the empty, unmigrated throwaway database.
    """
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    admin_url = require_postgres_url()
    ping_postgres_or_skip(admin_url)
    db_name = f"{_THROWAWAY_DB_PREFIX}{uuid.uuid4().hex}"
    throwaway_url = _replace_database(admin_url, db_name)
    created = False
    try:
        _create_database(admin_url, db_name)
        created = True
        monkeypatch.setenv(ENV_DATABASE_URL, throwaway_url)
        monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
        reset_engine()
        yield throwaway_url
    finally:
        reset_engine()
        if created:
            _drop_database(admin_url, db_name)


@pytest.fixture
def postgres_db(empty_postgres_db: str) -> str:
    """Create a throwaway Postgres database and migrate it to head.

    Args:
        empty_postgres_db: URL of an empty throwaway database (dropped after
            the test).

    Returns:
        SQLAlchemy URL of the migrated throwaway database.
    """
    upgrade_head_url(empty_postgres_db)
    return empty_postgres_db
