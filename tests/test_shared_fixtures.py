"""Unit checks for shared fixtures, markers registration, and Postgres skip."""

from __future__ import annotations

from pathlib import Path

import pytest
import redis
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from models.db.session import get_engine
from models.db.settings import ENV_DATABASE_ENABLED, ENV_DATABASE_URL, ENV_LOAD_DOTENV
from tests.conftest import (
    ENV_REDIS_URL,
    ENV_REQUIRE_SERVICES,
    configured_redis_url,
    ping_postgres_or_skip,
    ping_redis_or_skip,
    require_postgres_url,
    services_required,
    skip_or_fail,
)


@pytest.fixture(autouse=True)
def _services_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the skip paths as a developer machine sees them, not as CI does."""
    monkeypatch.delenv(ENV_REQUIRE_SERVICES, raising=False)


def test_fake_redis_round_trip(fake_redis) -> None:
    fake_redis.set("layer", "unit")
    assert fake_redis.get("layer") == "unit"


def test_sqlite_catalog_has_migrated_tables(catalog_db: Path) -> None:
    engine = get_engine()
    tables = set(inspect(engine).get_table_names())
    assert "alembic_version" in tables
    assert "datasets" in tables
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def test_require_postgres_url_skips_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    monkeypatch.setenv(
        ENV_DATABASE_URL, "postgresql+psycopg://mlops:mlops@localhost:5432/mlops"
    )
    with pytest.raises(pytest.skip.Exception, match="not configured"):
        require_postgres_url()


def test_require_postgres_url_skips_when_url_is_sqlite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{tmp_path / 'catalog.db'}")
    with pytest.raises(pytest.skip.Exception, match="not PostgreSQL"):
        require_postgres_url()


def test_ping_postgres_or_skip_when_server_is_unreachable() -> None:
    url = "postgresql+psycopg://mlops:mlops@127.0.0.1:1/mlops"
    with pytest.raises(pytest.skip.Exception, match="unreachable"):
        ping_postgres_or_skip(url)


class _ServerError(Exception):
    """Stand-in for a psycopg error that includes a SQLSTATE."""

    def __init__(self, message: str, sqlstate: str) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate


def _operational_error(sqlstate: str, message: str) -> OperationalError:
    return OperationalError("SELECT 1", {}, _ServerError(message, sqlstate))


class _FailingEngine:
    """Engine whose ``connect`` raises a prepared OperationalError."""

    def __init__(self, error: OperationalError) -> None:
        self._error = error

    def connect(self) -> None:
        raise self._error

    def dispose(self) -> None:
        return None


@pytest.mark.parametrize(
    ("sqlstate", "message"),
    [
        ("28P01", 'password authentication failed for user "mlops"'),
        ("3D000", 'database "mlops" does not exist'),
    ],
)
def test_ping_postgres_reraises_server_side_errors(
    monkeypatch: pytest.MonkeyPatch, sqlstate: str, message: str
) -> None:
    error = _operational_error(sqlstate, message)
    monkeypatch.setattr(
        "tests.conftest._postgres_engine", lambda url: _FailingEngine(error)
    )
    with pytest.raises(OperationalError, match=message):
        ping_postgres_or_skip("postgresql+psycopg://mlops:mlops@localhost:5432/mlops")


def test_configured_redis_url_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, " redis://cache.internal:6380/2 ")
    assert configured_redis_url() == "redis://cache.internal:6380/2"


def test_configured_redis_url_defaults_like_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.settings import DEFAULT_REDIS_URL

    monkeypatch.setenv(ENV_REDIS_URL, "  ")
    assert configured_redis_url() == DEFAULT_REDIS_URL
    monkeypatch.delenv(ENV_REDIS_URL)
    assert configured_redis_url() == DEFAULT_REDIS_URL


def test_ping_redis_or_skip_when_server_is_unreachable() -> None:
    with pytest.raises(pytest.skip.Exception, match="unreachable"):
        ping_redis_or_skip("redis://127.0.0.1:1/0")


def test_unreachable_redis_url_from_env_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_REDIS_URL, "redis://127.0.0.1:1/0")
    with pytest.raises(pytest.skip.Exception, match="unreachable"):
        ping_redis_or_skip(configured_redis_url())


def test_ping_redis_reraises_authentication_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RejectingRedis:
        def ping(self) -> None:
            raise redis.AuthenticationError("invalid username-password pair")

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        redis.Redis, "from_url", classmethod(lambda cls, url, **kw: _RejectingRedis())
    )
    with pytest.raises(redis.AuthenticationError, match="invalid"):
        ping_redis_or_skip("redis://:wrong@localhost:6379/0")


@pytest.mark.parametrize(
    ("value", "required"),
    [("1", True), (" TRUE ", True), ("yes", True), ("0", False), ("", False)],
)
def test_services_required_reads_env(
    monkeypatch: pytest.MonkeyPatch, value: str, required: bool
) -> None:
    monkeypatch.setenv(ENV_REQUIRE_SERVICES, value)
    assert services_required() is required


def test_skip_or_fail_skips_by_default() -> None:
    with pytest.raises(pytest.skip.Exception, match="no server"):
        skip_or_fail("no server")


def test_skip_or_fail_fails_when_services_are_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_REQUIRE_SERVICES, "true")
    with pytest.raises(pytest.fail.Exception, match="no server"):
        skip_or_fail("no server")


def test_unreachable_services_fail_when_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_REQUIRE_SERVICES, "1")
    with pytest.raises(pytest.fail.Exception, match="unreachable"):
        ping_postgres_or_skip("postgresql+psycopg://mlops:mlops@127.0.0.1:1/mlops")
    with pytest.raises(pytest.fail.Exception, match="unreachable"):
        ping_redis_or_skip("redis://127.0.0.1:1/0")
