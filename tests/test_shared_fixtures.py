"""Unit checks for shared fixtures, markers registration, and Postgres skip."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text

from models.db.session import get_engine
from models.db.settings import ENV_DATABASE_ENABLED, ENV_DATABASE_URL, ENV_LOAD_DOTENV
from tests.conftest import ping_postgres_or_skip, require_postgres_url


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
