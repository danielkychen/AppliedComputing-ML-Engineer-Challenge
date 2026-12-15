"""Alembic baseline: fresh DB reaches head; second upgrade is a no-op."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from models.db.migrate import current_head_revision, upgrade_head, upgrade_head_url
from models.db.session import create_db_engine, init_db, reset_engine
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    load_database_settings,
)

_EXPECTED_TABLES = frozenset(
    {
        "alembic_version",
        "datasets",
        "files",
        "model_records",
        "training_runs",
        "job_runs",
        "evaluations",
        "predictions",
    }
)


def _sqlite_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    db_path = tmp_path / name
    cfg = tmp_path / f"{name}.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{db_path}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    return load_database_settings()


def test_upgrade_head_fresh_sqlite_then_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _sqlite_settings(tmp_path, monkeypatch, "fresh.db")
    engine = create_db_engine(settings)
    try:
        head = upgrade_head(settings, engine=engine)
        assert head == current_head_revision()
        tables = set(inspect(engine).get_table_names())
        assert _EXPECTED_TABLES.issubset(tables)
        with engine.connect() as conn:
            version = conn.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one()
        assert version == head

        again = upgrade_head(settings, engine=engine)
        assert again == head
        with engine.connect() as conn:
            count = conn.execute(
                text("SELECT count(*) FROM alembic_version")
            ).scalar_one()
        assert count == 1
    finally:
        engine.dispose()
        reset_engine()


def test_init_db_stamps_alembic_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _sqlite_settings(tmp_path, monkeypatch, "init.db")
    engine = init_db(settings)
    try:
        with engine.connect() as conn:
            version = conn.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one()
        assert version == current_head_revision()
        assert "datasets" in inspect(engine).get_table_names()
    finally:
        reset_engine()


def test_upgrade_head_url_helper(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'helper.db'}"
    head = upgrade_head_url(url)
    assert head == "0002_source_run_id"


def test_alembic_upgrade_postgres_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional Compose check: skip when local Postgres is down."""
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.delenv(ENV_CONFIG_PATH, raising=False)
    monkeypatch.setenv(
        ENV_DATABASE_URL,
        "postgresql+psycopg://mlops:mlops@127.0.0.1:5432/mlops",
    )
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    settings = load_database_settings()
    engine = create_db_engine(settings)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError:
        pytest.skip("Postgres not available for Alembic smoke")
        return

    try:
        head = upgrade_head(settings, engine=engine)
        assert head == current_head_revision()
        tables = set(inspect(engine).get_table_names())
        assert "datasets" in tables
        again = upgrade_head(settings, engine=engine)
        assert again == head
    finally:
        engine.dispose()
        reset_engine()
