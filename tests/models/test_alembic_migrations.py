"""Alembic baseline: fresh DB reaches head; second upgrade is a no-op."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from sqlalchemy import inspect, text

from models.db.migrate import (
    MIGRATE_COMMAND,
    SchemaRevisionError,
    alembic_config,
    current_head_revision,
    require_schema_at_head,
    upgrade_head,
    upgrade_head_url,
)
from models.db.migrations import apply_catalog_migrations
from models.db.session import create_db_engine, get_engine, init_db, reset_engine
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    DatabaseSettings,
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
    assert head == "0004_job_runs_similarity"


def test_alembic_config_accepts_a_percent_encoded_password() -> None:
    url = "postgresql+psycopg://mlops:p%2Fss%25@localhost:5432/mlops"
    config = alembic_config(DatabaseSettings(enabled=True, url=url))
    assert config.get_main_option("sqlalchemy.url") == url


def test_schema_check_passes_at_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _sqlite_settings(tmp_path, monkeypatch, "current.db")
    init_db(settings)
    assert require_schema_at_head(settings) == current_head_revision()
    reset_engine()


def test_schema_check_fails_without_changing_the_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _sqlite_settings(tmp_path, monkeypatch, "empty.db")
    with pytest.raises(SchemaRevisionError, match="revision none") as error:
        require_schema_at_head(settings)
    assert current_head_revision() in str(error.value)
    assert MIGRATE_COMMAND in str(error.value)
    assert inspect(get_engine(settings)).get_table_names() == []
    reset_engine()


def test_schema_check_names_an_older_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alembic import command

    settings = _sqlite_settings(tmp_path, monkeypatch, "older.db")
    init_db(settings)
    command.downgrade(alembic_config(settings), "-1")
    with pytest.raises(SchemaRevisionError, match="revision 0003_"):
        require_schema_at_head(settings)
    reset_engine()


def test_job_runs_stage_check_allows_similarity_and_downgrades(
    tmp_path: Path,
) -> None:
    """0004 widens ``ck_job_runs_stage`` and keeps the table's indexes."""
    from alembic import command

    from models.db.settings import DatabaseSettings

    url = f"sqlite:///{tmp_path / 'stage.db'}"
    upgrade_head_url(url)

    def _job_runs_sql_and_indexes() -> tuple[str, set[str]]:
        engine = create_db_engine(DatabaseSettings(enabled=True, url=url))
        try:
            with engine.connect() as conn:
                sql = conn.execute(
                    text("SELECT sql FROM sqlite_master WHERE name = 'job_runs'")
                ).scalar_one()
            indexes = {item["name"] for item in inspect(engine).get_indexes("job_runs")}
        finally:
            engine.dispose()
        return sql, indexes

    sql, indexes = _job_runs_sql_and_indexes()
    assert "'similarity'" in sql
    assert {"ix_job_runs_stage", "ix_job_runs_status"} <= indexes

    cfg = alembic_config(DatabaseSettings(enabled=True, url=url))
    command.downgrade(cfg, "0003_pred_correlation_id")
    sql, indexes = _job_runs_sql_and_indexes()
    assert "'similarity'" not in sql and "'regression'" in sql
    assert {"ix_job_runs_stage", "ix_job_runs_status"} <= indexes

    assert upgrade_head_url(url) == "0004_job_runs_similarity"


def test_catalog_migrations_rewrite_old_idempotency_index(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS uq_predictions_model_idempotency_key"))
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_predictions_idempotency_key "
                "ON predictions (idempotency_key) "
                "WHERE idempotency_key IS NOT NULL"
            )
        )
    apply_catalog_migrations(engine)
    names = {idx["name"] for idx in inspect(engine).get_indexes("predictions")}
    assert "uq_predictions_model_idempotency_key" in names
    assert "uq_predictions_idempotency_key" not in names

    from sqlalchemy import create_engine

    apply_catalog_migrations(create_engine("sqlite://"))
