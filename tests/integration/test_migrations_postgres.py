"""Alembic migrations run up and down on a real Postgres database (H2)."""

from __future__ import annotations

from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from models.db.migrate import alembic_config, current_head_revision, upgrade_head_url
from models.db.settings import DatabaseSettings

# Tables the first revision creates; every later revision only adds columns.
_CATALOG_TABLES = frozenset(
    {
        "datasets",
        "files",
        "model_records",
        "training_runs",
        "job_runs",
        "evaluations",
        "predictions",
    }
)


def _state(url: str) -> tuple[set[str], str | None, set[str]]:
    """Return the tables, current revision and ``predictions`` columns."""
    engine = create_engine(url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        columns = (
            {column["name"] for column in inspector.get_columns("predictions")}
            if "predictions" in tables
            else set()
        )
        revision = None
        if "alembic_version" in tables:
            with engine.connect() as connection:
                revision = connection.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar_one_or_none()
    finally:
        engine.dispose()
    return tables, revision, columns


def test_migrations_step_down_to_base_and_back_to_head(
    empty_postgres_db: str,
) -> None:
    config = alembic_config(DatabaseSettings(enabled=True, url=empty_postgres_db))
    revisions = [
        script.revision
        for script in ScriptDirectory.from_config(config).walk_revisions()
    ]
    assert revisions[0] == current_head_revision()

    assert upgrade_head_url(empty_postgres_db) == current_head_revision()
    tables, revision, columns = _state(empty_postgres_db)
    assert _CATALOG_TABLES <= tables
    assert revision == current_head_revision()
    assert "correlation_id" in columns

    # One revision at a time, so every downgrade() runs on Postgres.
    for expected in [*revisions[1:], None]:
        command.downgrade(config, "-1")
        assert _state(empty_postgres_db)[1] == expected

    tables, _revision, _columns = _state(empty_postgres_db)
    assert not (_CATALOG_TABLES & tables)

    assert upgrade_head_url(empty_postgres_db) == current_head_revision()
    tables, revision, columns = _state(empty_postgres_db)
    assert _CATALOG_TABLES <= tables
    assert revision == current_head_revision()
    assert "correlation_id" in columns
