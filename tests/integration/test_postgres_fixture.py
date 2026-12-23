"""Throwaway Postgres fixture: migrate a fresh database, then drop it."""

from __future__ import annotations

from sqlalchemy import create_engine, inspect, text

from models.db.migrate import current_head_revision


def test_postgres_db_migrates_throwaway_database(postgres_db: str) -> None:
    engine = create_engine(postgres_db)
    try:
        tables = set(inspect(engine).get_table_names())
        assert "alembic_version" in tables
        assert "h6_throwaway_no_such_table" in tables
        with engine.connect() as connection:
            version = connection.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one()
        assert version == current_head_revision()
    finally:
        engine.dispose()
