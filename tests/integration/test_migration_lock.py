"""Concurrent catalog upgrades: the advisory lock lets only one migrate at a time."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import create_engine, text

from models.db.migrate import current_head_revision, upgrade_head_url

_WORKERS = 4


def test_concurrent_upgrades_of_empty_catalog_all_reach_head(
    empty_postgres_db: str,
) -> None:
    """Several processes starting at once (one per Uvicorn worker) all succeed."""
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        heads = list(
            pool.map(lambda _: upgrade_head_url(empty_postgres_db), range(_WORKERS))
        )

    assert heads == [current_head_revision()] * _WORKERS
    engine = create_engine(empty_postgres_db)
    try:
        with engine.connect() as connection:
            versions = connection.execute(
                text("SELECT version_num FROM alembic_version")
            ).all()
            held = connection.execute(
                text(
                    "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' "
                    "AND database = (SELECT oid FROM pg_database "
                    "WHERE datname = current_database())"
                )
            ).scalar_one()
    finally:
        engine.dispose()
    assert [row[0] for row in versions] == [current_head_revision()]
    assert held == 0
