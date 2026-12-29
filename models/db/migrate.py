"""Run Alembic migrations against the operational catalog."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from models.db.session import create_db_engine, get_engine
from models.db.settings import DatabaseSettings, load_database_settings

# Postgres advisory lock key that serialises migrations. Each Uvicorn worker
# runs the API lifespan, so several processes may upgrade the catalog at once.
MIGRATION_LOCK_KEY = 0x6D6C5F6D6967  # "ml_mig"
MIGRATE_COMMAND = "python -m models.db migrate"


class SchemaRevisionError(RuntimeError):
    """Raised when the catalog schema is not at the revision the code expects."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def alembic_config(
    settings: DatabaseSettings | None = None,
) -> Config:
    """Build an Alembic ``Config`` rooted at the repository ``alembic.ini``."""
    root = _repo_root()
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("prepend_sys_path", str(root))
    cfg_settings = settings if settings is not None else load_database_settings()
    # The config file format treats "%" as interpolation, and a password with
    # special characters is percent-encoded in the URL.
    cfg.set_main_option("sqlalchemy.url", cfg_settings.url.replace("%", "%%"))
    return cfg


def current_head_revision() -> str:
    """Return the script head revision id."""
    script = ScriptDirectory.from_config(alembic_config())
    heads = script.get_heads()
    if len(heads) != 1:
        raise RuntimeError(f"Expected a single Alembic head, got {heads!r}")
    return heads[0]


def require_schema_at_head(
    settings: DatabaseSettings | None = None,
    *,
    engine: Engine | None = None,
) -> str:
    """Check that the catalog schema is at ``head`` without changing it.

    Only reads ``alembic_version``, so it works for a role that cannot
    migrate.

    Args:
        settings: Optional catalog settings (URL / enabled).
        engine: Explicit engine; defaults to ``get_engine(settings)``.

    Returns:
        Head revision identifier.

    Raises:
        SchemaRevisionError: The schema is unmigrated, or at another revision.
    """
    eng = engine if engine is not None else get_engine(settings)
    with eng.connect() as connection:
        current = MigrationContext.configure(connection).get_current_heads()
    expected = current_head_revision()
    if current != (expected,):
        raise SchemaRevisionError(
            f"Catalog schema is at revision {', '.join(current) or 'none'}, but "
            f"this version of the code needs {expected}. Run `{MIGRATE_COMMAND}` "
            "with the database owner's credentials, then start again."
        )
    return expected


def upgrade_head(
    settings: DatabaseSettings | None = None,
    *,
    engine: Engine | None = None,
) -> str:
    """Apply migrations through ``head`` and return the head revision id.

    Args:
        settings: Optional catalog settings (URL / enabled).
        engine: Explicit engine; defaults to ``get_engine(settings)``.

    Returns:
        Head revision identifier after upgrade.
    """
    cfg_settings = settings if settings is not None else load_database_settings()
    eng = engine if engine is not None else get_engine(cfg_settings)
    cfg = alembic_config(cfg_settings)
    with eng.connect() as connection:
        _lock_migrations(connection)
        try:
            cfg.attributes["connection"] = connection
            command.upgrade(cfg, "head")
            connection.commit()
        finally:
            _unlock_migrations(connection)
    return current_head_revision()


def _lock_migrations(connection: Connection) -> None:
    """Wait for the migration lock on Postgres; other dialects run unlocked.

    The lock is held by the database session, so it survives the commit at
    the end of the upgrade and is released by ``_unlock_migrations``, or by
    Postgres when the connection closes.
    """
    if connection.dialect.name != "postgresql":
        return
    connection.execute(
        text("SELECT pg_advisory_lock(:key)"), {"key": MIGRATION_LOCK_KEY}
    )
    connection.commit()


def _unlock_migrations(connection: Connection) -> None:
    """Release the lock taken by ``_lock_migrations``."""
    if connection.dialect.name != "postgresql":
        return
    if connection.in_transaction():
        connection.rollback()
    connection.execute(
        text("SELECT pg_advisory_unlock(:key)"), {"key": MIGRATION_LOCK_KEY}
    )
    connection.commit()


def upgrade_head_url(url: str) -> str:
    """Apply migrations for an explicit SQLAlchemy URL (tests / one-offs)."""
    settings = DatabaseSettings(enabled=True, url=url)
    engine = create_db_engine(settings)
    try:
        return upgrade_head(settings, engine=engine)
    finally:
        engine.dispose()
