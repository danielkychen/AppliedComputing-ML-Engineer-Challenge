"""Run Alembic migrations against the operational catalog."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy.engine import Engine

from models.db.session import create_db_engine, get_engine
from models.db.settings import DatabaseSettings, load_database_settings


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
    cfg.set_main_option("sqlalchemy.url", cfg_settings.url)
    return cfg


def current_head_revision() -> str:
    """Return the script head revision id."""
    script = ScriptDirectory.from_config(alembic_config())
    heads = script.get_heads()
    if len(heads) != 1:
        raise RuntimeError(f"Expected a single Alembic head, got {heads!r}")
    return heads[0]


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
        cfg.attributes["connection"] = connection
        command.upgrade(cfg, "head")
        connection.commit()
    return current_head_revision()


def upgrade_head_url(url: str) -> str:
    """Apply migrations for an explicit SQLAlchemy URL (tests / one-offs)."""
    settings = DatabaseSettings(enabled=True, url=url)
    engine = create_db_engine(settings)
    try:
        return upgrade_head(settings, engine=engine)
    finally:
        engine.dispose()
