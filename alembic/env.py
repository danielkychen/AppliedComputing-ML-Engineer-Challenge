"""Alembic environment: SQLModel metadata + DATABASE_URL from catalog settings."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from models.db.base import metadata
from models.db.settings import load_database_settings

# Register every catalog table on ``metadata`` before autogenerate.
import models.db.repositories.datasets  # noqa: F401
import models.db.repositories.evaluations  # noqa: F401
import models.db.repositories.files  # noqa: F401
import models.db.tables  # noqa: F401

config = context.config

if config.config_file_name is not None:
    # Keep app loggers (for example ``api.access``) enabled when ``init_db``
    # loads this module inside the API process.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = metadata


def _configure_url_from_settings() -> None:
    """Point Alembic at the same URL ``make db-init`` uses."""
    if config.attributes.get("connection") is not None:
        return
    current = (config.get_main_option("sqlalchemy.url") or "").strip()
    if current and not current.startswith("driver://"):
        return
    settings = load_database_settings()
    config.set_main_option("sqlalchemy.url", settings.url)


def run_migrations_offline() -> None:
    """Run migrations against a URL without a live Engine."""
    _configure_url_from_settings()
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in online mode.

    When ``config.attributes["connection"]`` is set (``models.db.migrate``),
    reuse that connection so ``init_db`` does not open a second engine.
    """
    connection = config.attributes.get("connection")
    if connection is not None:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    _configure_url_from_settings()
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as conn:
        context.configure(
            connection=conn,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
