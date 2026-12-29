"""CLI for the catalog database.

``python -m models.db`` applies Alembic migrations to head, and so does
``python -m models.db migrate``, which can also create the restricted role that
the API and the worker connect as. ``python -m models.db prune-predictions``
deletes old rows from the prediction log.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy.engine import make_url

from models.db.migrate import current_head_revision
from models.db.repositories.predictions import (
    count_predictions_before,
    delete_predictions_before,
)
from models.db.roles import sync_app_role
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import (
    DatabaseSettings,
    load_database_settings,
    read_password_file,
)

_APP_PASSWORD_OPTION = "--app-password-file"
_MAX_RETENTION_DAYS = 36_500


def _safe_url(url: str) -> str:
    """Render a database URL with the password masked."""
    return make_url(url).render_as_string(hide_password=True)


def _cmd_migrate(settings: DatabaseSettings, args: argparse.Namespace) -> int:
    """Run ``alembic upgrade head``, then set up the app role if one is named."""
    app_password = None
    if args.app_role is not None:
        # Read it first, so a missing file fails before anything changes.
        app_password = read_password_file(
            args.app_password_file, source=_APP_PASSWORD_OPTION
        )
    reset_engine()
    engine = init_db(settings)
    head = current_head_revision()
    print(f"Migrated catalog schema to {head} at {_safe_url(settings.url)}")
    if app_password is not None:
        sync_app_role(engine, role=args.app_role, password=app_password)
        print(f"Updated app role {args.app_role} and its privileges")
    return 0


def _retention_days(value: str) -> int:
    """Parse ``--days``.

    Stricter than ``int()``, which also takes signs, spaces, underscores and
    non-ASCII digits: a typo here would delete the wrong rows.
    """
    if re.fullmatch(r"[1-9][0-9]*", value) and int(value) <= _MAX_RETENTION_DAYS:
        return int(value)
    raise argparse.ArgumentTypeError(
        f"must be a whole number from 1 to {_MAX_RETENTION_DAYS}, not {value!r}"
    )


def _cmd_prune_predictions(settings: DatabaseSettings, args: argparse.Namespace) -> int:
    """Delete, or with ``--dry-run`` count, predictions older than ``--days``."""
    cutoff = datetime.now(UTC) - timedelta(days=args.days)
    with get_session(settings) as session:
        if args.dry_run:
            action, count = "Would delete", count_predictions_before(session, cutoff)
        else:
            action, count = "Deleted", delete_predictions_before(session, cutoff)
    print(
        f"{action} {count} predictions made before "
        f"{cutoff.isoformat(timespec='seconds')} at {_safe_url(settings.url)}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the parser; without a subcommand it runs ``migrate``."""
    parser = argparse.ArgumentParser(
        prog="python -m models.db",
        description=(
            "Manage the operational catalog database. Without a command, apply "
            "Alembic migrations (equivalent to ``alembic upgrade head``)."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to configs/database.yml",
    )
    parser.set_defaults(
        func=_cmd_migrate, task="init", app_role=None, app_password_file=None
    )
    commands = parser.add_subparsers(title="commands")

    migrate = commands.add_parser(
        "migrate",
        help="Apply migrations, and optionally set up the restricted app role",
        description=(
            "Apply Alembic migrations as the database owner. With --app-role, "
            "also create or update the role the API and the worker use: set its "
            "password and reapply its privileges."
        ),
    )
    migrate.add_argument("--app-role", help="Name of the restricted Postgres role")
    migrate.add_argument(
        _APP_PASSWORD_OPTION,
        type=Path,
        help="File with the app role's password (required with --app-role)",
    )

    prune = commands.add_parser(
        "prune-predictions",
        help="Delete old rows from the prediction log",
        description=(
            "Delete the predictions made more than --days days ago, as the "
            "database owner. They can't be recovered, except from a backup."
        ),
    )
    prune.add_argument(
        "--days",
        type=_retention_days,
        required=True,
        help="Days of predictions to keep; there is no default",
    )
    prune.add_argument(
        "--dry-run",
        action="store_true",
        help="Only count the rows that would be deleted",
    )
    prune.set_defaults(func=_cmd_prune_predictions, task="prune-predictions")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m models.db``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.app_role is None) != (args.app_password_file is None):
        parser.error(f"--app-role and {_APP_PASSWORD_OPTION} go together")

    settings = load_database_settings(args.config)
    if not settings.enabled:
        print(f"database.enabled is false; skipping {args.task}", file=sys.stderr)
        return 0
    return int(args.func(settings, args))


if __name__ == "__main__":
    raise SystemExit(main())
