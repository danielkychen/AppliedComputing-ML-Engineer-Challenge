"""Restricted Postgres role for the API and the batch worker.

Migrations run as the database owner. The API and the worker connect as a
separate role that holds only the privileges in ``APP_ROLE_GRANTS``, so a
compromised or faulty process can't change the schema or delete rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import LiteralString

from psycopg import Cursor, sql
from sqlalchemy.engine import Engine

from models.db.migrate import MIGRATION_LOCK_KEY

_SCHEMA = sql.Identifier("public")


@dataclass(frozen=True)
class TableGrant:
    """One privilege on some catalog tables.

    Attributes:
        privilege: Postgres table privilege, such as ``SELECT``.
        tables: Tables it applies to.
        columns: Columns it is limited to; empty means the whole table.
    """

    privilege: LiteralString
    tables: tuple[str, ...]
    columns: tuple[str, ...] = ()


# What the API and the worker run. Add to this when either needs a new table;
# every `python -m models.db migrate --app-role` applies the list again.
APP_ROLE_GRANTS = (
    TableGrant(
        "SELECT",
        ("alembic_version", "datasets", "evaluations", "model_records", "predictions"),
    ),
    TableGrant("INSERT", ("datasets", "predictions")),
    # The columns that set_alias and retire_model write. UPDATE on any column
    # also allows their SELECT ... FOR UPDATE.
    TableGrant("UPDATE", ("model_records",), ("alias", "status", "updated_at")),
)


class AppRoleError(ValueError):
    """Raised when the app role can't be created or would not be restricted."""


def sync_app_role(engine: Engine, *, role: str, password: str) -> None:
    """Create or update the app role and reset its privileges.

    Safe to repeat: every run sets the password and replaces the role's
    privileges in the catalog schema with ``APP_ROLE_GRANTS``. It also takes
    away the right that Postgres gives every role to create temporary tables
    (and, before version 15, tables in ``public``). All of it commits
    together, so running processes never see a role without its privileges.

    Args:
        engine: Engine connected as the owner of the catalog tables, which
            must be migrated already.
        role: Name of the app role.
        password: Its password. Postgres receives only the SCRAM verifier, so
            the password can't reach the server's statement log.

    Raises:
        AppRoleError: The database isn't Postgres, the name or password is
            blank, or the role already exists with more rights than an app
            role may have.
    """
    if engine.dialect.name != "postgresql":
        raise AppRoleError(
            f"An app role needs a Postgres catalog, not {engine.dialect.name}"
        )
    if not role.strip():
        raise AppRoleError("The app role needs a name")
    if not password.strip():
        raise AppRoleError(f"The password for app role {role!r} is blank")

    with engine.begin() as connection:
        driver_connection = connection.connection.driver_connection
        with driver_connection.cursor() as cursor:
            # Creating roles and granting concurrently can conflict.
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK_KEY,))
            _create_or_update_role(cursor, role, password)
            _reset_privileges(cursor, role)


def _create_or_update_role(cursor: Cursor, role: str, password: str) -> None:
    """Create ``role`` if it is missing, then set its password."""
    name = sql.Identifier(role)
    cursor.execute(
        "SELECT rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication "
        "OR rolbypassrls OR rolname = current_user "
        "OR EXISTS (SELECT FROM pg_auth_members WHERE member = pg_roles.oid) "
        "FROM pg_roles WHERE rolname = %s",
        (role,),
    )
    existing = cursor.fetchone()
    if existing is None:
        cursor.execute(sql.SQL("CREATE ROLE {}").format(name))
    elif existing[0]:
        # Granting less to such a role would restrict nothing, and it is
        # probably an account that something else uses.
        raise AppRoleError(
            f"Role {role!r} is the database owner, has admin attributes or "
            "belongs to another role. Choose another name for the app role."
        )
    verifier = cursor.connection.pgconn.encrypt_password(
        password.encode(), role.encode(), b"scram-sha-256"
    )
    cursor.execute(
        sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(
            name, sql.Literal(verifier.decode())
        )
    )


def _reset_privileges(cursor: Cursor, role: str) -> None:
    """Replace every privilege of ``role`` with ``APP_ROLE_GRANTS``."""
    names = {
        "role": sql.Identifier(role),
        "schema": _SCHEMA,
        "database": sql.Identifier(cursor.connection.info.dbname),
    }
    for statement in (
        "REVOKE CREATE ON SCHEMA {schema} FROM PUBLIC",
        "REVOKE TEMPORARY ON DATABASE {database} FROM PUBLIC",
        "REVOKE ALL ON DATABASE {database} FROM {role}",
        "REVOKE ALL ON SCHEMA {schema} FROM {role}",
        "REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}",
        "GRANT CONNECT ON DATABASE {database} TO {role}",
        "GRANT USAGE ON SCHEMA {schema} TO {role}",
    ):
        cursor.execute(sql.SQL(statement).format(**names))
    for grant in APP_ROLE_GRANTS:
        cursor.execute(_grant_statement(grant, names["role"]))


def _grant_statement(grant: TableGrant, role: sql.Identifier) -> sql.Composed:
    """Return the ``GRANT`` statement for ``grant``."""
    columns = sql.SQL("")
    if grant.columns:
        columns = sql.SQL(" ({})").format(
            sql.SQL(", ").join(map(sql.Identifier, grant.columns))
        )
    return sql.SQL("GRANT {privilege}{columns} ON {tables} TO {role}").format(
        privilege=sql.SQL(grant.privilege),
        columns=columns,
        tables=sql.SQL(", ").join(
            sql.SQL("{}.{}").format(_SCHEMA, sql.Identifier(table))
            for table in grant.tables
        ),
        role=role,
    )
