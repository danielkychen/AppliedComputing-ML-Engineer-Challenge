"""The restricted app role on a real Postgres database.

Each test migrates a throwaway database as its owner, creates an app role with
the command the production ``migrate`` service runs, and then connects as it.
Roles belong to the server rather than a database, so they get random names
and are dropped after the test.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from psycopg import Cursor, sql
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, make_url
from sqlalchemy.exc import DatabaseError, OperationalError, ProgrammingError
from sqlmodel import select

from models.db.__main__ import main
from models.db.migrate import (
    MIGRATE_COMMAND,
    SchemaRevisionError,
    current_head_revision,
    require_schema_at_head,
)
from models.db.repositories.datasets import (
    DatasetOwnerRequiredError,
    create_dataset_with_status,
)
from models.db.roles import APP_ROLE_GRANTS, AppRoleError, sync_app_role
from models.db.session import get_session, reset_engine
from models.db.settings import (
    ENV_DATABASE_URL,
    ENV_MIGRATE_ON_STARTUP,
    DatabaseSettings,
)
from models.db.tables.datasets import DatasetCreate
from models.db.tables.predictions import Prediction
from tests.integration.conftest import (
    CLASSIFIER,
    ClientFactory,
    RedisKeys,
    image_sha256,
    random_jpeg,
)

# Characters that need quoting in SQL, URLs and Alembic's config file.
_PASSWORD = "p'a\"s%s/w:o@r\\d;{}"


@dataclass(frozen=True)
class AppRole:
    """An app role and how to connect to the throwaway database.

    Attributes:
        name: Role name.
        password_file: File the ``migrate`` command reads its password from.
        owner_url: Database URL of the owner.
    """

    name: str
    password_file: Path
    owner_url: str

    def url(self, password: str = _PASSWORD) -> str:
        """Return the database URL for this role."""
        url = make_url(self.owner_url).set(username=self.name, password=password)
        return url.render_as_string(hide_password=False)

    def migrate(self) -> None:
        """Run ``python -m models.db migrate`` for this role."""
        args = ["--app-role", self.name, "--app-password-file", str(self.password_file)]
        assert main(["migrate", *args]) == 0


@pytest.fixture
def app_role(empty_postgres_db: str, tmp_path: Path) -> Iterator[AppRole]:
    """Migrate the throwaway database and create an app role for it.

    Args:
        empty_postgres_db: URL of the throwaway database, as its owner.
        tmp_path: Directory for the password file.

    Yields:
        The role, dropped after the test.
    """
    password_file = tmp_path / "app_db_password"
    password_file.write_text(f"{_PASSWORD}\n")
    # Quoted and mixed-case, so an unquoted identifier would fail.
    role = AppRole(f'mlops "App" {uuid.uuid4().hex}', password_file, empty_postgres_db)
    try:
        role.migrate()
        yield role
    finally:
        _drop_role(empty_postgres_db, role.name)


def _quoted(name: str) -> str:
    """Return ``name`` as a quoted SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _drop_role(owner_url: str, name: str) -> None:
    """Drop a role and its privileges in the throwaway database."""
    with _connect(owner_url) as connection:
        exists = connection.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :name"), {"name": name}
        ).scalar()
        if exists:
            connection.exec_driver_sql(f"DROP OWNED BY {_quoted(name)}")
            connection.exec_driver_sql(f"DROP ROLE {_quoted(name)}")


@contextmanager
def _connect(url: str) -> Iterator[Connection]:
    """Open one connection to ``url`` in a transaction, then close its engine."""
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            yield connection
    finally:
        engine.dispose()


def _privileges(role: AppRole) -> set[tuple[str, str, str]]:
    """Return the role's ``(privilege, table, column)`` grants.

    The column is ``*`` for a privilege on the whole table, which Postgres also
    lists once per column.
    """
    with _connect(role.owner_url) as connection:
        tables = connection.execute(
            text(
                "SELECT privilege_type, table_name, '*' "
                "FROM information_schema.table_privileges WHERE grantee = :role"
            ),
            {"role": role.name},
        ).all()
        columns = connection.execute(
            text(
                "SELECT privilege_type, table_name, column_name "
                "FROM information_schema.column_privileges WHERE grantee = :role"
            ),
            {"role": role.name},
        ).all()
    whole = {tuple(row) for row in tables}
    limited = {tuple(row) for row in columns if (row[0], row[1], "*") not in whole}
    return whole | limited


_EXPECTED_PRIVILEGES = {
    (grant.privilege, table, column)
    for grant in APP_ROLE_GRANTS
    for table in grant.tables
    for column in grant.columns or ("*",)
}


def test_api_serves_as_the_app_role(
    make_client: ClientFactory,
    app_role: AppRole,
    serving_bundles: dict[str, str],
    redis_keys: RedisKeys,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inference, the prediction log and every catalog write route work."""
    monkeypatch.setenv("DATASETS_ALLOW_ANY_ROOT", "true")
    client = make_client(
        **{ENV_DATABASE_URL: app_role.url(), ENV_MIGRATE_ON_STARTUP: "false"}
    )
    assert client.get("/api/v1/health").json()["database"] == "ok"

    image = random_jpeg()
    redis_keys.track(f"ml-api:cache:result:*:{image_sha256(image)}:*")
    classified = client.post(
        "/api/v1/classify",
        files={"file": ("sample.jpg", image, "image/jpeg")},
        data={"model": CLASSIFIER},
    )
    assert classified.status_code == 200, classified.text
    prediction_id = classified.json()["prediction_id"]
    assert prediction_id is not None
    logged = client.get(f"/api/v1/catalog/predictions/{prediction_id}")
    assert logged.status_code == 200, logged.text

    root = tmp_path / "dataset"
    root.mkdir()
    (root / "a.txt").write_text("one")
    payload = {
        "slug": "app-role-dataset",
        "display_name": "App role dataset",
        "format": "image_folder",
        "root_uri": str(root),
    }
    datasets = "/api/v1/catalog/datasets"
    assert client.post(datasets, json=payload).status_code == 201
    assert client.post(datasets, json=payload).status_code == 200

    model = f"/api/v1/catalog/models/{serving_bundles[CLASSIFIER]}"
    alias = client.post(f"{model}/alias", json={"alias": "challenger"})
    assert alias.status_code == 200, alias.text
    # Reads `evaluations`, where this model has no passing row.
    promoted = client.post(f"{model}/alias", json={"alias": "production_ready"})
    assert promoted.status_code == 422, promoted.text
    retired = client.post(f"{model}/retire")
    assert retired.status_code == 200, retired.text
    assert retired.json()["status"] == "retired"


@pytest.mark.parametrize("statement_group", ["schema", "rows"])
def test_app_role_cannot_change_the_schema_or_other_rows(
    app_role: AppRole, statement_group: str
) -> None:
    statements = {
        "schema": (
            "CREATE TABLE sneaky (id int)",
            "CREATE TEMPORARY TABLE sneaky (id int)",
            "CREATE SCHEMA sneaky",
            "ALTER TABLE datasets DISABLE TRIGGER datasets_no_delete",
            "DROP TABLE predictions",
            "CREATE ROLE sneaky",
        ),
        "rows": (
            "DELETE FROM predictions",
            "DELETE FROM model_records",
            "DELETE FROM datasets",
            "TRUNCATE predictions",
            "UPDATE predictions SET model_name = 'x'",
            "UPDATE model_records SET artifact_uri = 'x'",
            "UPDATE alembic_version SET version_num = 'x'",
            "INSERT INTO evaluations (id) VALUES (gen_random_uuid())",
            "SELECT * FROM training_runs",
            "SELECT * FROM job_runs",
            "SELECT * FROM files",
        ),
    }[statement_group]
    for statement in statements:
        with pytest.raises(ProgrammingError) as denied:
            with _connect(app_role.url()) as connection:
                connection.execute(text(statement))
        # insufficient_privilege: permission denied, or not the owner.
        assert denied.value.orig.sqlstate == "42501", statement


def test_only_the_owner_can_prune_predictions(
    app_role: AppRole,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    now = datetime.now(UTC)
    old = Prediction(created_at=now - timedelta(days=31))
    recent = Prediction(created_at=now - timedelta(days=29))
    with get_session() as session:
        session.add_all([old, recent])
        session.commit()
        old_id, recent_id = old.id, recent.id

    def remaining() -> set[uuid.UUID]:
        with get_session() as session:
            return set(session.exec(select(Prediction.id)))

    command = ["prune-predictions", "--days", "30"]
    monkeypatch.setenv(ENV_DATABASE_URL, app_role.url())
    reset_engine()
    with pytest.raises(ProgrammingError, match="permission denied"):
        main(command)
    assert remaining() == {old_id, recent_id}

    monkeypatch.setenv(ENV_DATABASE_URL, app_role.owner_url)
    reset_engine()
    assert main(command) == 0
    assert "Deleted 1 predictions" in capsys.readouterr().out
    assert remaining() == {recent_id}


def test_migrate_again_updates_password_and_resets_privileges(
    app_role: AppRole,
) -> None:
    assert _privileges(app_role) == _EXPECTED_PRIVILEGES
    with _connect(app_role.owner_url) as connection:
        connection.exec_driver_sql(
            f"GRANT DELETE ON predictions TO {_quoted(app_role.name)}"
        )
        connection.exec_driver_sql(
            f"GRANT UPDATE (name) ON model_records TO {_quoted(app_role.name)}"
        )
    assert _privileges(app_role) != _EXPECTED_PRIVILEGES

    app_role.password_file.write_text("rotated")
    app_role.migrate()

    assert _privileges(app_role) == _EXPECTED_PRIVILEGES
    with _connect(app_role.url("rotated")) as connection:
        revision = connection.execute(text("SELECT version_num FROM alembic_version"))
        assert revision.scalar_one() == current_head_revision()
    with pytest.raises(OperationalError, match="password authentication failed"):
        with _connect(app_role.url()):
            pass


def test_password_never_leaves_in_plain_text(
    app_role: AppRole,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Neither our output nor the SQL, which Postgres may log, holds it."""
    statements: list[str] = []
    execute = Cursor.execute

    def record(self: Cursor, query: Any, *args: Any, **kwargs: Any) -> Cursor:
        is_composed = isinstance(query, sql.Composable)
        statements.append(query.as_string(self) if is_composed else str(query))
        return execute(self, query, *args, **kwargs)

    monkeypatch.setattr(Cursor, "execute", record)
    engine = create_engine(app_role.owner_url, echo="debug")
    try:
        with caplog.at_level(logging.DEBUG):
            app_role.migrate()
            sync_app_role(engine, role=app_role.name, password=_PASSWORD)
    finally:
        engine.dispose()

    captured = capsys.readouterr()
    assert app_role.name in captured.out
    for output in (captured.out, captured.err, caplog.text):
        assert _PASSWORD not in output
        assert "SCRAM-SHA-256" not in output

    quoted_password = sql.quote(_PASSWORD).strip("'")
    for statement in statements:
        assert _PASSWORD not in statement
        assert quoted_password not in statement
    alter = [row for row in statements if row.startswith("ALTER ROLE")]
    assert len(alter) == 2
    assert all("PASSWORD 'SCRAM-SHA-256$" in row for row in alter)


def test_app_role_must_not_be_privileged(app_role: AppRole) -> None:
    """The owner, an admin role or a member of another role is refused."""
    engine = create_engine(app_role.owner_url)
    owner = make_url(app_role.owner_url).username
    role = _quoted(app_role.name)
    try:
        assert owner is not None
        with pytest.raises(AppRoleError, match="another name"):
            sync_app_role(engine, role=owner, password="unused")
        for elevate, restore in (
            (f"ALTER ROLE {role} CREATEDB", f"ALTER ROLE {role} NOCREATEDB"),
            (f"GRANT pg_monitor TO {role}", f"REVOKE pg_monitor FROM {role}"),
        ):
            with engine.begin() as connection:
                connection.exec_driver_sql(elevate)
            with pytest.raises(AppRoleError, match="another name"):
                sync_app_role(engine, role=app_role.name, password="unused")
            with engine.begin() as connection:
                connection.exec_driver_sql(restore)
    finally:
        engine.dispose()
    # The refusals changed nothing: the password still works.
    with _connect(app_role.url()) as connection:
        connection.execute(text("SELECT 1"))


@pytest.fixture
def legacy_dataset(
    app_role: AppRole, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> DatasetCreate:
    """Insert a dataset row without a content hash, as old catalogs hold.

    Args:
        app_role: App role of the throwaway database, which the owner fills.
        tmp_path: Directory for the dataset files.
        monkeypatch: Allows a dataset root outside ``datasets/``.

    Returns:
        A payload that registers the same dataset again.
    """
    monkeypatch.setenv("DATASETS_ALLOW_ANY_ROOT", "true")
    root = tmp_path / "legacy"
    root.mkdir()
    (root / "a.txt").write_text("one")
    with _connect(app_role.owner_url) as connection:
        connection.execute(
            text(
                "INSERT INTO datasets (id, slug, version, display_name, format, "
                "root_uri, split_default, created_at, updated_at) VALUES "
                "(gen_random_uuid(), 'legacy', '1', 'Legacy', 'image_folder', "
                ":root, 'train', now(), now())"
            ),
            {"root": str(root)},
        )
    return DatasetCreate(
        slug="legacy",
        display_name="Legacy",
        format="image_folder",
        root_uri=str(root),
    )


def test_only_the_owner_can_fill_in_a_missing_dataset_hash(
    app_role: AppRole, legacy_dataset: DatasetCreate
) -> None:
    settings = DatabaseSettings(enabled=True, url=app_role.url())
    with get_session(settings) as session:
        with pytest.raises(DatasetOwnerRequiredError, match="legacy@1.*owner"):
            create_dataset_with_status(session, legacy_dataset)

    owner = DatabaseSettings(enabled=True, url=app_role.owner_url)
    with get_session(owner) as session:
        result = create_dataset_with_status(session, legacy_dataset)
        assert result.created is False
        assert result.row.content_hash
        # The guards are back after the rewrite.
        with pytest.raises(DatabaseError, match="immutable"):
            session.execute(text("DELETE FROM datasets"))

    # With the hash in place, the app role can register it again.
    with get_session(settings) as session:
        assert create_dataset_with_status(session, legacy_dataset).created is False


def test_api_explains_a_dataset_that_needs_the_owner(
    make_client: ClientFactory, app_role: AppRole, legacy_dataset: DatasetCreate
) -> None:
    client = make_client(
        **{ENV_DATABASE_URL: app_role.url(), ENV_MIGRATE_ON_STARTUP: "false"}
    )
    response = client.post(
        "/api/v1/catalog/datasets", json=legacy_dataset.model_dump(mode="json")
    )
    assert response.status_code == 422, response.text
    assert "legacy@1" in response.text


def test_schema_check_only_reads(empty_postgres_db: str) -> None:
    settings = DatabaseSettings(enabled=True, url=empty_postgres_db)
    with pytest.raises(SchemaRevisionError) as error:
        require_schema_at_head(settings)
    reset_engine()
    for part in ("revision none", current_head_revision(), MIGRATE_COMMAND):
        assert part in str(error.value)
    with _connect(empty_postgres_db) as connection:
        tables = connection.execute(
            text("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
        ).scalar_one()
    assert tables == 0
