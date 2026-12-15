"""Baseline: wave 1 operational catalog schema.

Revision ID: 0001_wave1_catalog
Revises:
Create Date: 2026-04-15

Frozen snapshot of the wave 1 catalog (tables, indexes, CHECKs, and
immutability triggers). Later model edits must ship as new Alembic revisions —
this file does not call live ``metadata.create_all``.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_wave1_catalog"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_FILES_HEX_CHECK_SQLITE = "sha256 NOT GLOB '*[^0-9a-f]*'"
_FILES_HEX_CHECK_POSTGRES = r"sha256 ~ '^[0-9a-f]{64}$'"


def _files_hex_check_sql() -> str:
    """Return the dialect-specific ``ck_files_sha256_hex`` expression."""
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        return _FILES_HEX_CHECK_POSTGRES
    return _FILES_HEX_CHECK_SQLITE


def _install_immutability_triggers() -> None:
    """Install append-only guards on files / datasets / evaluations."""
    bind = op.get_bind()
    dialect = bind.dialect.name
    if dialect == "sqlite":
        op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_delete"))
        op.execute(
            sa.text(
                "CREATE TRIGGER files_no_update "
                "BEFORE UPDATE ON files "
                "BEGIN SELECT RAISE(ABORT, 'file catalog rows are immutable'); END"
            )
        )
        op.execute(
            sa.text(
                "CREATE TRIGGER files_no_delete "
                "BEFORE DELETE ON files "
                "BEGIN SELECT RAISE(ABORT, 'file catalog rows are immutable'); END"
            )
        )
        op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_delete"))
        op.execute(
            sa.text(
                "CREATE TRIGGER datasets_no_update "
                "BEFORE UPDATE ON datasets "
                "BEGIN SELECT RAISE(ABORT, "
                "'dataset catalog rows are immutable'); END"
            )
        )
        op.execute(
            sa.text(
                "CREATE TRIGGER datasets_no_delete "
                "BEFORE DELETE ON datasets "
                "BEGIN SELECT RAISE(ABORT, "
                "'dataset catalog rows are immutable'); END"
            )
        )
        op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_delete"))
        op.execute(
            sa.text(
                "CREATE TRIGGER evaluations_no_update "
                "BEFORE UPDATE ON evaluations "
                "BEGIN SELECT RAISE(ABORT, "
                "'evaluation catalog rows are immutable'); END"
            )
        )
        op.execute(
            sa.text(
                "CREATE TRIGGER evaluations_no_delete "
                "BEFORE DELETE ON evaluations "
                "BEGIN SELECT RAISE(ABORT, "
                "'evaluation catalog rows are immutable'); END"
            )
        )
        return
    if dialect != "postgresql":
        return
    op.execute(
        sa.text(
            "CREATE OR REPLACE FUNCTION files_forbid_mutation() "
            "RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN "
            "RAISE EXCEPTION 'file catalog rows are immutable'; "
            "END; $$"
        )
    )
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_update ON files"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_delete ON files"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_truncate ON files"))
    op.execute(
        sa.text(
            "CREATE TRIGGER files_no_update "
            "BEFORE UPDATE ON files "
            "FOR EACH ROW EXECUTE PROCEDURE files_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER files_no_delete "
            "BEFORE DELETE ON files "
            "FOR EACH ROW EXECUTE PROCEDURE files_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER files_no_truncate "
            "BEFORE TRUNCATE ON files "
            "FOR EACH STATEMENT EXECUTE PROCEDURE files_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE OR REPLACE FUNCTION datasets_forbid_mutation() "
            "RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN "
            "RAISE EXCEPTION 'dataset catalog rows are immutable'; "
            "END; $$"
        )
    )
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_update ON datasets"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_delete ON datasets"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_truncate ON datasets"))
    op.execute(
        sa.text(
            "CREATE TRIGGER datasets_no_update "
            "BEFORE UPDATE ON datasets "
            "FOR EACH ROW EXECUTE PROCEDURE datasets_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER datasets_no_delete "
            "BEFORE DELETE ON datasets "
            "FOR EACH ROW EXECUTE PROCEDURE datasets_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER datasets_no_truncate "
            "BEFORE TRUNCATE ON datasets "
            "FOR EACH STATEMENT EXECUTE PROCEDURE datasets_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE OR REPLACE FUNCTION evaluations_forbid_mutation() "
            "RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN "
            "RAISE EXCEPTION 'evaluation catalog rows are immutable'; "
            "END; $$"
        )
    )
    op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_update ON evaluations"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_delete ON evaluations"))
    op.execute(
        sa.text("DROP TRIGGER IF EXISTS evaluations_no_truncate ON evaluations")
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER evaluations_no_update "
            "BEFORE UPDATE ON evaluations "
            "FOR EACH ROW EXECUTE PROCEDURE evaluations_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER evaluations_no_delete "
            "BEFORE DELETE ON evaluations "
            "FOR EACH ROW EXECUTE PROCEDURE evaluations_forbid_mutation()"
        )
    )
    op.execute(
        sa.text(
            "CREATE TRIGGER evaluations_no_truncate "
            "BEFORE TRUNCATE ON evaluations "
            "FOR EACH STATEMENT EXECUTE PROCEDURE "
            "evaluations_forbid_mutation()"
        )
    )


def _drop_immutability_triggers() -> None:
    """Remove append-only guards before dropping tables."""
    bind = op.get_bind()
    dialect = bind.dialect.name
    if dialect == "sqlite":
        op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_delete"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_delete"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_delete"))
        return
    if dialect != "postgresql":
        return
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_update ON files"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_delete ON files"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS files_no_truncate ON files"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_update ON datasets"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_delete ON datasets"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS datasets_no_truncate ON datasets"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_update ON evaluations"))
    op.execute(sa.text("DROP TRIGGER IF EXISTS evaluations_no_delete ON evaluations"))
    op.execute(
        sa.text("DROP TRIGGER IF EXISTS evaluations_no_truncate ON evaluations")
    )
    op.execute(sa.text("DROP FUNCTION IF EXISTS files_forbid_mutation()"))
    op.execute(sa.text("DROP FUNCTION IF EXISTS datasets_forbid_mutation()"))
    op.execute(sa.text("DROP FUNCTION IF EXISTS evaluations_forbid_mutation()"))


def upgrade() -> None:
    """Create the frozen wave 1 catalog and install dialect guards."""
    op.create_table(
        "datasets",
        sa.Column("slug", sa.String(length=128), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=256), nullable=False),
        sa.Column("format", sa.String(length=64), nullable=False),
        sa.Column("root_uri", sa.String(length=2048), nullable=False),
        sa.Column("split_default", sa.String(length=64), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=True),
        sa.Column("num_classes", sa.Integer(), nullable=True),
        sa.Column("notes", sa.String(length=4096), nullable=True),
        sa.Column("created_by", sa.String(length=128), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug", "version", name="uq_datasets_slug_version"),
    )
    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_datasets_slug"), ["slug"], unique=False
        )

    op.create_table(
        "files",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("uri", sa.String(length=2048), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "kind IN ('export', 'job_config', 'manifest', 'recipe', 'report', "
            "'resolved_config', 'training_config', 'weights')",
            name="ck_files_kind",
        ),
        sa.CheckConstraint(
            "length(sha256) = 64 AND sha256 = lower(sha256)",
            name="ck_files_sha256",
        ),
        sa.CheckConstraint(_files_hex_check_sql(), name="ck_files_sha256_hex"),
        sa.CheckConstraint("size_bytes >= 0", name="ck_files_size_bytes"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("kind", "sha256", name="uq_files_kind_sha256"),
    )
    with op.batch_alter_table("files", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_files_kind"), ["kind"], unique=False)
        batch_op.create_index(
            batch_op.f("ix_files_sha256"), ["sha256"], unique=False
        )

    op.create_table(
        "model_records",
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("model_type", sa.String(length=64), nullable=False),
        sa.Column("architecture", sa.String(length=128), nullable=True),
        sa.Column("variant", sa.String(length=128), nullable=True),
        sa.Column("artifact_uri", sa.String(length=2048), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("alias", sa.String(length=64), nullable=True),
        sa.Column("stage", sa.String(length=64), nullable=True),
        sa.Column("dataset_id", sa.Uuid(), nullable=True),
        sa.Column("artifact_file_id", sa.Uuid(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=128), nullable=True),
        sa.Column("mlflow_model_uri", sa.String(length=512), nullable=True),
        sa.Column("registry_version", sa.String(length=64), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["artifact_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("model_records", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_model_records_name"), ["name"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_model_records_status"), ["status"], unique=False
        )
        batch_op.create_index(
            "uq_model_records_name_alias",
            ["name", "alias"],
            unique=True,
            sqlite_where=sa.text("alias IS NOT NULL"),
            postgresql_where=sa.text("alias IS NOT NULL"),
        )

    op.create_table(
        "job_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("config_file_id", sa.Uuid(), nullable=False),
        sa.Column("resolved_config_file_id", sa.Uuid(), nullable=True),
        sa.Column("resolved_config", sa.JSON(), nullable=True),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.Uuid(), nullable=True),
        sa.Column("dataset_hash", sa.String(length=64), nullable=True),
        sa.Column("recipe_file_id", sa.Uuid(), nullable=True),
        sa.Column("recipe_hash", sa.String(length=64), nullable=True),
        sa.Column("data_yaml_file_id", sa.Uuid(), nullable=True),
        sa.Column("data_yaml_hash", sa.String(length=64), nullable=True),
        sa.Column("git_sha", sa.String(length=64), nullable=True),
        sa.Column("git_dirty", sa.Boolean(), nullable=False),
        sa.Column("reproducible", sa.Boolean(), nullable=False),
        sa.Column("artifact_hashes", sa.JSON(), nullable=True),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=128), nullable=True),
        sa.Column("model_id", sa.Uuid(), nullable=True),
        sa.Column("error", sa.String(length=16384), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "stage IN ('ab_test', 'drift', 'optimize', 'regression', 'validate')",
            name="ck_job_runs_stage",
        ),
        sa.CheckConstraint(
            "status IN ('failed', 'running', 'succeeded')",
            name="ck_job_runs_status",
        ),
        sa.ForeignKeyConstraint(["config_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["data_yaml_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["model_id"], ["model_records.id"]),
        sa.ForeignKeyConstraint(["recipe_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["resolved_config_file_id"], ["files.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("job_runs", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_job_runs_config_file_id"),
            ["config_file_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_job_runs_config_hash"), ["config_hash"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_job_runs_stage"), ["stage"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_job_runs_status"), ["status"], unique=False
        )

    op.create_table(
        "predictions",
        sa.Column("model_id", sa.Uuid(), nullable=True),
        sa.Column("model_uri", sa.String(length=512), nullable=True),
        sa.Column("model_name", sa.String(length=256), nullable=True),
        sa.Column("artifact_uri", sa.String(length=2048), nullable=True),
        sa.Column("dataset_id", sa.Uuid(), nullable=True),
        sa.Column("request_id", sa.String(length=128), nullable=True),
        sa.Column("job_id", sa.String(length=128), nullable=True),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("input_uri", sa.String(length=2048), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("prediction", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["model_id"], ["model_records.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("predictions", schema=None) as batch_op:
        batch_op.create_index(
            "ix_predictions_model_created",
            ["model_id", "created_at"],
            unique=False,
        )
        batch_op.create_index(
            "ix_predictions_model_uri_created",
            ["model_uri", "created_at"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_predictions_request_id"), ["request_id"], unique=False
        )
        batch_op.create_index(
            "uq_predictions_model_idempotency_key",
            ["model_id", "idempotency_key"],
            unique=True,
            sqlite_where=sa.text(
                "idempotency_key IS NOT NULL AND model_id IS NOT NULL"
            ),
            postgresql_where=sa.text(
                "idempotency_key IS NOT NULL AND model_id IS NOT NULL"
            ),
        )
        batch_op.create_index(
            "uq_predictions_request_model",
            ["request_id", "model_id"],
            unique=True,
            sqlite_where=sa.text(
                "request_id IS NOT NULL AND model_id IS NOT NULL"
            ),
            postgresql_where=sa.text(
                "request_id IS NOT NULL AND model_id IS NOT NULL"
            ),
        )

    op.create_table(
        "training_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("config_file_id", sa.Uuid(), nullable=False),
        sa.Column("resolved_config_file_id", sa.Uuid(), nullable=True),
        sa.Column("resolved_config", sa.JSON(), nullable=True),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("train_dataset_id", sa.Uuid(), nullable=True),
        sa.Column("val_dataset_id", sa.Uuid(), nullable=True),
        sa.Column("train_dataset_hash", sa.String(length=64), nullable=True),
        sa.Column("val_dataset_hash", sa.String(length=64), nullable=True),
        sa.Column("recipe_file_id", sa.Uuid(), nullable=True),
        sa.Column("recipe_hash", sa.String(length=64), nullable=True),
        sa.Column("data_yaml_file_id", sa.Uuid(), nullable=True),
        sa.Column("data_yaml_hash", sa.String(length=64), nullable=True),
        sa.Column("git_sha", sa.String(length=64), nullable=True),
        sa.Column("git_dirty", sa.Boolean(), nullable=False),
        sa.Column("reproducible", sa.Boolean(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=128), nullable=True),
        sa.Column("model_id", sa.Uuid(), nullable=True),
        sa.Column("artifact_file_id", sa.Uuid(), nullable=True),
        sa.Column("error", sa.String(length=16384), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('failed', 'running', 'succeeded')",
            name="ck_training_runs_status",
        ),
        sa.ForeignKeyConstraint(["artifact_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["config_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["data_yaml_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["model_id"], ["model_records.id"]),
        sa.ForeignKeyConstraint(["recipe_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["resolved_config_file_id"], ["files.id"]),
        sa.ForeignKeyConstraint(["train_dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["val_dataset_id"], ["datasets.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("training_runs", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_training_runs_config_file_id"),
            ["config_file_id"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_training_runs_config_hash"),
            ["config_hash"],
            unique=False,
        )
        batch_op.create_index(
            batch_op.f("ix_training_runs_status"), ["status"], unique=False
        )

    op.create_table(
        "evaluations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("model_id", sa.Uuid(), nullable=False),
        sa.Column("dataset_id", sa.Uuid(), nullable=True),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=True),
        sa.Column("report_file_ids", sa.JSON(), nullable=True),
        sa.Column("job_run_id", sa.Uuid(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "stage IN ('ab_test', 'validate')",
            name="ck_evaluations_stage",
        ),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"]),
        sa.ForeignKeyConstraint(["job_run_id"], ["job_runs.id"]),
        sa.ForeignKeyConstraint(["model_id"], ["model_records.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("evaluations", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_evaluations_dataset_id"), ["dataset_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_evaluations_model_id"), ["model_id"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_evaluations_passed"), ["passed"], unique=False
        )
        batch_op.create_index(
            batch_op.f("ix_evaluations_stage"), ["stage"], unique=False
        )

    _install_immutability_triggers()


def downgrade() -> None:
    """Drop wave 1 catalog tables and immutability triggers."""
    _drop_immutability_triggers()

    with op.batch_alter_table("evaluations", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_evaluations_stage"))
        batch_op.drop_index(batch_op.f("ix_evaluations_passed"))
        batch_op.drop_index(batch_op.f("ix_evaluations_model_id"))
        batch_op.drop_index(batch_op.f("ix_evaluations_dataset_id"))
    op.drop_table("evaluations")

    with op.batch_alter_table("training_runs", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_training_runs_status"))
        batch_op.drop_index(batch_op.f("ix_training_runs_config_hash"))
        batch_op.drop_index(batch_op.f("ix_training_runs_config_file_id"))
    op.drop_table("training_runs")

    with op.batch_alter_table("predictions", schema=None) as batch_op:
        batch_op.drop_index(
            "uq_predictions_request_model",
            sqlite_where=sa.text(
                "request_id IS NOT NULL AND model_id IS NOT NULL"
            ),
            postgresql_where=sa.text(
                "request_id IS NOT NULL AND model_id IS NOT NULL"
            ),
        )
        batch_op.drop_index(
            "uq_predictions_model_idempotency_key",
            sqlite_where=sa.text(
                "idempotency_key IS NOT NULL AND model_id IS NOT NULL"
            ),
            postgresql_where=sa.text(
                "idempotency_key IS NOT NULL AND model_id IS NOT NULL"
            ),
        )
        batch_op.drop_index(batch_op.f("ix_predictions_request_id"))
        batch_op.drop_index("ix_predictions_model_uri_created")
        batch_op.drop_index("ix_predictions_model_created")
    op.drop_table("predictions")

    with op.batch_alter_table("job_runs", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_job_runs_status"))
        batch_op.drop_index(batch_op.f("ix_job_runs_stage"))
        batch_op.drop_index(batch_op.f("ix_job_runs_config_hash"))
        batch_op.drop_index(batch_op.f("ix_job_runs_config_file_id"))
    op.drop_table("job_runs")

    with op.batch_alter_table("model_records", schema=None) as batch_op:
        batch_op.drop_index(
            "uq_model_records_name_alias",
            sqlite_where=sa.text("alias IS NOT NULL"),
            postgresql_where=sa.text("alias IS NOT NULL"),
        )
        batch_op.drop_index(batch_op.f("ix_model_records_status"))
        batch_op.drop_index(batch_op.f("ix_model_records_name"))
    op.drop_table("model_records")

    with op.batch_alter_table("files", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_files_sha256"))
        batch_op.drop_index(batch_op.f("ix_files_kind"))
    op.drop_table("files")

    with op.batch_alter_table("datasets", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_datasets_slug"))
    op.drop_table("datasets")
