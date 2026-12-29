"""Copy one model and its lineage from one catalog to another.

``python -m models.db.transfer export`` writes a JSON document with the model
behind a serving bundle and the rows that explain it: datasets, files, training
runs (with the runs they reproduce), later jobs and evaluations. ``import``
adds that document to the catalog that ``DATABASE_URL`` points at, in one
transaction, and leaves every other row alone. ``make prod-transfer`` runs both.

The document holds catalog rows only. Predictions are never read, and an export
that would contain something shaped like a credential is refused.

The ml-api image runs the import, so this module may use only ``models.db``,
``models.serving_metadata`` and ``models.similarity.index``.
"""

from __future__ import annotations

import argparse
import json
import re
import reprlib
import sys
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, SQLModel, col, select

from models.db.repositories.datasets import (
    DatasetNotFoundError,
    get_dataset_by_id,
    get_dataset_by_slug_version,
)
from models.db.repositories.evaluations import require_passing_evaluation
from models.db.repositories.files import (
    CatalogFileNotFoundError,
    get_file,
    get_file_by_kind_sha256,
)
from models.db.repositories.job_runs import job_matches_model
from models.db.repositories.models import (
    find_model_for_checkpoint,
    get_model_by_id,
    set_alias,
)
from models.db.repositories.training_runs import get_training_run
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.datasets import Dataset, DatasetFormat, DatasetRead
from models.db.tables.evaluations import Evaluation, EvaluationRead, EvaluationStage
from models.db.tables.files import CatalogFile, CatalogFileRead, FileKind
from models.db.tables.job_runs import JobRun, JobRunRead, JobRunStage, JobRunStatus
from models.db.tables.models import (
    ModelAlias,
    ModelRecord,
    ModelRecordRead,
    ModelStatus,
    ModelType,
)
from models.db.tables.training_runs import (
    TrainingRun,
    TrainingRunRead,
    TrainingRunStatus,
)
from models.serving_metadata import METADATA_NAME, validate_metadata
from models.similarity.index import INDEX_MANIFEST_NAME

FORMAT_VERSION = 1
PRODUCTION_READY = "production_ready"

_SECRET_WORDS = (
    r"(?:password|passwd|secret|token|credential|"
    r"(?:api|access|account|private)[_-]?key)s?"
)
_SECRET_KEY_RE = re.compile(rf"{_SECRET_WORDS}$", re.IGNORECASE)
# User info in a URL, or a secret-looking parameter in a URL or connection
# string. Values already masked with asterisks are fine.
_SECRET_TEXT_RE = re.compile(
    r"://(?![^/\s@]*:\*+@)[^/\s@]+@"
    rf"|(?:{_SECRET_WORDS}|signature|[?&]sig)=[^&;\s*]",
    re.IGNORECASE,
)
# Keeps whole ids, hashes and paths in messages, but not whole configs.
_brief = reprlib.Repr(maxstring=200, maxother=100).repr


class TransferError(ValueError):
    """Raised when a model can't be exported or imported."""


class TransferConflictError(TransferError):
    """Raised when the target catalog holds different data for the same row."""


class _TransferRow(SQLModel):
    """One catalog row in a transfer document.

    Subclasses add the fields of a table's read schema. Unknown keys and
    wrongly typed values are rejected, and timestamps are normalised to UTC so
    that rows from different databases compare equal.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    # SQLModel's ``__init__`` gets nested JSON as plain Python values, where
    # strict mode rejects ids and timestamps written as strings. Pydantic's
    # own keeps the JSON rules.
    __init__ = BaseModel.__init__

    table: ClassVar[type[SQLModel]]
    # Fields that may differ between two catalogs that hold the same row.
    mutable: ClassVar[frozenset[str]] = frozenset()

    @field_validator("*")
    @classmethod
    def _as_utc(cls, value: Any) -> Any:
        if not isinstance(value, datetime):
            return value
        if value.tzinfo is None:  # SQLite drops the time zone.
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @classmethod
    def from_row(cls, row: SQLModel) -> Self:
        """Return the transfer form of a catalog row."""
        return cls.model_validate({name: getattr(row, name) for name in cls.names()})

    @classmethod
    def names(cls) -> list[str]:
        """Return the field names, which are the table's column names."""
        return list(cls.model_fields)

    @classmethod
    def label(cls) -> str:
        """Return the table name, for messages."""
        return str(cls.table.__tablename__)

    def references(self) -> dict[str, tuple[str, uuid.UUID]]:
        """Return the foreign keys that are set.

        Returns:
            Field name → (referenced table, referenced id).
        """
        return {
            column.name: (key.column.table.name, value)
            for column in self.table.__table__.columns
            for key in column.foreign_keys
            if (value := getattr(self, column.name)) is not None
        }

    def listed_file_ids(self) -> set[uuid.UUID]:
        """Return file ids held inside JSON columns, which have no foreign key."""
        return set()

    def with_ids(self, ids: Mapping[uuid.UUID, uuid.UUID]) -> Self:
        """Return a copy that points at the ids the target catalog uses."""
        return self.model_copy(
            update={
                name: ids.get(value, value)
                for name, (_, value) in self.references().items()
            }
        )

    def find(self, session: Session) -> SQLModel | None:
        """Return the target catalog's version of this row, if it has one."""
        return session.get(self.table, self.id)

    def differences(self, stored: SQLModel) -> dict[str, tuple[Any, Any]]:
        """Return the fixed fields on which a stored row disagrees.

        Args:
            stored: The target catalog's version of this row.

        Returns:
            Field name → (stored value, transferred value).
        """
        current = type(self).from_row(stored)
        return {
            name: (getattr(current, name), getattr(self, name))
            for name in self.names()
            if name not in self.mutable
            and getattr(current, name) != getattr(self, name)
        }


class DatasetRow(_TransferRow, DatasetRead):
    """A dataset version, matched on ``(slug, version)``."""

    table: ClassVar[type[SQLModel]] = Dataset

    format: DatasetFormat

    def find(self, session: Session) -> SQLModel | None:
        """Return the target's dataset with the same slug and version."""
        try:
            return get_dataset_by_slug_version(session, self.slug, self.version)
        except DatasetNotFoundError:
            return None

    def differences(self, stored: SQLModel) -> dict[str, tuple[Any, Any]]:
        """Compare the content only: paths and notes may differ per catalog."""
        if stored.content_hash == self.content_hash:
            return {}
        return {"content_hash": (stored.content_hash, self.content_hash)}


class FileRow(_TransferRow, CatalogFileRead):
    """A hashed file, matched on ``(kind, sha256)``."""

    table: ClassVar[type[SQLModel]] = CatalogFile

    kind: FileKind

    def find(self, session: Session) -> SQLModel | None:
        """Return the target's file with the same kind and content."""
        try:
            return get_file_by_kind_sha256(session, self.kind, self.sha256)
        except CatalogFileNotFoundError:
            return None

    def differences(self, stored: SQLModel) -> dict[str, tuple[Any, Any]]:
        """Return nothing: rows with the same hash describe the same bytes."""
        return {}


class ModelRow(_TransferRow, ModelRecordRead):
    """The transferred model. ``alias`` is the alias the import should set."""

    table: ClassVar[type[SQLModel]] = ModelRecord
    mutable: ClassVar[frozenset[str]] = frozenset({"alias", "status", "updated_at"})

    model_type: ModelType
    status: ModelStatus
    alias: ModelAlias | None


class _RunRow(_TransferRow):
    """Shared behaviour of training runs and later jobs.

    A run may name a model that isn't being transferred, for example the
    earlier model that a reproduced run started from.
    """

    mutable: ClassVar[frozenset[str]] = frozenset({"updated_at"})


class TrainingRunRow(_RunRow, TrainingRunRead):
    """A training run."""

    table: ClassVar[type[SQLModel]] = TrainingRun

    status: TrainingRunStatus


class JobRunRow(_RunRow, JobRunRead):
    """A later job: optimize, validate, A/B test, drift and so on."""

    table: ClassVar[type[SQLModel]] = JobRun

    stage: JobRunStage
    status: JobRunStatus

    def listed_file_ids(self) -> set[uuid.UUID]:
        """Return the file ids of the job's artifacts."""
        return {
            uuid.UUID(record["file_id"])
            for record in self.artifact_hashes or []
            if record.get("file_id")
        }

    def with_ids(self, ids: Mapping[uuid.UUID, uuid.UUID]) -> Self:
        """Return a copy that points at the ids the target catalog uses."""
        row = super().with_ids(ids)
        if row.artifact_hashes is None:
            return row
        return row.model_copy(
            update={
                "artifact_hashes": [
                    {**record, "file_id": _mapped(record["file_id"], ids)}
                    if record.get("file_id")
                    else record
                    for record in row.artifact_hashes
                ]
            }
        )


class EvaluationRow(_TransferRow, EvaluationRead):
    """A release-gate result."""

    table: ClassVar[type[SQLModel]] = Evaluation

    stage: EvaluationStage

    def listed_file_ids(self) -> set[uuid.UUID]:
        """Return the file ids of the evaluation's reports."""
        return {uuid.UUID(value) for value in self.report_file_ids or []}

    def with_ids(self, ids: Mapping[uuid.UUID, uuid.UUID]) -> Self:
        """Return a copy that points at the ids the target catalog uses."""
        row = super().with_ids(ids)
        if row.report_file_ids is None:
            return row
        return row.model_copy(
            update={
                "report_file_ids": [
                    _mapped(value, ids) for value in row.report_file_ids
                ]
            }
        )


def _mapped(value: str, ids: Mapping[uuid.UUID, uuid.UUID]) -> str:
    """Return the target catalog's id for an id stored as text."""
    file_id = uuid.UUID(value)
    return str(ids.get(file_id, file_id))


class ModelTransfer(BaseModel):
    """One model and the catalog rows that explain it."""

    # Errors name the field but not its value, which could be sensitive.
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    format_version: Literal[1]
    model: ModelRow
    datasets: list[DatasetRow]
    files: list[FileRow]
    training_runs: list[TrainingRunRow]
    job_runs: list[JobRunRow]
    evaluations: list[EvaluationRow]

    def rows(self) -> Iterator[_TransferRow]:
        """Yield every row after the rows it refers to."""
        yield from self.datasets
        yield from self.files
        yield self.model
        yield from self.training_runs
        yield from self.job_runs
        yield from self.evaluations

    @model_validator(mode="after")
    def _is_self_contained(self) -> Self:
        """Check that every reference points at an earlier row of the document."""
        seen: set[uuid.UUID] = set()
        for row in self.rows():
            if row.id in seen:
                raise ValueError(f"{row.label()} {row.id}: duplicate id")
            required = {value for _, value in row.references().values()}
            if isinstance(row, _RunRow):
                required.discard(row.model_id)
            missing = (required | row.listed_file_ids()) - seen
            if missing:
                raise ValueError(
                    f"{row.label()} {row.id}: refers to rows that are not listed "
                    f"before it: {', '.join(sorted(map(str, missing)))}"
                )
            seen.add(row.id)
        return self


@dataclass
class ImportResult:
    """What an import changed, or would change in a dry run."""

    model: str
    alias: str | None
    inserted: Counter[str] = field(default_factory=Counter)
    reused: Counter[str] = field(default_factory=Counter)
    unlinked: list[str] = field(default_factory=list)


# --- Export ---------------------------------------------------------------


@dataclass(frozen=True)
class BundleModel:
    """The catalog model behind a serving bundle."""

    model_id: str
    carries_alias: bool


def read_bundle_model(bundle_dir: Path) -> BundleModel:
    """Return the catalog model a serving bundle was built from.

    A similarity index names the model that embeds its images. The index
    doesn't serve that model, so it doesn't carry the model's alias: moving
    ``production_ready`` to a model whose own bundle may not be deployed would
    be wrong.

    Args:
        bundle_dir: ``<bundles>/<name>/<version>`` directory.

    Returns:
        The model id, and whether the transfer should set the model's alias.

    Raises:
        TransferError: The directory holds no valid bundle manifest.
    """
    metadata_path = bundle_dir / METADATA_NAME
    index_path = bundle_dir / INDEX_MANIFEST_NAME
    try:
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            validate_metadata(metadata)
            return BundleModel(metadata["model_id"], carries_alias=True)
        if index_path.is_file():
            embedder = json.loads(index_path.read_text()).get("embedder") or {}
            if not embedder.get("model_id"):
                raise TransferError(f"{index_path} has no embedder.model_id")
            return BundleModel(embedder["model_id"], carries_alias=False)
    except TransferError:
        raise
    except (AttributeError, ValueError) as exc:
        raise TransferError(f"Invalid serving bundle {bundle_dir}: {exc}") from exc
    raise TransferError(
        f"No serving bundle at {bundle_dir}: "
        f"expected {METADATA_NAME} or {INDEX_MANIFEST_NAME}"
    )


def export_model(
    session: Session, model_id: uuid.UUID | str, *, with_alias: bool = True
) -> ModelTransfer:
    """Collect one model and its lineage from the catalog.

    Later jobs are included when they succeeded, or when an evaluation of the
    model refers to them.

    Args:
        session: Open session on the source catalog.
        model_id: Catalog model id.
        with_alias: Ask the import to set the alias the model holds here.

    Returns:
        The document to import elsewhere.

    Raises:
        ModelNotFoundError: No row for ``model_id``.
        TransferError: The model is retired, or a value looks like a credential.
    """
    model = get_model_by_id(session, model_id)
    if model.status != "active":
        raise TransferError(f"Model {model.name} ({model.id}) is {model.status}")
    evaluations = session.exec(
        select(Evaluation)
        .where(Evaluation.model_id == model.id)
        .order_by(col(Evaluation.created_at))
    ).all()
    evaluation_jobs = {row.job_run_id for row in evaluations}
    job_runs = [
        run
        for run in session.exec(select(JobRun).order_by(col(JobRun.created_at)))
        if run.id in evaluation_jobs
        or (run.status == "succeeded" and job_matches_model(run, model))
    ]
    model_row = ModelRow.from_row(model)
    if not with_alias:
        model_row = model_row.model_copy(update={"alias": None})
    training_rows = [
        TrainingRunRow.from_row(run) for run in _training_lineage(session, model)
    ]
    job_rows = [JobRunRow.from_row(run) for run in job_runs]
    evaluation_rows = [EvaluationRow.from_row(row) for row in evaluations]

    lineage = [model_row, *training_rows, *job_rows, *evaluation_rows]
    references = [ref for row in lineage for ref in row.references().values()]
    dataset_ids = {value for table, value in references if table == DatasetRow.label()}
    file_ids = {value for table, value in references if table == FileRow.label()}
    file_ids.update(*(row.listed_file_ids() for row in lineage))

    transfer = ModelTransfer(
        format_version=FORMAT_VERSION,
        model=model_row,
        datasets=[
            DatasetRow.from_row(get_dataset_by_id(session, value))
            for value in sorted(dataset_ids)
        ],
        files=[
            FileRow.from_row(get_file(session, value)) for value in sorted(file_ids)
        ],
        training_runs=training_rows,
        job_runs=job_rows,
        evaluations=evaluation_rows,
    )
    secrets = list(_find_secrets(transfer.model_dump(mode="json")))
    if secrets:
        raise TransferError(
            "Refusing to export: these catalog values look like credentials: "
            + ", ".join(secrets)
        )
    return transfer


def _training_lineage(session: Session, model: ModelRecord) -> list[TrainingRun]:
    """Return the model's training runs, each after the runs it reproduces."""
    lineage: dict[uuid.UUID, TrainingRun] = {}
    runs = session.exec(
        select(TrainingRun)
        .where(TrainingRun.model_id == model.id)
        .order_by(col(TrainingRun.created_at))
    ).all()
    for run in runs:
        chain = {run.id: run}
        while run.source_run_id is not None and run.source_run_id not in chain:
            run = get_training_run(session, run.source_run_id)
            chain[run.id] = run
        for ancestor in reversed(chain.values()):
            lineage.setdefault(ancestor.id, ancestor)
    return list(lineage.values())


def _find_secrets(value: Any, path: str = "") -> Iterator[str]:
    """Yield the paths of values that look like credentials, never the values."""
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(item, str) and item and _SECRET_KEY_RE.search(str(key)):
                yield here
            else:
                yield from _find_secrets(item, here)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _find_secrets(item, f"{path}[{index}]")
    elif isinstance(value, str) and _SECRET_TEXT_RE.search(value):
        yield path


# --- Import ---------------------------------------------------------------


def import_model(
    session: Session, transfer: ModelTransfer, *, dry_run: bool = False
) -> ImportResult:
    """Add a transferred model to the catalog, in one transaction.

    Rows the catalog already has are reused, so an import can be repeated.
    Files and datasets that exist under another id keep that id, and the
    transferred rows point at it.

    ``set_alias`` commits, so it runs last: its commit covers every row added
    before it, and any earlier failure rolls all of them back.

    Args:
        session: Open session on the target catalog, with nothing pending.
        transfer: Document from ``export_model``.
        dry_run: Run every check, then roll back.

    Returns:
        Counts of inserted and reused rows, and the alias that was set.

    Raises:
        TransferConflictError: The catalog holds different data for a row.
        EvaluationRequiredError: The alias is ``production_ready`` and the
            model's latest evaluation didn't pass.
        ModelAliasError: The alias changed concurrently.
    """
    model = transfer.model
    result = ImportResult(model=f"{model.name} ({model.id})", alias=model.alias)
    try:
        _add_rows(session, transfer, result)
        if model.alias:
            _check_alias(session, model)
        if dry_run:
            session.rollback()
            return result
        if model.alias:
            set_alias(session, model.id, model.alias)
        session.commit()
    except BaseException:
        session.rollback()
        raise
    return result


def _check_alias(session: Session, model: ModelRow) -> None:
    """Fail unless the target catalog may give the model its alias."""
    if get_model_by_id(session, model.id).status != "active":
        raise TransferError(f"Model {model.name} ({model.id}) is retired in the target")
    if model.alias == PRODUCTION_READY:
        require_passing_evaluation(session, model.id)


def _add_rows(session: Session, transfer: ModelTransfer, result: ImportResult) -> None:
    """Insert the rows the catalog lacks, without committing."""
    ids: dict[uuid.UUID, uuid.UUID] = {}
    for listed in transfer.rows():
        row = listed.with_ids(ids)
        if isinstance(row, _RunRow):
            row = _drop_unknown_model(session, row, result)
        stored = row.find(session)
        if stored is None:
            _check_insert(session, row)
            # Aliases move through ``set_alias``, never on insert.
            values = row.model_dump()
            if isinstance(row, ModelRow):
                values["alias"] = None
            session.add(row.table(**values))
            result.inserted[row.label()] += 1
        else:
            _reconcile(session, row, stored)
            ids[row.id] = stored.id
            result.reused[row.label()] += 1
        # Row by row, because a run may refer to the run before it.
        session.flush()


def _drop_unknown_model[RunRow: _RunRow](
    session: Session, row: RunRow, result: ImportResult
) -> RunRow:
    """Clear a run's link to a model that the target catalog doesn't have."""
    if row.model_id is None or session.get(ModelRecord, row.model_id) is not None:
        return row
    result.unlinked.append(f"{row.label()} {row.id} (model {row.model_id})")
    return row.model_copy(update={"model_id": None})


def _check_insert(session: Session, row: _TransferRow) -> None:
    """Fail when a new row would clash with an unrelated one."""
    if session.get(row.table, row.id) is not None:
        raise TransferConflictError(
            f"{row.label()} {row.id} exists in the target catalog with other content"
        )
    if isinstance(row, ModelRow) and row.registry_version:
        other = find_model_for_checkpoint(
            session, name=row.name, registry_version=row.registry_version
        )
        if other is not None:
            raise TransferConflictError(
                f"{row.name} version {row.registry_version} exists in the target "
                f"catalog as another model: id {other.id}, not {row.id}"
            )


def _reconcile(session: Session, row: _TransferRow, stored: SQLModel) -> None:
    """Accept a stored row, or fail and name what differs.

    A run is the exception. One that was still running when it was first
    transferred takes its final values, and one whose model arrives later
    gets its link back.
    """
    differences = row.differences(stored)
    if isinstance(row, _RunRow):
        updates = {
            name: value
            for name, (current, value) in differences.items()
            if stored.status == "running" or (name == "model_id" and current is None)
        }
        for name, value in updates.items():
            setattr(stored, name, value)
            del differences[name]
        if updates:
            stored.updated_at = datetime.now(UTC)
            session.add(stored)
    if differences:
        details = "; ".join(
            f"{name} is {_brief(current)}, not {_brief(value)}"
            for name, (current, value) in differences.items()
        )
        raise TransferConflictError(
            f"{row.label()} {stored.id} differs in the target catalog: {details}"
        )


# --- Command line ---------------------------------------------------------


def _cmd_export(args: argparse.Namespace) -> None:
    bundle = read_bundle_model(args.bundle)
    with get_session() as session:
        transfer = export_model(
            session, bundle.model_id, with_alias=bundle.carries_alias
        )
    payload = json.dumps(transfer.model_dump(mode="json"), indent=2, allow_nan=False)
    if args.output is None:
        print(payload)
    else:
        args.output.write_text(payload + "\n")


def _cmd_import(args: argparse.Namespace) -> None:
    text = sys.stdin.read() if args.input is None else args.input.read_text()
    transfer = ModelTransfer.model_validate_json(text)
    with get_session() as session:
        result = import_model(session, transfer, dry_run=args.dry_run)
    print(f"{'Checked' if args.dry_run else 'Imported'} {result.model}")
    for action, counts in (("new", result.inserted), ("reused", result.reused)):
        listing = ", ".join(f"{count} {table}" for table, count in counts.items())
        print(f"  {action}: {listing or 'nothing'}")
    print(f"  alias: {result.alias or 'unchanged'}")
    for run in result.unlinked:
        print(f"  model link left out, not in this catalog: {run}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m models.db.transfer",
        description="Copy one model and its lineage from one catalog to another.",
    )
    commands = parser.add_subparsers(required=True)
    export = commands.add_parser(
        "export", help="Write the model behind a serving bundle as JSON."
    )
    export.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Bundle directory, for example serving/models/<name>/<version>.",
    )
    export.add_argument("--output", type=Path, help="Output file (default: stdout).")
    export.set_defaults(run=_cmd_export)
    load = commands.add_parser(
        "import", help="Add an exported model to the catalog at DATABASE_URL."
    )
    load.add_argument("--input", type=Path, help="Input file (default: stdin).")
    load.add_argument(
        "--dry-run", action="store_true", help="Check everything, change nothing."
    )
    load.set_defaults(run=_cmd_import)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ``export`` or ``import``.

    Args:
        argv: Optional CLI arguments. Defaults to ``sys.argv``.

    Returns:
        Process exit code: ``0`` on success, ``1`` on any reported error.
    """
    args = _parse_args(argv)
    try:
        if not load_database_settings().enabled:
            raise TransferError("The catalog database is disabled (DATABASE_ENABLED)")
        args.run(args)
    except SQLAlchemyError as exc:
        # The driver's message, without the statement and its parameters.
        print(f"Transfer failed: {getattr(exc, 'orig', None) or exc}", file=sys.stderr)
        return 1
    except (LookupError, OSError, ValueError) as exc:
        print(f"Transfer failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
