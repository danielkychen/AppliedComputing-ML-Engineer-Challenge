"""Tests for immutable, content-addressed dataset versions."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from models.db.dataset_manifest import compute_dataset_content_hash
from models.db.repositories.datasets import (
    DatasetImmutableError,
    DatasetNotFoundError,
    create_dataset,
    delete_dataset,
    get_dataset_by_id,
    list_datasets,
    update_dataset,
)
from models.db.seed import seed_default_datasets
from models.db.session import get_engine, get_session
from models.db.tables.datasets import DatasetCreate


def _payload(root: Path, slug: str = "folder_ds") -> DatasetCreate:
    return DatasetCreate(
        slug=slug,
        display_name=slug,
        format="image_folder",
        root_uri=str(root),
        num_classes=2,
    )


def test_manifest_hash_changes_with_bytes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    (root / "a.txt").write_text("one")
    first = compute_dataset_content_hash(root)
    (root / "a.txt").write_text("two")
    second = compute_dataset_content_hash(root)
    assert first != second
    missing = compute_dataset_content_hash(tmp_path / "nope")
    assert missing != first


def test_reregister_identical_content_reuses_version(catalog_db: Path) -> None:
    root = catalog_db / "same"
    root.mkdir()
    (root / "x.bin").write_bytes(b"abc")
    with get_session() as session:
        first = create_dataset(session, _payload(root))
        second = create_dataset(session, _payload(root))
        assert first.id == second.id
        assert first.version == "1"
        assert first.content_hash == compute_dataset_content_hash(root)
        assert len(list_datasets(session, slug="folder_ds")) == 1


def test_changed_content_creates_next_version(catalog_db: Path) -> None:
    root = catalog_db / "changed"
    root.mkdir()
    (root / "x.bin").write_bytes(b"v1")
    with get_session() as session:
        first = create_dataset(session, _payload(root, slug="evolve"))
        (root / "x.bin").write_bytes(b"v2")
        second = create_dataset(session, _payload(root, slug="evolve"))
        assert second.id != first.id
        assert second.version == "2"
        assert second.content_hash != first.content_hash
        kept = get_dataset_by_id(session, first.id)
        assert kept.version == "1"
        assert kept.root_uri == first.root_uri


def test_dataset_update_and_delete_are_rejected(catalog_db: Path) -> None:
    root = catalog_db / "locked"
    root.mkdir()
    with get_session() as session:
        row = create_dataset(session, _payload(root, slug="locked"))
        row.notes = "mutated"
        with pytest.raises(DatasetImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        loaded = get_dataset_by_id(session, row.id)
        session.delete(loaded)
        with pytest.raises(DatasetImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        assert get_dataset_by_id(session, row.id).id == row.id

    with pytest.raises(DatasetImmutableError, match="cannot be updated"):
        update_dataset()
    with pytest.raises(DatasetImmutableError, match="cannot be deleted"):
        delete_dataset()

    engine = get_engine()
    with engine.begin() as conn:
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("UPDATE datasets SET notes = 'x'"))
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("DELETE FROM datasets"))


def test_seed_changed_content_creates_new_version(catalog_db: Path) -> None:
    with get_session() as session:
        first = seed_default_datasets(session, require_exists=False, base=catalog_db)
        cifar = next(row for row in first if row.slug == "cifar100")
        cifar_id = cifar.id
        root = Path(cifar.root_uri)
    root.mkdir(parents=True, exist_ok=True)
    (root / "marker.bin").write_bytes(b"new-bytes")
    with get_session() as session:
        second = seed_default_datasets(session, require_exists=False, base=catalog_db)
        cifar_v2 = next(row for row in second if row.slug == "cifar100")
        assert cifar_v2.id != cifar_id
        assert cifar_v2.version == "2"
        versions = list_datasets(session, slug="cifar100")
        assert {row.version for row in versions} == {"1", "2"}


def test_get_missing_dataset_still_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(DatasetNotFoundError):
            get_dataset_by_id(session, uuid4())
