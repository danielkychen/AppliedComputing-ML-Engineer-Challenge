"""Tests for dataset catalog repository, seed, CLI, and API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from models.dataset_cli import main as dataset_cli_main
from models.db.repositories.datasets import (
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.seed import seed_default_datasets
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    load_database_settings,
)
from models.db.tables.datasets import DatasetCreate
from models.db.uris import assert_allowed_dataset_root, default_datasets_root


@pytest.fixture
def catalog_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the catalog at an isolated SQLite file and create tables."""
    db_path = tmp_path / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{db_path}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    init_db(load_database_settings())
    yield tmp_path
    reset_engine()


def test_create_dataset_stores_absolute_root(catalog_db: Path) -> None:
    root = catalog_db / "data" / "cifar"
    root.mkdir(parents=True)
    payload = DatasetCreate(
        slug="cifar100",
        version="1",
        display_name="CIFAR-100",
        format="cifar100",
        root_uri=str(root),
        num_classes=100,
    )
    with get_session() as session:
        row = create_dataset(session, payload)
        assert Path(row.root_uri).is_absolute()
        assert row.root_uri == str(root.resolve())
        assert row.id is not None


def test_create_dataset_rejects_duplicate(catalog_db: Path) -> None:
    root = catalog_db / "ds"
    root.mkdir()
    payload = DatasetCreate(
        slug="tiny_imagenet",
        display_name="Tiny",
        format="tiny_imagenet",
        root_uri=str(root),
        num_classes=200,
    )
    with get_session() as session:
        first = create_dataset(session, payload)
        second = create_dataset(session, payload)
        assert first.id == second.id
        assert first.content_hash
        assert first.version == "1"


def test_create_dataset_rejects_bad_format(catalog_db: Path) -> None:
    payload = DatasetCreate(
        slug="x",
        display_name="x",
        format="not_a_format",
        root_uri=str(catalog_db),
    )
    with get_session() as session:
        with pytest.raises(ValueError, match="Unsupported dataset format"):
            create_dataset(session, payload)


def test_create_dataset_normalizes_file_uri(catalog_db: Path) -> None:
    root = catalog_db / "data" / "file_uri"
    root.mkdir(parents=True)
    payload = DatasetCreate(
        slug="cifar100",
        display_name="CIFAR-100",
        format="cifar100",
        root_uri=root.resolve().as_uri(),
        num_classes=100,
    )
    with get_session() as session:
        row = create_dataset(session, payload)
        assert row.root_uri == str(root.resolve())
        assert Path(row.root_uri).exists()


@pytest.mark.parametrize("field", ["slug", "display_name"])
def test_dataset_create_rejects_whitespace_only_names(field: str) -> None:
    kwargs = {
        "slug": "ok",
        "display_name": "Ok",
        "format": "cifar100",
        "root_uri": "/tmp/data",
        field: "   ",
    }
    with pytest.raises(ValidationError):
        DatasetCreate(**kwargs)


def test_get_and_list_datasets(catalog_db: Path) -> None:
    root = catalog_db / "r"
    root.mkdir()
    with get_session() as session:
        created = create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                display_name="CIFAR",
                format="cifar100",
                root_uri=str(root),
                version="2",
            ),
        )
        by_id = get_dataset_by_id(session, created.id)
        by_slug = get_dataset_by_slug_version(session, "cifar100", "2")
        assert by_id.id == created.id
        assert by_slug.id == created.id
        rows = list_datasets(session, slug="cifar100")
        assert len(rows) == 1


def test_get_missing_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(DatasetNotFoundError):
            get_dataset_by_slug_version(session, "missing", "1")


def test_seed_default_datasets_idempotent(catalog_db: Path) -> None:
    from tests.models.conftest import ensure_default_dataset_roots

    ensure_default_dataset_roots(catalog_db)
    with get_session() as session:
        first = seed_default_datasets(session, require_exists=True, base=catalog_db)
        second = seed_default_datasets(session, require_exists=True, base=catalog_db)
    assert len(first) == 4
    assert {r.slug for r in first} == {
        "cifar100",
        "cifar100_test",
        "tiny_imagenet",
        "coco_sample",
    }
    assert {r.id for r in first} == {r.id for r in second}
    assert all(Path(r.root_uri).is_absolute() for r in first)
    from models.db.seed import CIFAR100_DATASET_ID, COCO_SAMPLE_DATASET_ID

    by_slug = {r.slug: r.id for r in first}
    assert by_slug["cifar100"] == CIFAR100_DATASET_ID
    assert by_slug["coco_sample"] == COCO_SAMPLE_DATASET_ID


def test_seed_rewrites_legacy_uuid_when_unreferenced(catalog_db: Path) -> None:
    from uuid import uuid4

    from models.db.seed import CIFAR100_DATASET_ID, seed_default_datasets

    root = catalog_db / "legacy_cifar"
    root.mkdir()
    with get_session() as session:
        create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                version="1",
                display_name="CIFAR-100",
                format="cifar100",
                root_uri=str(root),
                num_classes=100,
            ),
            dataset_id=uuid4(),
        )
        from tests.models.conftest import ensure_default_dataset_roots

        ensure_default_dataset_roots(catalog_db)
        rows = seed_default_datasets(session, require_exists=True, base=catalog_db)
        by_slug = {row.slug: row.id for row in rows}
    assert by_slug["cifar100"] == CIFAR100_DATASET_ID


def test_seed_refuses_legacy_uuid_when_referenced(catalog_db: Path) -> None:
    from uuid import uuid4

    from models.db.catalog_models import register_trained_model
    from models.db.seed import SeedIdMismatchError, seed_default_datasets

    root = catalog_db / "legacy_ref"
    root.mkdir()
    legacy_id = uuid4()
    with get_session() as session:
        create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                version="1",
                display_name="CIFAR-100",
                format="cifar100",
                root_uri=str(root),
                num_classes=100,
            ),
            dataset_id=legacy_id,
        )
    ckpt = catalog_db / "legacy.pt"
    ckpt.write_bytes(b"ckpt")
    register_trained_model(
        name="legacy_ref",
        model_type="classification",
        artifact_uri=str(ckpt),
        dataset_id=str(legacy_id),
    )
    with get_session() as session:
        with pytest.raises(SeedIdMismatchError, match="pin"):
            from tests.models.conftest import ensure_default_dataset_roots

            ensure_default_dataset_roots(catalog_db)
            seed_default_datasets(session, require_exists=True, base=catalog_db)


def test_create_dataset_rejects_root_outside_datasets(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATASETS_ALLOW_ANY_ROOT", "false")
    monkeypatch.setenv("DATASETS_ROOT", str(catalog_db / "allowed"))
    (catalog_db / "allowed").mkdir()
    outside = catalog_db / "outside"
    outside.mkdir()
    with get_session() as session:
        with pytest.raises(ValueError, match="DATASETS_ROOT"):
            create_dataset(
                session,
                DatasetCreate(
                    slug="escape",
                    display_name="Escape",
                    format="image_folder",
                    root_uri=str(outside),
                ),
            )


def test_api_mutation_requires_api_key(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        missing = client.post(
            "/api/v1/catalog/datasets",
            json={
                "slug": "x",
                "display_name": "x",
                "format": "cifar100",
                "root_uri": str(catalog_db),
            },
        )
        assert missing.status_code == 401
    # Key sources load once at startup; unsetting API_KEY needs a restart.
    monkeypatch.delenv("API_KEY", raising=False)
    with TestClient(app) as client:
        unset = client.post(
            "/api/v1/catalog/datasets",
            headers={"X-API-Key": "test-api-key"},
            json={
                "slug": "x",
                "display_name": "x",
                "format": "cifar100",
                "root_uri": str(catalog_db),
            },
        )
        assert unset.status_code == 503
    reset_engine()


def test_seed_require_exists_fails(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(FileNotFoundError):
            seed_default_datasets(
                session,
                require_exists=True,
                base=catalog_db / "empty_base",
            )


def test_dataset_cli_register_list_get(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = catalog_db / "cli_root"
    root.mkdir()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cifar100",
                "--format",
                "cifar100",
                "--root",
                str(root),
                "--num-classes",
                "100",
                "--json",
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert Path(created["root_uri"]).is_absolute()

    assert dataset_cli_main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1

    assert dataset_cli_main(["get", "--id", created["id"], "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["id"] == created["id"]

    assert (
        dataset_cli_main(["get", "--slug", "cifar100", "--version", "1", "--json"]) == 0
    )


def test_dataset_cli_seed(catalog_db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.models.conftest import ensure_default_dataset_roots

    ensure_default_dataset_roots(catalog_db)
    assert dataset_cli_main(["seed", "--json", "--base", str(catalog_db)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 4
    for row in rows:
        assert Path(row["root_uri"]).is_relative_to(catalog_db.resolve())


def test_dataset_cli_seed_base_defaults_to_repo_root(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``--base`` the seed command keeps resolving from the repo root."""
    seen: dict[str, object] = {}

    def fake_seed(_session: object, **kwargs: object) -> list:
        seen.update(kwargs)
        return []

    monkeypatch.setattr("models.dataset_cli.seed_default_datasets", fake_seed)
    assert dataset_cli_main(["seed"]) == 0
    assert seen == {"require_exists": True, "base": None}


def test_dataset_cli_seed_missing_base_fails(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Seeding against a base without dataset roots reports the missing root."""
    empty = catalog_db / "empty_base"
    assert dataset_cli_main(["seed", "--base", str(empty)]) == 1
    assert "Dataset root not found" in capsys.readouterr().err
    assert dataset_cli_main(["seed", "--allow-missing", "--base", str(empty)]) == 0


def test_dataset_cli_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": False}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, "sqlite:///:memory:")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    reset_engine()
    assert dataset_cli_main(["list"]) == 1


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    """FastAPI TestClient bound to the isolated SQLite catalog."""
    # Import after env is configured so lifespan/init use the test DB.
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def test_api_create_list_get(api_client: TestClient, catalog_db: Path) -> None:
    root = catalog_db / "api_root"
    root.mkdir()
    payload = {
        "slug": "cifar100",
        "version": "1",
        "display_name": "CIFAR-100",
        "format": "cifar100",
        "root_uri": str(root),
        "num_classes": 100,
        "split_default": "train",
    }
    created = api_client.post("/api/v1/catalog/datasets", json=payload)
    assert created.status_code == 201, created.text
    body = created.json()
    assert Path(body["root_uri"]).is_absolute()

    listed = api_client.get("/api/v1/catalog/datasets")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    by_id = api_client.get(f"/api/v1/catalog/datasets/{body['id']}")
    assert by_id.status_code == 200
    assert by_id.json()["slug"] == "cifar100"

    by_slug = api_client.get(
        "/api/v1/catalog/datasets/by-slug/cifar100", params={"version": "1"}
    )
    assert by_slug.status_code == 200
    assert by_slug.json()["id"] == body["id"]


def test_api_conflict_and_not_found(api_client: TestClient, catalog_db: Path) -> None:
    root = catalog_db / "api_root2"
    root.mkdir()
    payload = {
        "slug": "tiny_imagenet",
        "display_name": "Tiny",
        "format": "tiny_imagenet",
        "root_uri": str(root),
        "num_classes": 200,
    }
    first = api_client.post("/api/v1/catalog/datasets", json=payload)
    assert first.status_code == 201
    replay = api_client.post("/api/v1/catalog/datasets", json=payload)
    assert replay.status_code == 200
    assert replay.json()["id"] == first.json()["id"]

    missing = api_client.get("/api/v1/catalog/datasets/by-slug/nope")
    assert missing.status_code == 404


def test_api_register_rejects_missing_root_and_wrong_hash(
    api_client: TestClient, catalog_db: Path
) -> None:
    root = catalog_db / "api_root3"
    payload = {
        "slug": "tiny_imagenet",
        "display_name": "Tiny",
        "format": "tiny_imagenet",
        "root_uri": str(root),
        "num_classes": 200,
    }
    missing = api_client.post("/api/v1/catalog/datasets", json=payload)
    assert missing.status_code == 422
    assert "not found" in missing.json()["error"]["message"]

    root.mkdir()
    wrong_hash = api_client.post(
        "/api/v1/catalog/datasets", json={**payload, "content_hash": "0" * 64}
    )
    assert wrong_hash.status_code == 422
    assert api_client.get("/api/v1/catalog/datasets").json() == []


async def _redis_ok(_url: str, **_kwargs: object) -> str:
    return "ok"


def test_api_health(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("api.services.health_service.check_redis", _redis_ok)
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["redis"] == "ok"

    versioned = api_client.get("/api/v1/health")
    assert versioned.status_code == 200
    assert versioned.json() == body


def test_api_rejects_bad_format(api_client: TestClient, catalog_db: Path) -> None:
    resp = api_client.post(
        "/api/v1/catalog/datasets",
        json={
            "slug": "x",
            "display_name": "x",
            "format": "nope",
            "root_uri": str(catalog_db),
        },
    )
    assert resp.status_code == 422


def test_api_rejects_whitespace_only_slug(
    api_client: TestClient, catalog_db: Path
) -> None:
    resp = api_client.post(
        "/api/v1/catalog/datasets",
        json={
            "slug": "   ",
            "display_name": "x",
            "format": "cifar100",
            "root_uri": str(catalog_db),
        },
    )
    assert resp.status_code == 422


def test_api_disabled_when_database_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(
        yaml.safe_dump({"url": f"sqlite:///{tmp_path / 'x.db'}", "enabled": False})
    )
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    reset_engine()

    from api.main import app

    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["database"] == "disabled"
        listed = client.get("/api/v1/catalog/datasets")
        assert listed.status_code == 503
        error = listed.json()["error"]
        assert error["code"] == "service_unavailable"
        assert "database.enabled is false" in error["message"]
        assert "request_id" in error
    reset_engine()


def test_api_health_unreachable_db(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A database outage degrades health but keeps the instance in rotation."""
    from api.main import app

    def boom(*_args, **_kwargs):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("api.services.health_service.ping_db", boom)
    monkeypatch.setattr("api.services.health_service.check_redis", _redis_ok)
    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        resp = client.get("/health", headers={"X-Request-ID": "health-down"})
    reset_engine()
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["database"] == "unreachable"
    assert any("catalog database unreachable" in w for w in body["warnings"])


def test_dataset_root_policy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DATASETS_ALLOW_ANY_ROOT", raising=False)
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path / "allowed"))
    (tmp_path / "allowed").mkdir()
    assert default_datasets_root() == (tmp_path / "allowed").resolve()
    assert_allowed_dataset_root("s3://bucket/data")
    inside = tmp_path / "allowed" / "cifar"
    inside.mkdir()
    assert_allowed_dataset_root(str(inside))
    with pytest.raises(ValueError, match="DATASETS_ROOT"):
        assert_allowed_dataset_root(str(tmp_path / "outside"))

    monkeypatch.delenv("DATASETS_ROOT", raising=False)
    assert default_datasets_root().name == "datasets"


def test_dataset_cli_text_and_errors(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = catalog_db / "cli_text"
    root.mkdir()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cli_text",
                "--format",
                "image_folder",
                "--root",
                str(root),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cli_text",
                "--format",
                "image_folder",
                "--root",
                str(root),
            ]
        )
        == 0
    )
    assert dataset_cli_main(["list"]) == 0
    assert dataset_cli_main(["get", "--slug", "cli_text"]) == 0
    assert dataset_cli_main(["get"]) == 2
    assert dataset_cli_main(["get", "--slug", "missing"]) == 1
    from tests.models.conftest import ensure_default_dataset_roots

    ensure_default_dataset_roots(catalog_db)
    assert dataset_cli_main(["seed", "--base", str(catalog_db)]) == 0
