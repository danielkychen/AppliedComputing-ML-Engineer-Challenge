"""Checks for the optional MLflow stack ``compose/mlflow.yml``.

Unlike the overrides in ``compose/``, this file is a stack of its own, so the
tests render it alone. They check that it can't touch the other stacks, what
it exposes, and that the server matches the MLflow client in ``uv.lock``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from typing import Any

import pytest
import yaml

from tests.api.compose_helpers import (
    COMPOSE_FILE,
    ENV_EXAMPLE,
    PROD_COMPOSE_FILE,
    REPO_ROOT,
    compose_extra,
    docker_compose,
    undocumented_extra_variables,
)

_IMAGE_DIR = REPO_ROOT / "docker" / "mlflow"
_SERVICES = ["mlflow", "mlflow-db", "mlflow-storage"]


def _render() -> dict[str, Any]:
    """Return the stack as ``docker compose config`` prints it."""
    result = docker_compose(
        *("--env-file", str(ENV_EXAMPLE)),
        *("-f", str(compose_extra("mlflow"))),
        *("config", "--format", "json"),
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def model() -> dict[str, Any]:
    """Return the rendered stack with default settings."""
    return _render()


def _make_dry_run(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``make -n`` with ``args``, without the caller's own settings."""
    if shutil.which("make") is None:
        pytest.skip("make not found")
    ignored = {"COMPOSE_EXTRAS", "MLFLOW_PROJECT", "MAKEFLAGS", "MFLAGS"}
    return subprocess.run(
        ["make", "--no-print-directory", "-n", *args],
        cwd=REPO_ROOT,
        env={key: value for key, value in os.environ.items() if key not in ignored},
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_variable_is_documented() -> None:
    assert undocumented_extra_variables("mlflow") == []


def test_stack_shares_no_name_with_the_other_stacks(model: dict[str, Any]) -> None:
    """Even under a wrong project name it can't replace their containers or data."""
    assert model["name"] == "ml-mlflow"
    assert sorted(model["services"]) == _SERVICES
    for path in (COMPOSE_FILE, PROD_COMPOSE_FILE):
        # The base loader reads Compose's own tags, such as !reset, as text.
        other = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        assert other.get("name") != model["name"]
        for section in ("services", "volumes"):
            assert not set(model[section]) & set(other[section]), (path, section)


@pytest.mark.parametrize(
    ("target", "command"),
    [("mlflow-up", "up -d --build --wait"), ("mlflow-down", "down")],
)
def test_make_targets_pin_the_project_and_keep_volumes(
    target: str, command: str
) -> None:
    result = _make_dry_run(target)
    assert result.returncode == 0, result.stderr
    # `--env-file .env` is there only where a developer has one.
    assert result.stdout.strip().replace(" --env-file .env", "") == (
        f"docker compose -p ml-mlflow -f compose/mlflow.yml {command}"
    )


def test_make_refuses_the_stack_as_an_override() -> None:
    """Merged into the API stack, its ``name:`` would rename that project."""
    result = _make_dry_run("api-up", "COMPOSE_EXTRAS=tls,mlflow")
    assert result.returncode != 0
    assert "make mlflow-up" in result.stderr


def test_only_the_server_is_published_on_loopback(model: dict[str, Any]) -> None:
    """The server has no login, so other hosts must not reach it."""
    published = {
        name: [(port["host_ip"], port["published"], port["target"]) for port in ports]
        for name, service in model["services"].items()
        if (ports := service.get("ports"))
    }
    assert published == {"mlflow": [("127.0.0.1", "5000", 5000)]}
    assert model["networks"]["backend"]["internal"] is True
    for name in ("mlflow-db", "mlflow-storage"):
        assert set(model["services"][name]["networks"]) == {"backend"}


def test_server_keeps_its_host_and_origin_checks(model: dict[str, Any]) -> None:
    environment = model["services"]["mlflow"]["environment"]
    assert "MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE" not in environment
    # Blank selects MLflow's defaults; `*` would accept every site.
    assert environment["MLFLOW_SERVER_ALLOWED_HOSTS"] == ""
    assert environment["MLFLOW_SERVER_CORS_ALLOWED_ORIGINS"] == ""


def test_passwords_reach_both_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_POSTGRES_PASSWORD", "db/p@ss")
    monkeypatch.setenv("MLFLOW_STORAGE_SECRET_KEY", "storage-key")
    server, db, storage = (
        _render()["services"][name]["environment"] for name in _SERVICES
    )
    assert server["PGPASSWORD"] == db["POSTGRES_PASSWORD"] == "db/p@ss"
    for name, value in {
        "AWS_ACCESS_KEY_ID": "mlflow",
        "AWS_SECRET_ACCESS_KEY": "storage-key",
    }.items():
        assert server[name] == storage[name] == value


def test_storage_creates_the_bucket_the_server_uses(model: dict[str, Any]) -> None:
    server = model["services"]["mlflow"]["environment"]
    storage = model["services"]["mlflow-storage"]
    bucket = server["MLFLOW_ARTIFACTS_DESTINATION"].removeprefix("s3://")
    assert f"-bucket={bucket}" in storage["command"]
    assert f"/buckets/{bucket}/" in storage["healthcheck"]["test"][-1]


def test_server_starts_after_healthy_stores(model: dict[str, Any]) -> None:
    depends_on = model["services"]["mlflow"]["depends_on"]
    assert {name: rule["condition"] for name, rule in depends_on.items()} == {
        "mlflow-db": "service_healthy",
        "mlflow-storage": "service_healthy",
    }


@pytest.mark.parametrize("name", _SERVICES)
def test_service_is_hardened(model: dict[str, Any], name: str) -> None:
    service = model["services"][name]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert service["restart"] == "unless-stopped"
    assert service["healthcheck"]["test"]
    assert service["logging"]["driver"] == "json-file"
    assert set(service["logging"]["options"]) == {"max-size", "max-file"}
    limits = service["deploy"]["resources"]["limits"]
    assert float(limits["cpus"]) > 0
    assert int(limits["memory"]) > 0
    assert limits["pids"] > 0


def test_services_run_as_non_root(model: dict[str, Any]) -> None:
    assert model["services"]["mlflow-db"]["user"] == "postgres"
    assert model["services"]["mlflow-storage"]["user"] == "1000:1000"
    dockerfile = (_IMAGE_DIR / "Dockerfile").read_text()
    assert re.findall(r"^USER (\S+)$", dockerfile, re.MULTILINE) == ["10001:10001"]


def test_data_lives_in_named_volumes(model: dict[str, Any]) -> None:
    mounts = {
        (name, volume["type"], volume["source"], volume["target"])
        for name, service in model["services"].items()
        for volume in service["volumes"]
    }
    assert mounts == {
        ("mlflow", "volume", "mlflow-tmp", "/tmp"),
        ("mlflow-db", "volume", "mlflow-db", "/var/lib/postgresql/data"),
        ("mlflow-storage", "volume", "mlflow-artifacts", "/data"),
    }


def test_images_are_pinned(model: dict[str, Any]) -> None:
    services = model["services"]
    assert re.fullmatch(r"postgres:\d+\.\d+", services["mlflow-db"]["image"])
    assert re.fullmatch(
        r"chrislusf/seaweedfs:\d+\.\d+", services["mlflow-storage"]["image"]
    )
    assert services["mlflow"]["build"]["context"] == str(_IMAGE_DIR)


def test_server_version_matches_the_client() -> None:
    """After an MLflow upgrade, run ``make mlflow-requirements``."""
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    (client,) = (p["version"] for p in lock["package"] if p["name"] == "mlflow")
    requirements = (_IMAGE_DIR / "requirements.txt").read_text()
    server = dict(re.findall(r"^([a-z0-9-]+)==([^\s;]+)", requirements, re.MULTILINE))
    assert server["mlflow"] == client, "run `make mlflow-requirements`"
    assert {"psycopg-binary", "boto3"} <= set(server)
