"""Checks for the Helm chart in ``deploy/helm/ml-api``.

Tests that render the chart skip without the Helm CLI.
"""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from models.db.__main__ import build_parser
from scripts.make_secrets import _ComposeLoader
from tests.api.compose_helpers import COMPOSE_FILE, PROD_COMPOSE_FILE, REPO_ROOT

CHART = REPO_ROOT / "deploy" / "helm" / "ml-api"
KIND = CHART / "values-kind.yaml"
EXTERNAL = CHART / "ci" / "external-values.yaml"
OBJECT_STORAGE = CHART / "ci" / "object-storage-values.yaml"
MINIMAL = CHART / "ci" / "minimal-values.yaml"
COMBINATIONS = (KIND, EXTERNAL, OBJECT_STORAGE, MINIMAL)


def _helm(*args: str) -> subprocess.CompletedProcess[str]:
    if shutil.which("helm") is None:
        pytest.skip("Helm CLI not found")
    return subprocess.run(
        ["helm", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )


@functools.cache
def _render(values: Path, *args: str) -> dict[tuple[str, str], dict[str, Any]]:
    result = _helm("template", "ml-api", str(CHART), "-f", str(values), *args)
    assert result.returncode == 0, result.stderr
    return {
        (doc["kind"], doc["metadata"]["name"]): doc
        for doc in yaml.safe_load_all(result.stdout)
        if doc
    }


def _pod(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest["spec"]["template"]["spec"]


def _env(container: dict[str, Any]) -> dict[str, str]:
    return {item["name"]: item["value"] for item in container.get("env", [])}


def _secret_files(pod: dict[str, Any]) -> set[str]:
    volume = next(v for v in pod["volumes"] if v["name"] == "secrets")
    return {
        item["path"]
        for source in volume["projected"]["sources"]
        for item in source["secret"]["items"]
    }


def _compose(path: Path) -> dict[str, Any]:
    return yaml.load(path.read_text(), _ComposeLoader)


def test_redis_start_script_matches_compose() -> None:
    """The chart ships the same Redis start script as production Compose."""
    shipped = (CHART / "files" / "redis-start.sh").read_text()
    assert shipped == (REPO_ROOT / "docker" / "redis" / "start.sh").read_text()


def test_values_match_compose() -> None:
    """Images and secret names follow the Compose stack."""
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    local = _compose(COMPOSE_FILE)["services"]
    assert values["postgres"]["image"] == local["postgres"]["image"]
    assert values["redis"]["image"] == local["redis"]["image"]
    upload = _compose(REPO_ROOT / "compose" / "backup-upload.yml")["services"]
    assert (
        values["bundles"]["objectStorage"]["image"] == upload["backup-upload"]["image"]
    )
    prod_secrets = set(_compose(PROD_COMPOSE_FILE)["secrets"])
    keys = {
        entry["key"] for entry in values["secrets"].values() if isinstance(entry, dict)
    }
    assert keys <= prod_secrets


def test_ci_lints_and_renders_the_chart() -> None:
    """CI runs helm lint and helm template."""
    ci = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())
    script = "\n".join(step.get("run", "") for step in ci["jobs"]["helm"]["steps"])
    assert "helm lint" in script
    assert "helm template" in script


@pytest.mark.parametrize("values", COMBINATIONS, ids=lambda path: path.stem)
def test_chart_lints(values: Path) -> None:
    result = _helm("lint", "--strict", str(CHART), "-f", str(values))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("values", COMBINATIONS, ids=lambda path: path.stem)
def test_every_pod_is_hardened(values: Path) -> None:
    """Pods run as non-root with a read-only root and resource limits."""
    manifests = _render(values)
    assert not any(kind == "Secret" for kind, _ in manifests)
    for (kind, _), manifest in manifests.items():
        if kind not in {"Deployment", "StatefulSet", "Job"}:
            continue
        pod = _pod(manifest)
        assert pod["securityContext"]["runAsNonRoot"] is True
        assert pod["securityContext"]["runAsUser"] != 0
        assert pod["automountServiceAccountToken"] is False
        for container in pod["containers"] + pod.get("initContainers", []):
            context = container["securityContext"]
            assert context["readOnlyRootFilesystem"] is True
            assert context["allowPrivilegeEscalation"] is False
            assert context["capabilities"]["drop"] == ["ALL"]
            assert {"cpu", "memory"} <= set(container["resources"]["limits"])
            assert {"cpu", "memory"} <= set(container["resources"]["requests"])


@pytest.mark.parametrize("values", COMBINATIONS, ids=lambda path: path.stem)
def test_app_uses_secret_files_and_the_app_role(values: Path) -> None:
    manifests = _render(values)
    config = manifests[("ConfigMap", "ml-api")]["data"]
    assert config["DATABASE_URL"].startswith("postgresql+psycopg://mlops_app@")
    assert config["DATABASE_PASSWORD_FILE"] == "/run/secrets/app_db_password"
    assert config["API_KEYS_FILE"] == "/run/secrets/api_keys"
    assert config["REDIS_PASSWORD_FILE"] == "/run/secrets/redis_password"
    assert config["DATABASE_MIGRATE_ON_STARTUP"] == "false"
    assert "API_KEY" not in config and "API_KEYS" not in config
    for (kind, _), manifest in manifests.items():
        if kind != "Deployment":
            continue
        pod = _pod(manifest)
        assert _secret_files(pod) == {"api_keys", "app_db_password", "redis_password"}
        container = pod["containers"][0]
        assert container["envFrom"] == [{"configMapRef": {"name": "ml-api"}}]
        mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
        assert mounts["/run/secrets"]["readOnly"] is True
        assert mounts["/app/serving/models"]["readOnly"] is True
        assert "/tmp" in mounts


@pytest.mark.parametrize("values", COMBINATIONS, ids=lambda path: path.stem)
@pytest.mark.parametrize("upgrade", [False, True])
def test_migration_runs_before_install_and_upgrade(values: Path, upgrade: bool) -> None:
    manifests = _render(values, *(["--is-upgrade"] if upgrade else []))
    job = manifests[("Job", "ml-api-migrate")]
    annotations = job["metadata"]["annotations"]
    assert annotations["helm.sh/hook"] == "pre-install,pre-upgrade"
    pod = _pod(job)
    container = pod["containers"][0]
    assert container["command"] == ["python", "-m", "models.db"]
    args = build_parser().parse_args(container["args"])
    assert args.app_role == "mlops_app"
    assert str(args.app_password_file) == "/run/secrets/app_db_password"
    env = _env(container)
    assert env["DATABASE_URL"].startswith("postgresql+psycopg://mlops@")
    assert env["DATABASE_PASSWORD_FILE"] == "/run/secrets/postgres_password"
    assert _secret_files(pod) == {"postgres_password", "app_db_password"}

    for kind in ("Service", "StatefulSet"):
        postgres = manifests.get((kind, "ml-api-postgres"))
        if postgres is None:
            continue
        hooks = postgres["metadata"].get("annotations", {})
        if upgrade:
            assert "helm.sh/hook" not in hooks
        else:
            assert hooks["helm.sh/hook"] == "pre-install"
            assert int(hooks["helm.sh/hook-weight"]) < int(
                annotations["helm.sh/hook-weight"]
            )
            assert hooks["meta.helm.sh/release-name"] == "ml-api"


def test_external_services_ingress_and_autoscaling() -> None:
    manifests = _render(EXTERNAL)
    assert not any(kind == "StatefulSet" for kind, _ in manifests)
    config = manifests[("ConfigMap", "ml-api")]["data"]
    assert config["DATABASE_URL"] == (
        "postgresql+psycopg://mlops_app@postgres.example.com:5432/mlops?sslmode=require"
    )
    assert config["REDIS_URL"] == "rediss://redis.example.com:6380/0"

    api = manifests[("Deployment", "ml-api-api")]
    assert "replicas" not in api["spec"]
    container = _pod(api)["containers"][0]
    assert container["image"] == "registry.example.com/ml/ml-api:0123abc"
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert "tcpSocket" in container["livenessProbe"]
    worker = _pod(manifests[("Deployment", "ml-api-worker")])
    assert worker["containers"][0]["image"] == "registry.example.com/ml/worker:0123abc"
    assert worker["terminationGracePeriodSeconds"] == 150

    hpa = manifests[("HorizontalPodAutoscaler", "ml-api-api")]["spec"]
    assert hpa["scaleTargetRef"]["name"] == "ml-api-api"
    service = manifests[("Service", "ml-api")]["spec"]
    assert service["selector"] == api["spec"]["selector"]["matchLabels"]

    ingress = manifests[("Ingress", "ml-api")]["spec"]
    assert ingress["tls"][0]["secretName"] == "ml-api-tls"
    paths = [p["path"] for p in ingress["rules"][0]["http"]["paths"]]
    assert "/api/v1/classify" in paths
    assert not any("/api/v1/metrics".startswith(path) for path in paths)


def test_ingress_covers_every_public_route() -> None:
    spec = json.loads((REPO_ROOT / "docs" / "api" / "openapi.json").read_text())
    paths = yaml.safe_load((CHART / "values.yaml").read_text())["ingress"]["paths"]
    for route in spec["paths"]:
        if route == "/api/v1/metrics":
            continue
        assert any(route == p or route.startswith(f"{p}/") for p in paths), route


def test_object_storage_init_container() -> None:
    manifests = _render(OBJECT_STORAGE)
    for name in ("ml-api-api", "ml-api-worker"):
        pod = _pod(manifests[("Deployment", name)])
        (init,) = pod["initContainers"]
        assert _env(init)["BUNDLES_REMOTE"] == "bundles:my-bucket/serving/models"
        assert _env(init)["RCLONE_CONFIG"] == "/run/secrets/rclone_conf"
        volumes = {v["name"]: v for v in pod["volumes"]}
        assert "emptyDir" in volumes["bundles"]
        assert volumes["bundles-secret"]["secret"]["secretName"] == "ml-api-bundles"
    job = _pod(manifests[("Job", "ml-api-migrate")])
    sources = {
        s["secret"]["items"][0]["path"]: s["secret"]["name"]
        for s in job["volumes"][0]["projected"]["sources"]
    }
    assert sources["postgres_password"] == "ml-api-db-owner"


def test_minimal_install() -> None:
    manifests = _render(MINIMAL)
    kinds = {kind for kind, _ in manifests}
    assert not kinds & {"Ingress", "HorizontalPodAutoscaler"}
    assert ("Deployment", "ml-api-worker") not in manifests
    assert manifests[("Deployment", "ml-api-api")]["spec"]["replicas"] == 1
    for name in ("ml-api-postgres", "ml-api-redis"):
        assert "volumeClaimTemplates" not in manifests[("StatefulSet", name)]["spec"]


@pytest.mark.parametrize("values", COMBINATIONS, ids=lambda path: path.stem)
def test_api_memory_fits_the_measured_peak(values: Path) -> None:
    """The limit leaves room above the 1,200 MiB peak of the load test."""
    container = _pod(_render(values)[("Deployment", "ml-api-api")])["containers"][0]
    limit = container["resources"]["limits"]["memory"]
    assert limit.endswith("Mi") and int(limit.removesuffix("Mi")) >= 1536


def test_postgres_has_time_for_first_setup() -> None:
    container = _pod(_render(KIND)[("StatefulSet", "ml-api-postgres")])["containers"][0]
    startup = container["startupProbe"]
    assert startup["tcpSocket"]["port"] == "postgres"
    assert startup["periodSeconds"] * startup["failureThreshold"] >= 300


def test_config_values_are_strings() -> None:
    manifests = _render(
        EXTERNAL,
        "--set",
        "config.API_MAX_IMAGE_BYTES=5242880",
        "--set",
        "config.CACHE_ENABLED=false",
    )
    config = manifests[("ConfigMap", "ml-api")]["data"]
    assert config["API_MAX_IMAGE_BYTES"] == "5242880"
    assert config["CACHE_ENABLED"] == "false"


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("config.API_KEY=x", "set by the chart"),
        ("config.DATABASE_MIGRATE_ON_STARTUP=true", "set by the chart"),
        ("config.SOME_PASSWORD=x", "looks like a secret"),
        ("redis.external.url=redis://:pw@host:6379/0", "must not hold a password"),
        ("config.CELERY_BROKER_URL=redis://u:pw@host/0", "must not hold a password"),
        ("database.external.params=password=pw", "must not hold a password"),
        ("database.appUser=mlops", "must differ"),
        ("database.external.host=", "database.external.host is required"),
        ("bundles.volume.claimName=", "claimName is required"),
        ("bundles.source=image", "bundles.source must be"),
        ("ingress.paths={/api/v1}", "would expose"),
        ("ingress.paths={/}", "would expose"),
    ],
)
def test_invalid_values_fail(setting: str, message: str) -> None:
    result = _helm(
        "template", "ml-api", str(CHART), "-f", str(EXTERNAL), "--set", setting
    )
    assert result.returncode != 0
    assert message in result.stderr
