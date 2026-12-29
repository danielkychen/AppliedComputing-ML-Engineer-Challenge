"""Checks for the full local Compose stack in ``docker-compose.yml``.

These read the file as YAML, so they run without Docker. They cover what
``docker compose config`` does not: every service has a
health check and resource limits, only the gateway is published for API
traffic, ml-api and the worker receive every API setting, and every variable
the file reads is documented in ``.env.example``. The last test runs
``docker compose config`` itself when the Docker CLI is installed.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
import yaml

from api.settings import ApiSettings
from tests.api.compose_helpers import (
    COMPOSE_FILE,
    REPO_ROOT,
    VAR_RE,
    docker_compose,
    undocumented_variables,
)

_LOAD_OVERRIDE = REPO_ROOT / "tests" / "performance" / "docker-compose.load.yml"
_CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
_DASHBOARD_PROVIDERS = (
    REPO_ROOT / "monitoring" / "grafana" / "provisioning" / "dashboards"
)

_CORE_SERVICES = {"gateway", "ml-api", "worker", "redis", "postgres"}
_MONITORING_SERVICES = {"prometheus", "alertmanager", "alert-sink", "grafana"}
_APP_SERVICES = ("ml-api", "worker")
# Built here; their Dockerfiles carry the HEALTHCHECK.
_BUILT_DOCKERFILES = {
    "gateway": REPO_ROOT / "docker" / "gateway" / "Dockerfile",
    "ml-api": REPO_ROOT / "docker" / "ml-api" / "Dockerfile",
    "worker": REPO_ROOT / "docker" / "worker" / "Dockerfile",
}
# API settings Compose deliberately does not pass: the image sets the bundle
# directory, and a host key-file or password-file path does not exist in the
# container.
_SETTINGS_NOT_PASSED = {"SERVING_MODELS_DIR", "API_KEYS_FILE", "REDIS_PASSWORD_FILE"}


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    """Return ``docker-compose.yml`` parsed, with YAML anchors merged."""
    return yaml.safe_load(COMPOSE_FILE.read_text())


@pytest.fixture(scope="module")
def services(compose: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the ``services`` mapping."""
    return compose["services"]


def test_stack_has_the_plan_services(services: dict[str, dict[str, Any]]) -> None:
    """The core and monitoring services exist; the old ``api`` name is gone."""
    assert set(services) == _CORE_SERVICES | _MONITORING_SERVICES


def test_monitoring_is_behind_a_profile(services: dict[str, dict[str, Any]]) -> None:
    """Monitoring services need the profile; the API stack starts without."""
    for name in _MONITORING_SERVICES:
        assert services[name]["profiles"] == ["monitoring"]
    for name in _CORE_SERVICES:
        assert "profiles" not in services[name]


def test_every_service_has_a_health_check(
    services: dict[str, dict[str, Any]],
) -> None:
    """Built images use their Dockerfile HEALTHCHECK; the rest define one here."""
    for name, service in services.items():
        if name in _BUILT_DOCKERFILES:
            assert "HEALTHCHECK" in _BUILT_DOCKERFILES[name].read_text(), name
            assert "healthcheck" not in service, f"{name} repeats its HEALTHCHECK"
        else:
            assert service["healthcheck"]["test"], name


def test_every_service_has_cpu_and_memory_limits(
    services: dict[str, dict[str, Any]],
) -> None:
    """Each service sets ``deploy.resources.limits`` from an env variable."""
    for name, service in services.items():
        limits = service["deploy"]["resources"]["limits"]
        assert VAR_RE.search(str(limits["cpus"])), name
        assert VAR_RE.search(str(limits["memory"])), name


def test_every_service_restarts_unless_stopped(
    services: dict[str, dict[str, Any]],
) -> None:
    for name, service in services.items():
        assert service.get("restart") == "unless-stopped", name


def test_gateway_body_buffer_fits_its_memory_limit(
    services: dict[str, dict[str, Any]],
) -> None:
    # nginx buffers large uploads to /var/cache/nginx (tmpfs, counted against
    # the cgroup), so the tmpfs must be capped below the memory limit.
    gateway = services["gateway"]
    cache = next(t for t in gateway["tmpfs"] if t.startswith("/var/cache/nginx"))
    size = re.search(r"size=(\d+)m", cache)
    assert size, cache
    limit = str(gateway["deploy"]["resources"]["limits"]["memory"])
    memory = re.search(r":-(\d+)M}", limit)
    assert memory
    assert int(size.group(1)) < int(memory.group(1))


def test_worker_has_time_to_finish_its_job(
    services: dict[str, dict[str, Any]],
) -> None:
    """Docker's default 10 s would kill a worker halfway through a large batch."""
    assert services["worker"]["stop_grace_period"] == "150s"


def test_api_cores_are_not_pinned_by_default(
    services: dict[str, dict[str, Any]],
) -> None:
    """``ML_API_CPUSET`` is opt-in: a fixed core may not exist on every host."""
    assert services["ml-api"]["cpuset"] == "${ML_API_CPUSET:-}"


def test_dependencies_wait_for_health(services: dict[str, dict[str, Any]]) -> None:
    """Every ``depends_on`` entry waits for ``service_healthy``."""
    for name, service in services.items():
        for dependency, spec in service.get("depends_on", {}).items():
            assert spec == {"condition": "service_healthy"}, (name, dependency)
    assert set(services["gateway"]["depends_on"]) == {"ml-api"}
    for name in _APP_SERVICES:
        assert set(services[name]["depends_on"]) == {"postgres", "redis"}


def test_only_the_gateway_is_public(services: dict[str, dict[str, Any]]) -> None:
    """The gateway is the API entry point; Postgres keeps its Part 1 port and
    Grafana listens on loopback only."""
    published = {name for name, service in services.items() if "ports" in service}
    assert published == {"gateway", "postgres", "grafana"}
    assert services["gateway"]["ports"] == ["${GATEWAY_PORT:-8000}:80"]
    assert all(p.startswith("127.0.0.1:") for p in services["grafana"]["ports"])


def test_networks(compose: dict[str, Any]) -> None:
    """The gateway bridges ``frontend`` and ``backend``; the app stays inside."""
    services = compose["services"]
    assert set(compose["networks"]) == {"frontend", "backend"}
    assert services["gateway"]["networks"] == ["frontend", "backend"]
    inside = _APP_SERVICES + ("redis", "postgres", "prometheus", "alertmanager")
    for name in (*inside, "alert-sink"):
        assert services[name]["networks"] == ["backend"], name


def test_postgres_is_unchanged_for_part1(services: dict[str, dict[str, Any]]) -> None:
    """``make db-up`` and Part 1 training keep their image, port and data."""
    postgres = services["postgres"]
    assert postgres["image"] == "postgres:16"
    assert postgres["ports"] == ["${POSTGRES_PORT:-5432}:5432"]
    assert postgres["volumes"] == ["pgdata:/var/lib/postgresql/data"]
    assert postgres["environment"] == {
        "POSTGRES_USER": "${POSTGRES_USER:-mlops}",
        "POSTGRES_PASSWORD": "${POSTGRES_PASSWORD:-mlops}",
        "POSTGRES_DB": "${POSTGRES_DB:-mlops}",
    }


def test_named_volumes(compose: dict[str, Any]) -> None:
    """Stateful services keep data in named volumes."""
    assert set(compose["volumes"]) == {
        "pgdata",
        "redisdata",
        "prometheusdata",
        "alertmanagerdata",
        "grafanadata",
    }


def test_official_images_are_pinned(services: dict[str, dict[str, Any]]) -> None:
    """Pulled images carry an exact version, and CI's checkers match them."""
    for name in ("redis", "postgres", *_MONITORING_SERVICES):
        image = services[name]["image"]
        repository, _, tag = image.rpartition(":")
        assert repository and tag and tag != "latest", image
    ci = yaml.safe_load(_CI_WORKFLOW.read_text())
    ci_env = ci["jobs"]["monitoring"]["env"]
    assert ci_env["PROMETHEUS_IMAGE"] == services["prometheus"]["image"]
    assert ci_env["ALERTMANAGER_IMAGE"] == services["alertmanager"]["image"]


def test_alert_sink_uses_the_gateway_base_image(
    services: dict[str, dict[str, Any]],
) -> None:
    """One Nginx version to pull and update."""
    dockerfile = _BUILT_DOCKERFILES["gateway"].read_text()
    assert f"FROM {services['alert-sink']['image']}\n" in dockerfile


def test_make_api_down_stops_every_service_but_postgres(
    services: dict[str, dict[str, Any]],
) -> None:
    makefile = (REPO_ROOT / "Makefile").read_text()
    line = re.search(r"^API_STACK_SERVICES := (.+)$", makefile, re.MULTILINE)
    assert line
    assert set(line.group(1).split()) == set(services) - {"postgres"}


def test_ci_service_containers_match_the_stack(
    services: dict[str, dict[str, Any]],
) -> None:
    """CI's integration job runs the Postgres and Redis images Compose pins."""
    ci = yaml.safe_load(_CI_WORKFLOW.read_text())
    ci_services = {
        name: service["image"]
        for job in ci["jobs"].values()
        for name, service in job.get("services", {}).items()
    }
    assert ci_services == {
        name: services[name]["image"] for name in ("postgres", "redis")
    }


def test_ci_concurrency_groups_main_pushes_by_commit() -> None:
    """PR runs share a group per ref; each push to main gets its own group.

    GitHub cancels a run still waiting in a group when a newer one joins, so
    a single group for main would drop CI on some merged commits.
    """
    concurrency = yaml.safe_load(_CI_WORKFLOW.read_text())["concurrency"]
    assert (
        "github.event_name == 'pull_request' && github.ref || github.sha"
        in concurrency["group"]
    )
    assert concurrency["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )


def test_ci_scans_every_built_image() -> None:
    """Each image built here is scanned, and a finding fails the job."""
    job = yaml.safe_load(_CI_WORKFLOW.read_text())["jobs"]["images"]
    scans = [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("aquasecurity/trivy-action@")
    ]
    assert {step["with"]["input"] for step in scans} == {
        f"images/{name}" for name in _BUILT_DOCKERFILES
    }
    assert job["env"]["TRIVY_EXIT_CODE"] == "1"
    for step in scans:
        assert re.search(r"@[0-9a-f]{40}$", step["uses"]), step["name"]
        assert "continue-on-error" not in step, step["name"]


def test_ci_fails_on_secrets_of_any_severity() -> None:
    """Trivy's severity filter also hides secrets, so theirs lists every level."""
    job = yaml.safe_load(_CI_WORKFLOW.read_text())["jobs"]["images"]
    (scan,) = [
        step
        for step in job["steps"]
        if step.get("env", {}).get("TRIVY_SCANNERS") == "secret"
    ]
    assert set(scan["env"]["TRIVY_SEVERITY"].split(",")) == {
        "UNKNOWN",
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL",
    }
    assert "continue-on-error" not in scan


def test_app_services_get_every_api_setting(
    services: dict[str, dict[str, Any]],
) -> None:
    """ml-api and the worker share one environment covering ``ApiSettings``."""
    expected = {name.upper() for name in ApiSettings.model_fields}
    expected -= _SETTINGS_NOT_PASSED
    ml_api_env = services["ml-api"]["environment"]
    worker_env = services["worker"]["environment"]
    assert expected <= set(worker_env)
    assert set(ml_api_env) - set(worker_env) == {"UVICORN_WORKERS"}
    assert ml_api_env.items() >= worker_env.items()
    for env in (ml_api_env, worker_env):
        assert env["REDIS_URL"] == "${STACK_REDIS_URL:-redis://redis:6379/0}"
        assert env["DATABASE_LOAD_DOTENV"] == "false"


def test_local_redis_has_no_password(services: dict[str, dict[str, Any]]) -> None:
    """Only the production override turns on Redis authentication."""
    redis = services["redis"]
    assert redis["command"][0] == "redis-server"
    assert "--requirepass" not in redis["command"]
    assert redis["healthcheck"]["test"] == ["CMD", "redis-cli", "ping"]
    assert "secrets" not in redis
    for name in _APP_SERVICES:
        assert "REDIS_PASSWORD_FILE" not in services[name]["environment"], name


def test_bundles_are_mounted_read_only(services: dict[str, dict[str, Any]]) -> None:
    """Both app services see the same bundles, read-only, at the image path."""
    for name in _APP_SERVICES:
        service = services[name]
        assert service["volumes"] == [
            "${SERVING_MODELS_HOST_DIR:-./serving/models}:/app/serving/models:ro"
        ]
        assert service["read_only"] is True


def test_worker_builds_from_the_ml_api_service(
    services: dict[str, dict[str, Any]],
) -> None:
    """The worker image starts from the ml-api image Compose just built."""
    build = services["worker"]["build"]
    assert build["dockerfile"] == "docker/worker/Dockerfile"
    assert build["additional_contexts"] == {"ml-api": "service:ml-api"}


def test_grafana_mounts_match_provisioning(
    services: dict[str, dict[str, Any]],
) -> None:
    """Grafana's dashboard mount is where the dashboard provider looks."""
    provider = yaml.safe_load((_DASHBOARD_PROVIDERS / "dashboards.yml").read_text())
    path = provider["providers"][0]["options"]["path"]
    assert (
        f"./monitoring/grafana/dashboards:{path}:ro" in services["grafana"]["volumes"]
    )


def test_load_test_override_targets_stack_services(
    services: dict[str, dict[str, Any]],
) -> None:
    # The load-test override must name services that exist here: an override for a
    # renamed service silently adds a broken one instead of changing ml-api.
    override = yaml.safe_load(_LOAD_OVERRIDE.read_text())["services"]
    assert set(override) <= set(services), set(override) - set(services)
    assert override["ml-api"]["container_name"] == "ml-api-load"
    assert "RATE_LIMIT_TIERS" in override["ml-api"]["environment"]
    # ml-api takes the gateway's port and the measurement needs the CPU, so
    # the override must never start the gateway or the worker.
    for name in ("gateway", "worker"):
        assert override[name]["profiles"], name


def test_every_variable_is_documented_in_env_example() -> None:
    """Each ``${VAR}`` the stack reads appears in ``.env.example``."""
    assert undocumented_variables(COMPOSE_FILE) == []


def test_no_literal_secrets(services: dict[str, dict[str, Any]]) -> None:
    """Password and key values come from the environment, never the file."""
    for name, service in services.items():
        env = service.get("environment", {})
        for key, value in env.items():
            if any(word in key for word in ("PASSWORD", "API_KEY", "SECRET")):
                assert str(value).startswith("${"), (name, key)


def test_docker_compose_config_passes() -> None:
    """``docker compose config`` accepts the file, with and without monitoring."""
    for extra in ([], ["--profile", "monitoring"]):
        result = docker_compose(*extra, "config", "--quiet")
        assert result.returncode == 0, result.stderr
