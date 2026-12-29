"""Checks for the production override ``docker-compose.prod.yml``.

Most tests read the merged model that ``docker compose config`` prints for
``docker-compose.yml`` plus the override, because the override's meaning
(``!reset``, ``!override``, list and mapping merges) is Compose's to define.
They skip without the Docker CLI; ``config`` needs no daemon. ``.env.example``
is the env file, so a developer's ``.env`` cannot change the result.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy.engine import make_url

from models.db.__main__ import build_parser
from tests.api.compose_helpers import (
    COMPOSE_FILE,
    ENV_EXAMPLE,
    PROD_COMPOSE_FILE,
    REPO_ROOT,
    docker_compose,
    render_compose_extra,
    undocumented_extra_variables,
    undocumented_variables,
)

_FILES = ("-f", str(COMPOSE_FILE), "--env-file", str(ENV_EXAMPLE))
_PROD_FILES = (*_FILES, "-f", str(PROD_COMPOSE_FILE))
_APP_SERVICES = ("ml-api", "worker")
# Services only the production override adds.
_PROD_ONLY_SERVICES = {"migrate"}
_SECRETS_DIR = "/run/secrets"
_REDIS_SECRET = f"{_SECRETS_DIR}/redis_password"
_REDIS_START = REPO_ROOT / "docker" / "redis" / "start.sh"
_REDIS_CONFIG = "/tmp/redis.conf"
_NGINX_CONF = REPO_ROOT / "docker" / "gateway" / "nginx.conf"
_DASHBOARD_PROVIDERS = (
    REPO_ROOT / "monitoring" / "grafana" / "provisioning" / "dashboards"
)


def _config(files: tuple[str, ...]) -> dict[str, Any]:
    """Return the merged Compose model for ``files``, monitoring included."""
    result = docker_compose(
        *files, "--profile", "monitoring", "config", "--format", "json"
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def prod() -> dict[str, Any]:
    """Return the merged production model."""
    return _config(_PROD_FILES)


@pytest.fixture(scope="module")
def services(prod: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the production ``services`` mapping."""
    return prod["services"]


@pytest.fixture(scope="module")
def local_services() -> dict[str, dict[str, Any]]:
    """Return the local stack's ``services`` mapping, to compare limits."""
    return _config(_FILES)["services"]


def test_every_variable_is_documented_in_env_example() -> None:
    """Each ``${VAR}`` the override reads appears in ``.env.example``."""
    assert undocumented_variables(PROD_COMPOSE_FILE) == []


def test_prod_config_passes() -> None:
    """``config`` accepts the override, with and without monitoring."""
    for extra in ([], ["--profile", "monitoring"]):
        result = docker_compose(*_PROD_FILES, *extra, "config", "--quiet")
        assert result.returncode == 0, result.stderr


def test_prod_runs_as_its_own_project(prod: dict[str, Any]) -> None:
    # A separate project keeps the local stack's pgdata (Part 1's catalog).
    assert prod["name"] == "ml-prod"


def test_same_services_as_the_local_stack(
    services: dict[str, dict[str, Any]],
    local_services: dict[str, dict[str, Any]],
) -> None:
    # An override that names a missing service adds a broken one silently.
    assert set(services) == set(local_services) | _PROD_ONLY_SERVICES


def test_only_the_gateway_is_published(services: dict[str, dict[str, Any]]) -> None:
    published = {name for name, service in services.items() if service.get("ports")}
    assert published == {"gateway"}
    assert [p["target"] for p in services["gateway"]["ports"]] == [80]


def test_backend_network_is_internal(prod: dict[str, Any]) -> None:
    assert prod["networks"]["backend"]["internal"] is True
    assert not prod["networks"]["frontend"].get("internal")


def test_no_bind_mounts(services: dict[str, dict[str, Any]]) -> None:
    """Data lives in named volumes; files arrive as ``configs`` or ``secrets``."""
    for name, service in services.items():
        for volume in service.get("volumes", []):
            assert volume["type"] == "volume", (name, volume)


def test_bundles_come_from_the_external_volume(
    prod: dict[str, Any], services: dict[str, dict[str, Any]]
) -> None:
    bundles = prod["volumes"]["serving-bundles"]
    assert bundles == {"name": "ml-serving-bundles", "external": True}
    for name in _APP_SERVICES:
        assert services[name]["volumes"] == [
            {
                "type": "volume",
                "source": "serving-bundles",
                "target": "/app/serving/models",
                "read_only": True,
                "volume": {},
            }
        ]


def test_monitoring_files_are_configs(services: dict[str, dict[str, Any]]) -> None:
    """Monitoring services get their files where the local stack mounts them."""
    prometheus = {c["target"] for c in services["prometheus"]["configs"]}
    assert prometheus == {
        "/etc/prometheus/prometheus.yml",
        "/etc/prometheus/alerts.yml",
    }
    provider = yaml.safe_load((_DASHBOARD_PROVIDERS / "dashboards.yml").read_text())
    dashboards = provider["providers"][0]["options"]["path"]
    grafana = {c["target"] for c in services["grafana"]["configs"]}
    assert grafana == {
        "/etc/grafana/provisioning/datasources/prometheus.yml",
        "/etc/grafana/provisioning/dashboards/dashboards.yml",
        f"{dashboards}/ml-api.json",
    }
    alertmanager = {c["target"] for c in services["alertmanager"]["configs"]}
    assert alertmanager == {
        "/etc/alertmanager/alertmanager.yml",
        "/etc/alertmanager/start.sh",
    }
    [sink] = services["alert-sink"]["configs"]
    assert sink["target"] == "/etc/nginx/nginx.conf"


def test_only_alertmanager_can_reach_a_webhook(
    services: dict[str, dict[str, Any]],
) -> None:
    """``backend`` has no route out; the sink doesn't need one."""
    assert set(services["alertmanager"]["networks"]) == {"backend", "frontend"}
    assert set(services["alert-sink"]["networks"]) == {"backend"}


def test_alert_receiver_defaults_to_the_sink(
    prod: dict[str, Any], services: dict[str, dict[str, Any]]
) -> None:
    """A deployment without a webhook secret still starts.

    Docker refuses to start a container whose secret file is missing, so the
    default is a file every host has.
    """
    alertmanager = services["alertmanager"]
    assert alertmanager["environment"] == {"ALERT_RECEIVER": "sink"}
    assert _secret_targets(alertmanager) == {f"{_SECRETS_DIR}/alert_webhook_url"}
    assert prod["secrets"]["alert_webhook_url"]["file"] == "/dev/null"


def test_webhook_url_comes_from_the_named_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALERT_RECEIVER", "slack")
    monkeypatch.setenv("ALERT_WEBHOOK_URL_FILE", "./secrets/alert_webhook_url")
    model = _config(_PROD_FILES)
    environment = model["services"]["alertmanager"]["environment"]
    assert environment == {"ALERT_RECEIVER": "slack"}
    file = model["secrets"]["alert_webhook_url"]["file"]
    assert file == str(REPO_ROOT / "secrets" / "alert_webhook_url")


def test_app_replicas_without_container_names(
    services: dict[str, dict[str, Any]],
) -> None:
    for name in _APP_SERVICES:
        assert services[name]["deploy"]["replicas"] == 2, name
    for name, service in services.items():
        assert "container_name" not in service, name


def test_gateway_resolves_every_replica() -> None:
    # nginx re-resolves `ml-api` and balances over every address it returns;
    # without `resolve` it would pin the replicas it saw at startup.
    conf = _NGINX_CONF.read_text()
    assert re.search(r"resolver 127\.0\.0\.11 valid=\d+s", conf)
    assert re.search(r"server ml-api:8000 resolve;", conf)


def test_every_service_is_hardened(services: dict[str, dict[str, Any]]) -> None:
    """Restart policy, log rotation, read-only root and no-new-privileges."""
    for name, service in services.items():
        # The one-shot service must stay stopped once it has finished.
        restart = "no" if name == "migrate" else "always"
        assert service["restart"] == restart, name
        assert service["logging"]["driver"] == "json-file", name
        assert set(service["logging"]["options"]) == {"max-size", "max-file"}, name
        assert service["read_only"] is True, name
        assert "no-new-privileges:true" in service["security_opt"], name
        limits = service["deploy"]["resources"]["limits"]
        assert {"cpus", "memory", "pids"} <= set(limits), name
    for name in (*_APP_SERVICES, "gateway", "migrate", "alertmanager", "alert-sink"):
        assert services[name]["cap_drop"] == ["ALL"], name


def test_limits_are_stricter(
    services: dict[str, dict[str, Any]],
    local_services: dict[str, dict[str, Any]],
) -> None:
    """No service gets more than locally; the replicated ones get less each."""
    for name in local_services:
        limits = services[name]["deploy"]["resources"]["limits"]
        local = local_services[name]["deploy"]["resources"]["limits"]
        assert float(limits["cpus"]) <= float(local["cpus"]), name
        assert int(limits["memory"]) <= int(local["memory"]), name
    for name in (*_APP_SERVICES, "postgres"):
        limits = services[name]["deploy"]["resources"]["limits"]
        local = local_services[name]["deploy"]["resources"]["limits"]
        assert float(limits["cpus"]) < float(local["cpus"]), name


def _secret_targets(service: dict[str, Any]) -> set[str]:
    return {secret["target"] for secret in service.get("secrets", [])}


def test_app_secrets_come_from_files(services: dict[str, dict[str, Any]]) -> None:
    """Keys and the app's passwords are secrets; the URLs have no password."""
    for name in _APP_SERVICES:
        service = services[name]
        env = service["environment"]
        assert _secret_targets(service) == {
            f"{_SECRETS_DIR}/api_keys",
            f"{_SECRETS_DIR}/app_db_password",
            _REDIS_SECRET,
        }
        assert env["API_KEYS_FILE"] == f"{_SECRETS_DIR}/api_keys"
        assert env["DATABASE_PASSWORD_FILE"] == f"{_SECRETS_DIR}/app_db_password"
        assert env["REDIS_PASSWORD_FILE"] == _REDIS_SECRET
        assert env["REDIS_URL"] == "redis://redis:6379/0", name
        assert "API_KEY" not in env, name
        assert "API_KEYS" not in env, name
        url = make_url(env["DATABASE_URL"])
        assert url.password is None, name
        assert (url.host, url.username) == ("postgres", "mlops_app")


def test_migrations_run_once_before_the_app(
    services: dict[str, dict[str, Any]],
) -> None:
    """``ml-api`` and the worker start only after ``migrate`` succeeds."""
    for name in _APP_SERVICES:
        dependencies = services[name]["depends_on"]
        assert set(dependencies) == {"migrate", "postgres", "redis"}, name
        condition = dependencies["migrate"]["condition"]
        assert condition == "service_completed_successfully", name
    assert services["ml-api"]["environment"]["DATABASE_MIGRATE_ON_STARTUP"] == "false"

    migrate = services["migrate"]
    assert migrate["build"] == services["ml-api"]["build"]
    assert migrate["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert migrate["deploy"].get("replicas", 1) == 1
    assert set(migrate["networks"]) == {"backend"}
    # The image's HEALTHCHECK asks an API that this container doesn't run.
    assert migrate["healthcheck"] == {"disable": True}


def test_only_migrate_connects_as_the_owner(
    services: dict[str, dict[str, Any]],
) -> None:
    """The owner's password reaches Postgres and ``migrate``, nothing else."""
    owner_secret = f"{_SECRETS_DIR}/postgres_password"
    holders = {
        name for name, svc in services.items() if owner_secret in _secret_targets(svc)
    }
    assert holders == {"migrate", "postgres"}

    migrate = services["migrate"]
    env = migrate["environment"]
    url = make_url(env["DATABASE_URL"])
    assert (url.username, url.password) == ("mlops", None)
    assert env["DATABASE_PASSWORD_FILE"] == owner_secret

    # The command creates the role that ml-api and the worker connect as.
    args = build_parser().parse_args(migrate["command"])
    app_env = services["ml-api"]["environment"]
    assert migrate["entrypoint"] == ["python", "-m", "models.db"]
    assert args.app_role == make_url(app_env["DATABASE_URL"]).username
    assert str(args.app_password_file) == app_env["DATABASE_PASSWORD_FILE"]
    assert str(args.app_password_file) in _secret_targets(migrate)


def test_postgres_and_grafana_passwords_are_secrets(
    services: dict[str, dict[str, Any]],
) -> None:
    postgres = services["postgres"]
    assert "POSTGRES_PASSWORD" not in postgres["environment"]
    assert (
        postgres["environment"]["POSTGRES_PASSWORD_FILE"]
        == f"{_SECRETS_DIR}/postgres_password"
    )
    assert _secret_targets(postgres) == {f"{_SECRETS_DIR}/postgres_password"}

    grafana = services["grafana"]
    assert "GF_SECURITY_ADMIN_PASSWORD" not in grafana["environment"]
    assert (
        grafana["environment"]["GF_SECURITY_ADMIN_PASSWORD__FILE"]
        == f"{_SECRETS_DIR}/grafana_admin_password"
    )
    assert grafana["environment"]["GF_AUTH_ANONYMOUS_ENABLED"] == "false"


def test_redis_requires_the_password_from_its_secret(
    prod: dict[str, Any],
    services: dict[str, dict[str, Any]],
    local_services: dict[str, dict[str, Any]],
) -> None:
    redis = services["redis"]
    assert _secret_targets(redis) == {_REDIS_SECRET}
    assert not redis.get("environment")
    assert prod["configs"]["redis-start"]["file"] == str(_REDIS_START)
    [config] = redis["configs"]
    assert redis["entrypoint"] == ["/bin/sh", config["target"]]
    assert redis["command"] == local_services["redis"]["command"]
    assert [mount.partition(":")[0] for mount in redis["tmpfs"]] == ["/tmp"]
    healthcheck = redis["healthcheck"]
    assert healthcheck["test"] == ["CMD", "/bin/sh", config["target"], "health"]
    assert healthcheck["retries"] == local_services["redis"]["healthcheck"]["retries"]


def test_every_redis_client_gets_the_password(
    services: dict[str, dict[str, Any]],
) -> None:
    clients = {
        name
        for name, service in services.items()
        if "REDIS_URL" in service.get("environment", {})
    }
    holders = {
        name
        for name, service in services.items()
        if _REDIS_SECRET in _secret_targets(service)
    }
    assert clients == set(_APP_SERVICES)
    assert holders == clients | {"redis"}


def _run_redis_start(
    tmp_path: Path, content: bytes | None, *args: str, reply: str = "PONG"
) -> subprocess.CompletedProcess[str]:
    """Run ``start.sh`` with its container paths moved under ``tmp_path``.

    Stand-ins for the image's commands print what they were given.
    """
    secret = tmp_path / "redis_password"
    if content is not None:
        secret.write_bytes(content)
    script = _REDIS_START.read_text(encoding="utf-8")
    assert _REDIS_SECRET in script and _REDIS_CONFIG in script
    script = script.replace(_REDIS_SECRET, str(secret))
    script = script.replace(_REDIS_CONFIG, str(tmp_path / "redis.conf"))
    (tmp_path / "start.sh").write_text(script, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stand_ins = {
        "docker-entrypoint.sh": 'echo "$@"',
        "redis-cli": f'printf %s "$REDISCLI_AUTH" >"{tmp_path}/auth"; echo {reply}',
        "id": "echo 0",
        "chown": f'echo "$@" >"{tmp_path}/chown"',
    }
    for name, body in stand_ins.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run(
        ["sh", str(tmp_path / "start.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
def test_redis_start_writes_a_private_requirepass_config(
    tmp_path: Path, ending: bytes
) -> None:
    password = b' p@ss"w\\o$rd* '
    result = _run_redis_start(
        tmp_path, password + ending, "redis-server", "--appendonly", "yes"
    )
    assert result.returncode == 0, result.stderr
    config = tmp_path / "redis.conf"
    assert result.stdout.strip() == f"redis-server {config} --appendonly yes"
    assert result.stderr == ""
    assert config.read_text() == 'requirepass " p@ss\\"w\\\\o$rd* "\n'
    assert config.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "chown").read_text().split() == ["redis", str(config)]


def test_redis_healthcheck_authenticates_through_rediscli_auth(
    tmp_path: Path,
) -> None:
    result = _run_redis_start(tmp_path, b"hunter2\n", "health")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "auth").read_text() == "hunter2"
    assert "hunter2" not in result.stdout + result.stderr
    assert not (tmp_path / "redis.conf").exists()

    refused = _run_redis_start(tmp_path, b"hunter2\n", "health", reply="NOAUTH")
    assert refused.returncode != 0


@pytest.mark.parametrize("content", [None, b"", b"\n", b"one\ntwo\n", b"one\n\n"])
def test_redis_start_refuses_an_unusable_secret(
    tmp_path: Path, content: bytes | None
) -> None:
    result = _run_redis_start(tmp_path, content, "redis-server")
    assert result.returncode == 64
    assert "redis_password secret" in result.stderr
    assert not (tmp_path / "redis.conf").exists()


def test_redis_start_refuses_other_commands(tmp_path: Path) -> None:
    assert _run_redis_start(tmp_path, b"hunter2", "sh").returncode == 64


def test_secrets_are_files_under_secrets_dir(prod: dict[str, Any]) -> None:
    # Optional: see test_alert_receiver_defaults_to_the_sink.
    required = prod["secrets"].keys() - {"alert_webhook_url"}
    for name in required:
        secret = prod["secrets"][name]
        assert secret["file"] == str(REPO_ROOT / "secrets" / name), name


def test_no_secret_values_in_the_environment(
    services: dict[str, dict[str, Any]],
) -> None:
    """Secret-like variables hold a ``/run/secrets`` path or nothing."""
    for name, service in services.items():
        for key, value in service.get("environment", {}).items():
            if any(word in key for word in ("PASSWORD", "API_KEY", "SECRET")):
                assert not value or value.startswith(f"{_SECRETS_DIR}/"), (name, key)


def test_make_targets_pin_the_production_project() -> None:
    """``make prod-*`` passes ``-p``, which beats ``COMPOSE_PROJECT_NAME``.

    Compose ranks ``COMPOSE_PROJECT_NAME`` from the shell or ``.env`` above the
    file's ``name:``, so without ``-p`` the targets could act on the local
    stack and its ``pgdata`` volume.
    """
    makefile = (REPO_ROOT / "Makefile").read_text()
    line = next(
        row for row in makefile.splitlines() if row.startswith("COMPOSE_PROD :=")
    )
    assert " -p $(PROD_PROJECT) " in line
    assert "PROD_PROJECT ?= ml-prod" in makefile


def _make_dry_run(target: str, *variables: str) -> str:
    """Return the command ``make`` would run for ``target``."""
    if shutil.which("make") is None:
        pytest.skip("make not found")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"COMPOSE_EXTRAS", "PROD_PROJECT", "MAKEFLAGS", "MFLAGS"}
    }
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", target, *variables],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


_PROD_COMMAND = (
    "docker compose -p ml-prod -f docker-compose.yml -f docker-compose.prod.yml"
)


@pytest.mark.parametrize(
    ("target", "command"),
    [
        ("api-up", "docker compose up -d --build --wait"),
        (
            "api-down",
            "docker compose stop gateway ml-api worker redis prometheus "
            "alertmanager alert-sink grafana",
        ),
        ("prod-up", f"{_PROD_COMMAND} up -d --build --wait"),
        ("prod-down", f"{_PROD_COMMAND} --profile monitoring down"),
    ],
)
def test_compose_targets_without_extras(target: str, command: str) -> None:
    assert _make_dry_run(target) == command


@pytest.mark.parametrize("extras", ["tls,backup", "tls backup"])
def test_compose_extras_extend_both_stacks(extras: str) -> None:
    variable = f"COMPOSE_EXTRAS={extras}"
    files = "-f compose/tls.yml -f compose/backup.yml"
    # compose/backup.prod.yml exists, so production gets it as well.
    prod_files = f"{files} -f compose/backup.prod.yml"
    local = f"docker compose -f docker-compose.yml {files}"
    assert _make_dry_run("api-up", variable) == f"{local} up -d --build --wait"
    assert f"{local} stop" in _make_dry_run("api-down", variable)
    assert (
        _make_dry_run("prod-up", variable)
        == f"{_PROD_COMMAND} {prod_files} up -d --build --wait"
    )
    assert (
        _make_dry_run("prod-down", variable)
        == f"{_PROD_COMMAND} {prod_files} --profile monitoring down"
    )


def test_api_down_stops_profiled_extras(tmp_path: Path) -> None:
    """``api-down`` stops override services even when their profile is off."""
    docker = shutil.which("docker")
    if docker is None or shutil.which("make") is None:
        pytest.skip("Docker CLI or make not found")
    docker_compose("version")
    (tmp_path / "compose").mkdir()
    (tmp_path / "docker-compose.yml").write_text(
        "services:\n"
        "  postgres: {image: busybox:1.37}\n"
        "  gateway: {image: busybox:1.37}\n"
    )
    (tmp_path / "compose" / "sample.yml").write_text(
        "services:\n  sample: {image: busybox:1.37, profiles: [sample]}\n"
    )
    stopped = tmp_path / "stopped"
    fake = tmp_path / "bin" / "docker"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        f'  *" stop "*) echo "$@" > "{stopped}" ;;\n'
        f'  *) exec "{docker}" "$@" ;;\n'
        "esac\n"
    )
    fake.chmod(0o755)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"COMPOSE_PROFILES", "MAKEFLAGS", "MFLAGS"}
    }
    env["PATH"] = f"{fake.parent}{os.pathsep}{env['PATH']}"
    result = subprocess.run(
        [
            "make",
            "-f",
            str(REPO_ROOT / "Makefile"),
            "api-down",
            "COMPOSE_EXTRAS=sample",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    services = stopped.read_text().split(" stop ", 1)[1].split()
    assert sorted(services) == ["gateway", "sample"]


def test_makefile_includes_optional_targets() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text()
    assert makefile.index("-include mk/*.mk") > makefile.index("COMPOSE_PROD :=")


@pytest.fixture
def extra(tmp_path: Path) -> Path:
    """Return a throwaway override that adds one service."""
    override = tmp_path / "sample.yml"
    override.write_text(
        "services:\n"
        "  sample:\n"
        "    image: busybox:1.37\n"
        "    environment:\n"
        "      A: ${SAMPLE_SETTING:-1}\n"
        "      B: ${GATEWAY_PORT:-8000}\n"
    )
    return override


def test_extra_variables_may_be_documented_beside_the_override(extra: Path) -> None:
    assert undocumented_extra_variables(extra) == ["SAMPLE_SETTING"]
    extra.with_suffix(".env.example").write_text("# SAMPLE_SETTING=1\n")
    assert undocumented_extra_variables(extra) == []


def test_render_compose_extra_merges_the_override(extra: Path) -> None:
    local = render_compose_extra(extra)
    assert "sample" in local["services"]
    assert "prometheus" not in local["services"]

    prod = render_compose_extra(extra, prod=True, profiles=("monitoring",))
    assert prod["name"] == "ml-prod"
    assert {"sample", "prometheus"} <= set(prod["services"])
