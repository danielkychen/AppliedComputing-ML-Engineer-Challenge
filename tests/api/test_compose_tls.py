"""Checks for the optional HTTPS override ``compose/tls.yml``.

The tests render the override on the local and the production stack and check
what Compose will run. The rules that keep a client from choosing its own
address span three files, so the last tests read the Caddyfile and the Nginx
config too. CI validates the syntax of both with the real programs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.api.compose_helpers import (
    REPO_ROOT,
    render_compose_extra,
    undocumented_extra_variables,
)

_CADDYFILE = REPO_ROOT / "docker" / "caddy" / "Caddyfile"
_NGINX_CONF = REPO_ROOT / "docker" / "gateway" / "nginx.conf"
_BEHIND_PROXY_CONF = REPO_ROOT / "docker" / "gateway" / "behind-proxy.conf"


@pytest.fixture(scope="module", params=[False, True], ids=["local", "prod"])
def model(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Return the merged model of one stack with the override."""
    return render_compose_extra("tls", prod=request.param)


@pytest.fixture(scope="module")
def caddy(model: dict[str, Any]) -> dict[str, Any]:
    """Return the ``caddy`` service."""
    return model["services"]["caddy"]


def _directives(path: Path) -> str:
    """Return a config file without its comments and blank lines."""
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    return "\n".join(line for line in lines if line)


def _config_files(model: dict[str, Any], service: str) -> dict[str, Path]:
    """Return the repository files a service mounts as configs, by target."""
    return {
        config["target"]: Path(model["configs"][config["source"]]["file"])
        for config in model["services"][service].get("configs", [])
    }


def _published(service: dict[str, Any]) -> set[tuple[str, int, str]]:
    """Return ``(host port, container port, protocol)`` of a service's ports."""
    return {
        (port["published"], port["target"], port["protocol"])
        for port in service.get("ports", [])
    }


def test_every_variable_is_documented() -> None:
    assert undocumented_extra_variables("tls") == []


def test_caddy_replaces_the_gateway_as_the_entry_point(
    model: dict[str, Any], caddy: dict[str, Any]
) -> None:
    assert _published(caddy) == {
        ("80", 80, "tcp"),
        ("443", 443, "tcp"),
        ("443", 443, "udp"),
    }
    # The gateway and ml-api trust forwarded headers from private addresses,
    # which is only safe while neither has a host port.
    for name in ("gateway", "ml-api"):
        assert not model["services"][name].get("ports"), name


def test_host_ports_are_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Caddy listens on the published HTTPS port, so its redirects name it."""
    monkeypatch.setenv("TLS_HTTP_PORT", "8080")
    monkeypatch.setenv("TLS_HTTPS_PORT", "8443")
    caddy = render_compose_extra("tls")["services"]["caddy"]
    assert _published(caddy) == {
        ("8080", 80, "tcp"),
        ("8443", 8443, "tcp"),
        ("8443", 8443, "udp"),
    }
    assert caddy["environment"]["TLS_HTTPS_PORT"] == "8443"


def test_domain_defaults_to_localhost(
    caddy: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert caddy["environment"]["TLS_DOMAIN"] == "localhost"
    monkeypatch.setenv("TLS_DOMAIN", "api.example.com")
    services = render_compose_extra("tls")["services"]
    assert services["caddy"]["environment"]["TLS_DOMAIN"] == "api.example.com"


def test_caddy_is_hardened(caddy: dict[str, Any]) -> None:
    """The override follows the production rules on both stacks."""
    assert caddy["read_only"] is True
    assert "no-new-privileges:true" in caddy["security_opt"]
    assert caddy["cap_drop"] == ["ALL"]
    assert caddy["cap_add"] == ["NET_BIND_SERVICE"]
    assert caddy["logging"]["driver"] == "json-file"
    assert set(caddy["logging"]["options"]) == {"max-size", "max-file"}
    limits = caddy["deploy"]["resources"]["limits"]
    assert float(limits["cpus"]) > 0
    assert int(limits["memory"]) > 0
    assert limits["pids"] > 0
    assert caddy["healthcheck"]["test"]
    assert re.fullmatch(r"caddy:\d+\.\d+\.\d+-alpine", caddy["image"])


def test_certificates_live_in_a_named_volume(
    model: dict[str, Any], caddy: dict[str, Any]
) -> None:
    mounts = [(v["type"], v["source"], v["target"]) for v in caddy["volumes"]]
    assert mounts == [("volume", "caddydata", "/data")]
    assert "caddydata" in model["volumes"]


def test_caddy_reaches_only_the_gateway(caddy: dict[str, Any]) -> None:
    """Caddy stays off ``backend``, where Redis and Postgres are."""
    assert set(caddy["networks"]) == {"frontend"}
    assert caddy["depends_on"]["gateway"]["condition"] == "service_healthy"


def test_config_files_are_mounted_where_they_are_read(model: dict[str, Any]) -> None:
    assert _config_files(model, "caddy") == {"/etc/caddy/Caddyfile": _CADDYFILE}
    ((target, source),) = _config_files(model, "gateway").items()
    assert source == _BEHIND_PROXY_CONF
    (pattern,) = re.findall(r"include\s+(\S*\*\S*);", _directives(_NGINX_CONF))
    assert Path(target).match(pattern)


def test_gateway_alone_trusts_no_forwarded_header() -> None:
    """The base config must not believe a client that connects directly."""
    conf = _directives(_NGINX_CONF)
    assert "real_ip" not in conf
    assert "$http_x_forwarded_proto" not in conf
    assert "set $forwarded_proto $scheme;" in conf
    # The included file replaces the variable, so it has to come later.
    assert conf.index("set $forwarded_proto") < conf.index("/etc/nginx/server.d/")


def test_each_hop_trusts_only_the_one_before_it(model: dict[str, Any]) -> None:
    """Caddy trusts nobody; the gateway and Uvicorn trust the same ranges."""
    assert "trusted_proxies" not in _directives(_CADDYFILE)

    snippet = _directives(_BEHIND_PROXY_CONF)
    ranges = re.findall(r"set_real_ip_from\s+(\S+);", snippet)
    assert ranges == ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
    assert re.search(r"real_ip_header\s+X-Forwarded-For;", snippet)
    assert "real_ip_recursive off;" in snippet
    assert "set $forwarded_proto $http_x_forwarded_proto;" in snippet

    environment = model["services"]["ml-api"]["environment"]
    assert environment["FORWARDED_ALLOW_IPS"].split(",") == ranges
