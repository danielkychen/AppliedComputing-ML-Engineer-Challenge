"""Checks for the OpenBao override in ``compose/`` and its rendering template.

The Compose tests read the merged model on the local and the production stack.
The script tests run ``docker/vault/vault.sh`` and ``agent.sh`` with a stand-in
for ``bao``. Where the ``bao`` binary is installed, one more test renders with
the real agent.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from scripts.vault import (
    MOUNT,
    VALUE_KEY,
    VAULT_SCRIPT,
    Compose,
    Vault,
    unpack,
)
from tests.api.compose_helpers import (
    REPO_ROOT,
    render_compose_extra,
    undocumented_extra_variables,
)

_VAULT_DIR = REPO_ROOT / "docker" / "vault"
_TEMPLATE = _VAULT_DIR / "secret.tmpl"

both_stacks = pytest.mark.parametrize("prod", [False, True], ids=["local", "prod"])


# --- Compose files ---------------------------------------------------------


def _model(*, prod: bool) -> dict[str, Any]:
    """Return the merged model with the agent's profile on."""
    return render_compose_extra("vault", prod=prod, profiles=("vault-agent",))


@pytest.mark.parametrize("name", ["vault", "vault.prod"])
def test_every_variable_is_documented(name: str) -> None:
    assert undocumented_extra_variables(name) == []


@both_stacks
@pytest.mark.parametrize("name", ["vault", "vault-agent"])
def test_service_is_hardened(name: str, prod: bool) -> None:
    """Both stacks follow the production rules."""
    service = _model(prod=prod)["services"][name]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "cap_add" not in service
    assert service["security_opt"] == ["no-new-privileges:true"]
    # The image's own user, which isn't root.
    assert "user" not in service
    assert service["init"] is True
    assert set(service["logging"]["options"]) == {"max-size", "max-file"}
    limits = service["deploy"]["resources"]["limits"]
    assert float(limits["cpus"]) > 0
    assert int(limits["memory"]) > 0
    assert limits["pids"] > 0
    assert "ports" not in service
    assert "secrets" not in service
    assert re.fullmatch(r"openbao/openbao:2\.6\.\d+", service["image"])
    assert set(service["networks"]) == {"vault"}


@both_stacks
def test_server_keeps_file_storage_in_a_named_volume(prod: bool) -> None:
    model = _model(prod=prod)
    vault = model["services"]["vault"]
    assert vault["restart"] == ("always" if prod else "unless-stopped")
    [volume] = vault["volumes"]
    assert (volume["type"], volume["source"], volume["target"]) == (
        "volume",
        "vaultdata",
        "/openbao/file",
    )
    assert model["networks"]["vault"]["internal"] is True
    assert vault["healthcheck"]["test"] == ["CMD", "sh", VAULT_SCRIPT, "health"]
    targets = {config["target"] for config in vault["configs"]}
    assert VAULT_SCRIPT in targets
    assert vault["entrypoint"] == [
        "bao",
        "server",
        "-config=/openbao/config/server.hcl",
    ]
    assert "/openbao/config/server.hcl" in targets
    server = (_VAULT_DIR / "server.hcl").read_text()
    assert re.search(r'storage "file" \{\s*path = "/openbao/file"', server)


@both_stacks
def test_agent_runs_only_on_demand(prod: bool) -> None:
    """``up`` leaves the one-shot agent alone."""
    assert "vault-agent" not in render_compose_extra("vault", prod=prod)["services"]
    agent = _model(prod=prod)["services"]["vault-agent"]
    assert agent["restart"] == "no"
    assert "volumes" not in agent
    assert agent["entrypoint"] == ["sh", "/etc/vault-agent/agent.sh"]
    assert {config["target"] for config in agent["configs"]} == {
        f"/etc/vault-agent/{name}" for name in ("agent.sh", "agent.hcl", "secret.tmpl")
    }


def test_unseal_folder_stays_out_of_git_and_images() -> None:
    assert "/.vault/" in (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert ".vault" in (REPO_ROOT / ".dockerignore").read_text().splitlines()


@pytest.mark.parametrize("command", ["up", "seed", "down"])
def test_make_targets(command: str) -> None:
    if shutil.which("make") is None:
        pytest.skip("make not found")
    ignored = {"COMPOSE_EXTRAS", "PROD_PROJECT", "MAKEFLAGS", "MFLAGS"}
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", f"vault-{command}"],
        cwd=REPO_ROOT,
        env={k: v for k, v in os.environ.items() if k not in ignored},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        f"uv run python -m scripts.vault {command} --project ml-prod"
    )


# --- Rendering template ----------------------------------------------------


def test_template_decodes_the_stored_value() -> None:
    """The template reads what ``scripts/vault.py`` writes, and adds nothing."""
    assert _TEMPLATE.read_text() == (
        f'{{{{- with secret "{MOUNT}/data/SECRET_NAME" }}}}'
        f"{{{{ .Data.data.{VALUE_KEY} | base64Decode }}}}"
        "{{ end -}}\n"
    )


# Logs what it was given and renders each template's path as its output.
_AGENT_STUB = r"""#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path
config = Path(sys.argv[2].removeprefix("-config=")).read_text()
token = Path(re.search(r'token_file_path = "(.+)"', config).group(1)).read_text()
blocks = re.findall(r'source\s+= "(.+)"\n\s+destination\s+= "(.+)"', config)
seen = {"argv": sys.argv, "token": token, "config": config, "templates": []}
for source, destination in blocks:
    seen["templates"].append(Path(source).read_text())
    if not os.environ.get("SKIP"):
        Path(destination).write_bytes(b"line1\nline2\r\n")
Path(os.environ["STUB_LOG"]).write_text(json.dumps(seen))
print("agent log")
sys.exit(int(os.environ.get("EXIT", "0")))
"""


@pytest.fixture
def stub_env(tmp_path: Path) -> dict[str, str]:
    """Return an environment with a stand-in ``bao`` on ``PATH``."""
    if shutil.which("sh") is None or shutil.which("timeout") is None:
        pytest.skip("sh or timeout not found")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "TMPDIR": str(work),
        "VAULT_AGENT_CONFIG_DIR": str(_VAULT_DIR),
        "STUB_LOG": str(tmp_path / "seen.json"),
    }


def _stub(env: dict[str, str], body: str) -> None:
    stub = Path(env["PATH"].split(os.pathsep)[0]) / "bao"
    stub.write_text(body)
    stub.chmod(0o755)


def _agent(env: dict[str, str], stdin: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["sh", str(_VAULT_DIR / "agent.sh")],
        input=stdin.encode(),
        env=env,
        capture_output=True,
        check=False,
        timeout=60,
    )


def test_agent_renders_one_template_per_secret(stub_env: dict[str, str]) -> None:
    _stub(stub_env, _AGENT_STUB)
    names = ["api_keys", "postgres_password"]
    result = _agent(stub_env, "s.token\n" + "".join(f"{n}\n" for n in names))
    assert result.returncode == 0, result.stderr
    assert unpack(result.stdout, names) == dict.fromkeys(names, b"line1\nline2\r\n")
    assert b"agent log" in result.stderr
    seen = json.loads(Path(stub_env["STUB_LOG"]).read_text())
    assert seen["token"] == "s.token"
    assert "s.token" not in " ".join(seen["argv"]) + seen["config"]
    assert seen["templates"] == [
        _TEMPLATE.read_text().replace("SECRET_NAME", name) for name in names
    ]
    assert "exit_after_auth = true" in seen["config"]
    assert seen["config"].count("error_on_missing_key = true") == 2
    assert list(Path(stub_env["TMPDIR"]).iterdir()) == []


@pytest.mark.parametrize(
    "stdin", ["", "\napi_keys\n", "s.token\n", "s.token\n../x\n", "s.token\n-x\n"]
)
def test_agent_refuses_bad_input(stub_env: dict[str, str], stdin: str) -> None:
    _stub(stub_env, _AGENT_STUB)
    result = _agent(stub_env, stdin)
    assert result.returncode == 64
    assert result.stdout == b""
    assert not Path(stub_env["STUB_LOG"]).exists()
    assert list(Path(stub_env["TMPDIR"]).iterdir()) == []


@pytest.mark.parametrize("failure", [{"EXIT": "1"}, {"SKIP": "1"}])
def test_agent_failure_returns_no_archive(
    stub_env: dict[str, str], failure: dict[str, str]
) -> None:
    _stub(stub_env, _AGENT_STUB)
    result = _agent(stub_env | failure, "s.token\napi_keys\n")
    assert result.returncode == 1
    assert result.stdout == b""


def test_cli_takes_the_token_from_stdin(stub_env: dict[str, str]) -> None:
    _stub(stub_env, '#!/bin/sh\necho "$*|${BAO_TOKEN:-none}"\ncat\n')
    script = ["sh", str(_VAULT_DIR / "vault.sh"), "cli", "write", "x", "-"]
    result = subprocess.run(
        script,
        input=b's.token\n{"a": 1}',
        env=stub_env,
        capture_output=True,
        check=True,
    )
    assert result.stdout == b'write x -|s.token\n{"a": 1}'
    result = subprocess.run(
        script,
        input=b"\n",
        env=stub_env | {"BAO_TOKEN": "stale"},
        capture_output=True,
        check=True,
    )
    assert result.stdout == b"write x -|none\n"


@pytest.mark.parametrize(("status", "healthy"), [(0, True), (2, True), (1, False)])
def test_health_accepts_a_sealed_server(
    stub_env: dict[str, str], status: int, healthy: bool
) -> None:
    _stub(stub_env, f"#!/bin/sh\nexit {status}\n")
    result = subprocess.run(
        ["sh", str(_VAULT_DIR / "vault.sh"), "health"], env=stub_env, check=False
    )
    assert (result.returncode == 0) is healthy


# --- Real OpenBao ----------------------------------------------------------


class _LocalBao(Compose):
    """Runs the vault scripts against an OpenBao server on this machine."""

    def __init__(self, env: dict[str, str]) -> None:
        super().__init__("test")
        self.env = env

    def cli(self, args, token="", body=b""):
        return subprocess.run(
            ["sh", str(_VAULT_DIR / "vault.sh"), "cli", *args],
            input=token.encode() + b"\n" + body,
            env=self.env,
            capture_output=True,
            check=False,
        )

    def render(self, token, names):
        result = _agent(self.env, "".join(f"{line}\n" for line in (token, *names)))
        assert result.returncode == 0, result.stderr
        return result.stdout


@pytest.fixture
def local_bao(tmp_path: Path) -> Iterator[Vault]:
    """Start OpenBao with the shipped configuration on a free port."""
    if shutil.which("bao") is None:
        pytest.skip("OpenBao binary not found")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    address = f"127.0.0.1:{port}"
    data = tmp_path / "data"
    data.mkdir()
    config = tmp_path / "config"
    config.mkdir()
    for name in ("server.hcl", "agent.hcl", "secret.tmpl"):
        text = (_VAULT_DIR / name).read_text()
        text = text.replace("/openbao/file", str(data))
        text = text.replace("0.0.0.0:8200", address).replace("vault:8200", address)
        (config / name).write_text(text)
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "BAO_ADDR": f"http://{address}",
        "VAULT_AGENT_CONFIG_DIR": str(config),
    }
    server = subprocess.Popen(
        ["bao", "server", f"-config={config / 'server.hcl'}"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        health = ["sh", str(_VAULT_DIR / "vault.sh"), "health"]
        deadline = time.monotonic() + 20
        while subprocess.run(health, env=env, check=False).returncode:
            assert time.monotonic() < deadline and server.poll() is None
            time.sleep(0.1)
        vault = Vault(_LocalBao(env))
        credentials = vault.initialise()
        vault.unseal(credentials.unseal_key)
        vault.login(credentials)
        vault.configure()
        yield vault
    finally:
        server.terminate()
        server.wait(timeout=20)


def test_real_agent_renders_exact_bytes(local_bao: Vault) -> None:
    values = {
        "api_keys": b"a" * 64 + b":internal:inference\n" + b"b" * 64 + b":free\n",
        "empty": b"",
        "odd": b'  {{ x }} "q" \\ \r\n\x00\xff\n\n',
    }
    assert local_bao.names() == set()
    for name, value in values.items():
        local_bao.put(name, value)
    assert local_bao.names() == set(values)
    assert local_bao.get("odd").value == values["odd"]
    assert local_bao.render(list(values)) == values
