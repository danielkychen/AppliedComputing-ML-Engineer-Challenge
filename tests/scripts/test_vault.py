"""Tests for ``scripts/vault.py``, with an in-memory stand-in for OpenBao."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest

from api.settings import hash_api_key
from scripts import vault as vault_module
from scripts.vault import (
    MOUNT,
    VALUE_KEY,
    Compose,
    VaultError,
    decode_value,
    encode_value,
    load_credentials,
    run,
    unpack,
)
from tests.api.compose_helpers import PROD_COMPOSE_FILE

_ROOT = "s.root-token"
_KEY = "unseal-key-value"
_AGENT = "s.agent-token"
_PROD_SECRETS = {
    "api_keys",
    "app_db_password",
    "postgres_password",
    "redis_password",
    "grafana_admin_password",
}


def _tar(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, value in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(value)
            tar.addfile(info, io.BytesIO(value))
    return buffer.getvalue()


def _done(output: Any = "", code: int = 0, err: str = ""):
    if not isinstance(output, str):
        output = json.dumps(output)
    return subprocess.CompletedProcess([], code, output.encode(), err.encode())


class FakeCompose(Compose):
    """OpenBao's CLI, reduced to what ``scripts/vault.py`` uses."""

    def __init__(self) -> None:
        super().__init__("ml-test")
        self.running = False
        self.initialized = False
        self.sealed = True
        self.mounts: dict[str, Any] = {}
        self.store: dict[str, tuple[dict[str, str] | None, int]] = {}
        self.calls: list[list[str]] = []
        self.volumes: set[str] = set()
        self.revoked: list[str] = []
        self.tamper = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False
        self.sealed = True

    def volume_exists(self, volume: str) -> bool:
        return volume in self.volumes

    def cli(self, args, token="", body=b""):
        args = list(args)
        self.calls.append(args)
        if not self.running:
            return _done(code=1, err="service vault is not running")
        words = [arg for arg in args if not arg.startswith("-")]
        if words == ["status"]:
            status = {"initialized": self.initialized, "sealed": self.sealed}
            return _done(status, 2 if self.sealed else 0)
        if words == ["operator", "init"]:
            assert not self.initialized
            self.initialized = True
            return _done({"unseal_keys_b64": [_KEY], "root_token": _ROOT})
        if words == ["write", "sys/unseal"]:
            if json.loads(body)["key"] != _KEY:
                return _done(code=2, err="invalid key")
            self.sealed = False
            return _done({"data": {"sealed": False}})
        if words == ["token", "revoke"]:
            self.revoked.append(token)
            return _done()
        if token != _ROOT:
            return _done(code=2, err="permission denied")
        match words:
            case ["secrets", "list"]:
                return _done(self.mounts)
            case ["secrets", "enable", "kv-v2"]:
                self.mounts[f"{MOUNT}/"] = {"type": "kv", "options": {"version": "2"}}
            case ["policy", "write", _]:
                assert b'capabilities = ["read"]' in body
            case ["token", "create"]:
                return _done({"auth": {"client_token": _AGENT}})
            case ["list", _]:
                if not self.store:
                    return _done("{}", 2)
                return _done(sorted(self.store))
            case ["read", path]:
                data, version = self.store[path.rsplit("/", 1)[1]]
                return _done({"data": {"data": data, "metadata": {"version": version}}})
            case ["write", path]:
                name = path.rsplit("/", 1)[1]
                request = json.loads(body)
                current = self.store.get(name, (None, 0))[1]
                if request["options"]["cas"] != current:
                    return _done(code=2, err="check-and-set failed")
                self.store[name] = (request["data"], current + 1)
            case _:
                raise AssertionError(args)
        return _done()

    def value(self, name: str) -> bytes:
        data = self.store[name][0]
        assert data is not None
        return decode_value(name, data[VALUE_KEY])

    def render(self, token, names):
        assert token == _AGENT
        files = {name: self.value(name) for name in names}
        if self.tamper:
            files = {name: value + b"\n" for name, value in files.items()}
        return _tar(files)


class Setup:
    """A copy of the production Compose file with its own vault."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.compose_file = root / "docker-compose.prod.yml"
        self.compose_file.write_text(PROD_COMPOSE_FILE.read_text())
        self.compose = FakeCompose()
        self.state = root / ".vault" / "ml-test"
        self.secrets = root / "secrets"

    def __call__(self, command: str, **env: str) -> None:
        run(
            command,
            self.compose,
            self.state,
            compose_file=self.compose_file,
            project_dir=self.root,
            environ=env,
        )

    def write(self, name: str, value: bytes) -> Path:
        self.secrets.mkdir(mode=0o700, exist_ok=True)
        path = self.secrets / name
        path.write_bytes(value)
        return path


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def test_up_initialises_once_and_unseals_again(setup: Setup) -> None:
    setup("up")
    credentials = load_credentials(setup.state)
    assert credentials is not None
    assert (credentials.unseal_key, credentials.root_token) == (_KEY, _ROOT)
    assert _mode(setup.state) == 0o700
    assert _mode(setup.state / "init.json") == 0o600
    assert _ROOT not in repr(credentials)
    setup("up")
    setup("down")
    setup("up")
    assert not setup.compose.sealed
    inits = [call for call in setup.compose.calls if call[:2] == ["operator", "init"]]
    assert len(inits) == 1
    assert not setup.secrets.exists()


def test_up_refuses_a_lost_volume_or_a_lost_key(setup: Setup) -> None:
    setup("up")
    setup.compose.initialized = False
    with pytest.raises(VaultError, match="earlier vault"):
        setup("up")
    setup.compose.initialized = True
    (setup.state / "init.json").unlink()
    with pytest.raises(VaultError, match="is missing"):
        setup("up")


def test_seed_needs_an_unsealed_vault(setup: Setup) -> None:
    with pytest.raises(VaultError, match="make vault-up"):
        setup("seed")
    setup("up")
    setup.compose.sealed = True
    with pytest.raises(VaultError, match="isn't unsealed"):
        setup("seed")


def test_seed_generates_and_renders_once(
    setup: Setup, capsys: pytest.CaptureFixture[str]
) -> None:
    setup("up")
    setup("seed")
    output = capsys.readouterr().out
    assert set(setup.compose.store) == _PROD_SECRETS
    assert {path.name for path in setup.secrets.iterdir()} == _PROD_SECRETS
    assert _mode(setup.secrets) == 0o700
    for name in _PROD_SECRETS:
        path = setup.secrets / name
        assert _mode(path) == 0o644
        assert path.read_bytes() == setup.compose.value(name)
    keys = setup.compose.value("api_keys").decode()
    assert keys.count("\n") == 2
    printed = [
        line.split(": ")[1] for line in output.splitlines() if "(internal)" in line
    ]
    assert len(printed) == 2
    assert all(hash_api_key(key) in keys for key in printed)
    assert "Skipped alert_webhook_url" in output
    assert "ALERT_WEBHOOK_URL_FILE=./secrets/alert_webhook_url" in output
    for secret in (_ROOT, _KEY, _AGENT, setup.compose.value("redis_password").decode()):
        assert secret not in output
    assert setup.compose.revoked == [_AGENT]

    before = dict(setup.compose.store)
    setup("seed")
    assert setup.compose.store == before
    assert "API keys" not in capsys.readouterr().out


def test_seed_stores_existing_files_exactly(setup: Setup) -> None:
    original = b"abc:internal:admin\r\ndef:free\n\n"
    setup.write("api_keys", original)
    setup.write("postgres_password", b"existing")
    setup("up")
    setup("seed")
    assert setup.compose.value("api_keys") == original
    assert setup.compose.value("postgres_password") == b"existing"
    for path in setup.secrets.iterdir():
        path.unlink()
    setup("up")
    assert (setup.secrets / "api_keys").read_bytes() == original
    assert (setup.secrets / "postgres_password").read_bytes() == b"existing"


def test_secrets_added_later_are_picked_up(setup: Setup, tmp_path: Path) -> None:
    text = setup.compose_file.read_text().replace(
        "secrets:\n  api_keys:",
        "secrets:\n  new_password:\n    file: ${SECRETS_DIR:-./secrets}/new_password\n"
        "  api_keys:",
    )
    setup.compose_file.write_text(text)
    folder = tmp_path / "elsewhere"
    setup("up", SECRETS_DIR=str(folder))
    setup("seed", SECRETS_DIR=str(folder))
    assert (folder / "new_password").read_bytes() == setup.compose.value("new_password")
    assert _mode(folder) == 0o700


def test_conflicts_change_nothing_until_replaced(setup: Setup) -> None:
    setup("up")
    setup("seed")
    stored = setup.compose.value("postgres_password")
    path = setup.write("postgres_password", b"other")
    (setup.secrets / "redis_password").unlink()
    for command in ("up", "seed"):
        with pytest.raises(VaultError, match="VAULT_REPLACE"):
            setup(command)
        assert path.read_bytes() == b"other"
        assert setup.compose.value("postgres_password") == stored
        assert not (setup.secrets / "redis_password").exists()
    with pytest.raises(VaultError, match="no active secret"):
        setup("seed", VAULT_REPLACE="nope")
    with pytest.raises(VaultError, match="only works"):
        setup("up", VAULT_REPLACE="postgres_password")
    setup("seed", VAULT_REPLACE="postgres_password")
    assert setup.compose.value("postgres_password") == b"other"
    assert (setup.secrets / "redis_password").exists()


def test_webhook_url_can_be_filled_in(
    setup: Setup, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"ALERT_WEBHOOK_URL_FILE": "./secrets/alert_webhook_url"}
    setup("up", **env)
    setup("seed", **env)
    assert "alert_webhook_url is empty" in capsys.readouterr().out
    path = setup.secrets / "alert_webhook_url"
    assert path.read_bytes() == b""
    path.write_bytes(b"https://example.com/hook")
    setup("seed", **env)
    assert setup.compose.value("alert_webhook_url") == b"https://example.com/hook"
    path.write_bytes(b"https://example.com/other")
    with pytest.raises(VaultError, match="differs"):
        setup("seed", **env)
    capsys.readouterr()
    setup("seed")
    assert "OpenBao keeps its stored value" in capsys.readouterr().out


def test_no_new_database_password_for_an_existing_database(setup: Setup) -> None:
    setup.compose.volumes.add("pgdata")
    setup("up")
    with pytest.raises(VaultError, match="database volume already exists"):
        setup("seed")
    assert setup.compose.store == {}
    setup.write("postgres_password", b"old")
    setup("seed")
    assert setup.compose.value("postgres_password") == b"old"


def test_permissions_are_corrected(setup: Setup) -> None:
    path = setup.write("redis_password", b"r")
    path.chmod(0o600)
    setup.secrets.chmod(0o755)
    setup("up")
    setup("seed")
    assert _mode(setup.secrets) == 0o700
    assert _mode(path) == 0o644


def test_unexpected_files_and_output_are_refused(setup: Setup) -> None:
    setup("up")
    setup.secrets.mkdir()
    (setup.secrets / "api_keys").symlink_to(setup.root / "target")
    with pytest.raises(VaultError, match="regular file"):
        setup("seed")
    (setup.secrets / "api_keys").unlink()
    setup.compose.tamper = True
    with pytest.raises(VaultError, match="doesn't match"):
        setup("seed")
    assert list(setup.secrets.iterdir()) == []
    setup.compose.tamper = False
    setup.compose.store["api_keys"] = (None, 1)
    with pytest.raises(VaultError, match="deleted in OpenBao"):
        setup("seed")


def test_api_keys_are_shown_even_if_rendering_fails(
    setup: Setup, capsys: pytest.CaptureFixture[str]
) -> None:
    setup("up")
    setup.compose.tamper = True
    with pytest.raises(VaultError):
        setup("seed")
    assert "API keys, shown only this once" in capsys.readouterr().out


def test_encoding_and_archive_checks() -> None:
    assert decode_value("x", encode_value(b"\x00\n")) == b"\x00\n"
    with pytest.raises(VaultError):
        decode_value("x", "not base64!")
    with pytest.raises(VaultError):
        decode_value("x", None)
    with pytest.raises(VaultError, match="requested"):
        unpack(_tar({"a": b"1"}), ["a", "b"])
    with pytest.raises(VaultError, match="damaged"):
        unpack(b"garbage" * 200, ["a"])


def test_compose_transport_keeps_tokens_off_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = tmp_path / "docker"
    log = tmp_path / "log"
    docker.write_text(
        f'#!/bin/sh\necho "$*" >> "{log}"\n'
        'case "$*" in *"volume ls"*) echo ml-test_pgdata;; '
        f'*) cat >> "{log}.stdin";; esac\n'
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    compose = Compose("ml-test", tmp_path)
    compose.cli(["status"], "s.secret", b"{}")
    compose.render("s.agent", ["api_keys"])
    assert compose.volume_exists("pgdata")
    assert not compose.volume_exists("data")
    calls = log.read_text().splitlines()
    assert calls[0].startswith("compose -p ml-test -f docker-compose.yml ")
    assert calls[0].endswith(
        "-f compose/vault.prod.yml exec -T vault sh /usr/local/bin/vault.sh cli status"
    )
    assert calls[1].endswith("run --rm --no-deps -T vault-agent")
    assert "s.secret" not in log.read_text() and "s.agent" not in log.read_text()
    assert (tmp_path / "log.stdin").read_bytes() == b"s.secret\n{}s.agent\napi_keys\n"


def test_main_reports_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise VaultError("boom")

    monkeypatch.setattr(vault_module, "run", fail)
    assert vault_module.main(["up"]) == 1
    assert "error: boom" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        vault_module.main(["up", "--project", "../x"])
