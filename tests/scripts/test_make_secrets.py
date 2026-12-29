"""Tests for ``scripts/make_secrets.py`` and ``make secrets``."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

from api.settings import ApiKeyRole, hash_api_key, parse_key_entry
from models.db.settings import read_password_file
from scripts import make_secrets
from scripts.make_secrets import (
    Outcome,
    SecretFile,
    SecretsError,
    compose_environment,
    create_secret_files,
    generate_secret,
    interpolate,
    load_secret_files,
)
from tests.api.compose_helpers import (
    COMPOSE_FILE,
    PROD_COMPOSE_FILE,
    REPO_ROOT,
    VAR_RE,
    docker_compose,
)

_HEX = re.compile(r"[0-9a-f]{64}")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _compose(tmp_path: Path, secrets: dict[str, dict[str, object]]) -> Path:
    path = tmp_path / "compose.yml"
    path.write_text(yaml.safe_dump({"secrets": secrets}, sort_keys=False))
    return path


def _run(compose_file: Path, env: dict[str, str] | None = None) -> dict:
    files = load_secret_files(compose_file, env=env or {})
    return {result.secret.name: result for result in create_secret_files(files)}


@pytest.fixture
def prod_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the production Compose file into ``tmp_path`` with a clean shell."""
    for name in set(VAR_RE.findall(PROD_COMPOSE_FILE.read_text())):
        monkeypatch.delenv(name, raising=False)
    copy = tmp_path / PROD_COMPOSE_FILE.name
    shutil.copy(PROD_COMPOSE_FILE, copy)
    return copy


def test_production_secrets_are_generated(prod_copy: Path) -> None:
    results = _run(prod_copy)
    folder = prod_copy.parent / "secrets"
    passwords = []
    for name, result in results.items():
        if result.outcome is Outcome.DISABLED:
            continue
        assert result.outcome is Outcome.CREATED, name
        assert result.secret.path == folder / name
        content = result.secret.path.read_text()
        if name.endswith("_password"):
            assert _HEX.fullmatch(content)
            assert read_password_file(result.secret.path, source=name) == content
            passwords.append(content)
        elif name != "api_keys":
            assert content == "" and result.needs_value
    assert {"postgres_password", "app_db_password", "api_keys"} <= results.keys()
    assert len(set(passwords)) == len(passwords)


def test_api_keys_store_only_hashes(prod_copy: Path) -> None:
    result = _run(prod_copy)["api_keys"]
    content = result.secret.path.read_text()
    grants = dict(
        parse_key_entry(line, source="api_keys") for line in content.splitlines()
    )
    assert set(result.api_keys) == {ApiKeyRole.INFERENCE, ApiKeyRole.ADMIN}
    assert len(grants) == 2
    for role, key in result.api_keys.items():
        assert key not in content
        grant = grants[hash_api_key(key)]
        assert grant.role is role
        assert grant.tier == "internal"


def test_new_secret_names_need_no_code_change(tmp_path: Path) -> None:
    compose_file = _compose(
        tmp_path,
        {
            "redis_password": {"file": "${SECRETS_DIR:-./secrets}/redis_password"},
            "hook_url": {"file": "${SECRETS_DIR:-./secrets}/hook_url"},
            "elsewhere": {"external": True},
        },
    )
    results = _run(compose_file, {"SECRETS_DIR": "custom"})
    assert _HEX.fullmatch((tmp_path / "custom" / "redis_password").read_text())
    assert (tmp_path / "custom" / "hook_url").read_text() == ""
    assert results["hook_url"].needs_value
    assert results["elsewhere"].outcome is Outcome.UNSUPPORTED


def test_existing_files_are_kept(tmp_path: Path) -> None:
    compose_file = _compose(
        tmp_path,
        {
            "api_keys": {"file": "secrets/api_keys"},
            "db_password": {"file": "secrets/db_password"},
            "hook_url": {"file": "secrets/hook_url"},
        },
    )
    folder = tmp_path / "secrets"
    folder.mkdir()
    (folder / "api_keys").write_text("mine\n")
    (folder / "api_keys").chmod(0o600)
    (folder / "db_password").symlink_to(tmp_path / "missing")

    results = _run(compose_file)
    assert results["api_keys"].outcome is Outcome.KEPT
    assert not results["api_keys"].api_keys
    assert (folder / "api_keys").read_text() == "mine\n"
    assert _mode(folder / "api_keys") == 0o600
    assert results["db_password"].outcome is Outcome.KEPT
    assert not (tmp_path / "missing").exists()
    assert results["hook_url"].outcome is Outcome.CREATED

    again = _run(compose_file)
    assert {result.outcome for result in again.values()} == {Outcome.KEPT}
    assert again["hook_url"].needs_value


def test_creation_is_exclusive_even_in_a_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "db_password"
    path.write_text("theirs")
    assert not make_secrets._write_new_file(path, "ours")
    assert path.read_text() == "theirs"

    original = make_secrets.generate_secret

    def racing(name: str) -> make_secrets.GeneratedSecret:
        (tmp_path / "api_keys").write_text("theirs")
        return original(name)

    monkeypatch.setattr(make_secrets, "generate_secret", racing)
    (result,) = create_secret_files([SecretFile("api_keys", tmp_path / "api_keys")])
    assert result.outcome is Outcome.KEPT
    assert not result.api_keys
    assert (tmp_path / "api_keys").read_text() == "theirs"


def test_a_failed_write_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(make_secrets.os, "fchmod", fail)
    path = tmp_path / "db_password"
    with pytest.raises(SecretsError, match="disk full"):
        list(create_secret_files([SecretFile("db_password", path)]))
    assert not path.exists()


@pytest.mark.parametrize("umask", [0o022, 0o077])
def test_permissions_ignore_the_umask(prod_copy: Path, umask: int) -> None:
    previous = os.umask(umask)
    try:
        results = _run(prod_copy, {"SECRETS_DIR": "outer/secrets"})
    finally:
        os.umask(previous)
    folder = prod_copy.parent / "outer" / "secrets"
    assert _mode(folder) == 0o700
    assert _mode(folder.parent) == 0o700
    for result in results.values():
        if result.outcome is Outcome.CREATED:
            assert _mode(result.secret.path) == 0o644


def test_dev_null_is_skipped_and_explained(
    prod_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _mode(Path("/dev"))
    assert make_secrets.main(["--compose-file", str(prod_copy)]) == 0
    output = capsys.readouterr().out
    assert _mode(Path("/dev")) == before
    assert "Skipped alert_webhook_url" in output
    assert "ALERT_WEBHOOK_URL_FILE=./secrets/alert_webhook_url" in output
    assert not (prod_copy.parent / "secrets" / "alert_webhook_url").exists()


def test_ordinary_files_under_dev_are_created() -> None:
    shm = Path("/dev/shm")
    if not shm.is_dir() or not os.access(shm, os.W_OK):
        pytest.skip("/dev/shm is not writable")
    with tempfile.TemporaryDirectory(dir=shm) as folder:
        path = Path(folder) / "secrets" / "db_password"
        (result,) = create_secret_files([SecretFile("db_password", path)])
        assert result.outcome is Outcome.CREATED
        assert _HEX.fullmatch(path.read_text())


def test_other_special_files_are_skipped(tmp_path: Path) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    (result,) = create_secret_files([SecretFile("hook_url", fifo)])
    assert result.outcome is Outcome.DISABLED


def test_a_named_webhook_file_is_created_empty(
    prod_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (prod_copy.parent / ".env").write_text(
        "SECRETS_DIR=./vault\nALERT_WEBHOOK_URL_FILE=./vault/hook\n"
    )
    assert make_secrets.main(["--compose-file", str(prod_copy)]) == 0
    output = capsys.readouterr().out
    assert (prod_copy.parent / "vault" / "hook").read_text() == ""
    assert (prod_copy.parent / "vault" / "api_keys").is_file()
    assert "Created ./vault/hook - empty, needs filling in" in output


def test_plaintext_keys_are_printed_once(
    prod_copy: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert make_secrets.main(["--compose-file", str(prod_copy)]) == 0
    output = capsys.readouterr().out
    keys = dict(
        re.findall(r"^\s+(inference|admin)\s+\(internal\): (\w+)$", output, re.M)
    )
    assert set(keys) == {"inference", "admin"}
    stored = (prod_copy.parent / "secrets" / "api_keys").read_text()
    for role, key in keys.items():
        assert f"{hash_api_key(key)}:internal:{role}" in stored
    password = (prod_copy.parent / "secrets" / "postgres_password").read_text()
    assert password not in output

    assert make_secrets.main(["--compose-file", str(prod_copy)]) == 0
    again = capsys.readouterr().out
    assert "API keys" not in again
    assert "Kept    ./secrets/api_keys" in again


def test_keys_are_printed_when_a_later_secret_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    compose_file = _compose(
        tmp_path,
        {"api_keys": {"file": "s/api_keys"}, "db_password": {"file": "s/taken"}},
    )
    (tmp_path / "s" / "taken").mkdir(parents=True)
    assert make_secrets.main(["--compose-file", str(compose_file)]) == 1
    captured = capsys.readouterr()
    assert "is a directory" in captured.err
    assert "API keys, shown only this once" in captured.out


def test_an_open_existing_folder_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    folder.chmod(0o755)
    compose_file = _compose(tmp_path, {"db_password": {"file": "s/db_password"}})
    assert make_secrets.main(["--compose-file", str(compose_file)]) == 0
    assert "chmod 700 ./s" in capsys.readouterr().err
    assert _mode(folder) == 0o755


def test_shell_variables_win_over_the_env_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRETS_DIR=from-file\nOTHER=file\n")
    env = compose_environment(tmp_path, environ={"SECRETS_DIR": "from-shell"})
    assert env == {"SECRETS_DIR": "from-shell", "OTHER": "file"}
    with pytest.raises(SecretsError, match="Env file not found"):
        compose_environment(tmp_path, env_file=tmp_path / "nope")


def test_env_file_values_are_interpolated_like_compose(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "# comment\n"
        "BASE=/base\n"
        "BARE=$BASE/bare\n"
        'DOUBLE="${BASE}/double"\n'
        "SINGLE='$BASE/single'\n"
        "DEFAULT=${UNSET:-/fallback}/x\n"
        'ESCAPED="\\$BASE/escaped"\n'
        'BACKSLASH="\\\\$BASE"\n'
        "FROM_SHELL=$HOME_DIR/x\n"
        "export EXPORTED=$BASE\n"
        "NO_VALUE\n"
    )
    env = compose_environment(tmp_path, environ={"HOME_DIR": "/home"})
    assert env == {
        "BASE": "/base",
        "BARE": "/base/bare",
        "DOUBLE": "/base/double",
        "SINGLE": "$BASE/single",
        "DEFAULT": "/fallback/x",
        "ESCAPED": "$BASE/escaped",
        "BACKSLASH": "\\/base",
        "FROM_SHELL": "/home/x",
        "EXPORTED": "/base",
        "HOME_DIR": "/home",
    }
    shell = compose_environment(tmp_path, environ={"BASE": "/shell"})
    assert shell["BARE"] == "/shell/bare"
    (tmp_path / ".env").write_text("A=${UNSET:?needed}\n")
    with pytest.raises(SecretsError, match="UNSET is not set"):
        compose_environment(tmp_path, environ={})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$A/x", "a/x"),
        ("${A}/x", "a/x"),
        ("${B:-d}", "d"),
        ("${EMPTY:-d}", "d"),
        ("${EMPTY-d}", ""),
        ("${B-${C:-n}}", "n"),
        ("${A:+y}", "y"),
        ("${B+y}", ""),
        ("${A:?needed}", "a"),
        ("$$A", "$A"),
        ("cost $", "cost $"),
        ("${B}", ""),
    ],
)
def test_interpolation(text: str, expected: str) -> None:
    assert interpolate(text, {"A": "a", "EMPTY": ""}) == expected


@pytest.mark.parametrize("text", ["${B:?needed}", "${B?needed}", "${A", "${1x}"])
def test_bad_interpolation_fails(text: str) -> None:
    with pytest.raises(SecretsError):
        interpolate(text, {"A": "a"})


def test_paths_resolve_from_the_project_dir(tmp_path: Path) -> None:
    nested = tmp_path / "compose"
    nested.mkdir()
    compose_file = _compose(
        nested,
        {
            "one_password": {"file": "./secrets/one_password"},
            "two_password": {"file": str(tmp_path / "abs" / "two_password")},
            "three_password": {"file": "~/three_password"},
        },
    )
    files = load_secret_files(compose_file, project_dir=tmp_path, env={})
    assert [secret.path for secret in files] == [
        tmp_path / "secrets" / "one_password",
        tmp_path / "abs" / "two_password",
        Path.home() / "three_password",
    ]


def test_invalid_compose_files_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = _compose(tmp_path, {"db_password": {"file": "${UNSET_FOR_TEST}"}})
    with pytest.raises(SecretsError, match="is empty"):
        load_secret_files(empty, env={})
    required = _compose(tmp_path, {"db_password": {"file": "${UNSET:?set it}"}})
    with pytest.raises(SecretsError, match="db_password: UNSET is not set"):
        load_secret_files(required, env={})
    assert make_secrets.main(["--compose-file", str(tmp_path / "none.yml")]) == 1
    assert "Can't read" in capsys.readouterr().err
    listing = tmp_path / "list.yml"
    listing.write_text("secrets: [a]\n")
    with pytest.raises(SecretsError, match="mapping"):
        load_secret_files(listing, env={})
    none = _compose(tmp_path, {})
    assert make_secrets.main(["--compose-file", str(none)]) == 0
    assert "No secrets declared" in capsys.readouterr().out


def test_repr_hides_secret_values() -> None:
    generated = generate_secret("api_keys")
    shown = repr(generated)
    assert generated.content not in shown
    assert all(key not in shown for key in generated.api_keys.values())


def test_paths_match_docker_compose(tmp_path: Path) -> None:
    env_file = tmp_path / "env"
    env_file.write_text(
        f"BASE={tmp_path}\nSECRETS_DIR=$BASE/s\nALERT_WEBHOOK_URL_FILE=~/hook\n"
    )
    result = docker_compose(
        "--env-file",
        str(env_file),
        "-f",
        str(COMPOSE_FILE),
        "-f",
        str(PROD_COMPOSE_FILE),
        "--profile",
        "*",
        "config",
        "--format",
        "json",
    )
    assert result.returncode == 0, result.stderr
    expected = json.loads(result.stdout)["secrets"]
    env = compose_environment(REPO_ROOT, env_file=env_file)
    for secret in load_secret_files(PROD_COMPOSE_FILE, env=env):
        if secret.name in expected:
            assert str(secret.path) == expected[secret.name]["file"]


def test_make_secrets_target() -> None:
    if shutil.which("make") is None:
        pytest.skip("make not found")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"COMPOSE_EXTRAS", "MAKEFLAGS", "MFLAGS"}
    }
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", "secrets"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "uv run python -m scripts.make_secrets"
