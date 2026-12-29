"""Checks for ``make prod-transfer`` in ``mk/transfer.mk``.

The target runs with stand-ins for ``docker`` and ``uv`` first on ``PATH``.
The stand-in ``docker`` records every call and runs the volume copy on
directories under ``tmp_path``, so the recipe and its shell script are tested
without a daemon.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.api.compose_helpers import REPO_ROOT

_PROD_COMMAND = (
    "docker compose -p ml-prod -f docker-compose.yml -f docker-compose.prod.yml"
)
_IMPORT = (
    f"{_PROD_COMMAND} run --rm --no-deps -T --entrypoint python migrate "
    "-m models.db.transfer import"
)

_FAKE_DOCKER = """#!{python}
import json, pathlib, subprocess, sys

root = pathlib.Path({root!r})
args = sys.argv[1:]
is_import = "models.db.transfer" in args
stdin = sys.stdin.read() if is_import else ""
with (root / "calls").open("a") as calls:
    calls.write(json.dumps([args, stdin]) + "\\n")
if "config" in args:
    mount = {{"source": str(root / "local"), "target": "/app/serving/models"}}
    print(json.dumps({{
        "services": {{"ml-api": {{"volumes": [mount]}}}},
        "volumes": {{"serving-bundles": {{"name": "bundles-volume"}}}},
    }}))
elif is_import:
    failing = root / ("fail-dry-run" if "--dry-run" in args else "fail-import")
    sys.exit(failing.exists())
elif args[0] == "run":
    source = next(a for a in args if a.startswith("type=bind")).split(",")[1][4:]
    at = args.index("sh")
    script = args[at + 2].replace("/bundles", str(root / "volume"))
    script = script.replace("/src/", source + "/")
    sys.exit(subprocess.run(["sh", "-c", script, *args[at + 3:]]).returncode)
"""

_FAKE_UV = """#!/bin/sh
echo "$@" > "{root}/export"
[ ! -e "{root}/fail-export" ] && echo '{{"document": "with spaces"}}'
"""


@dataclass
class Stack:
    """A local bundles directory, a bundles volume and stand-in commands."""

    root: Path

    @property
    def local(self) -> Path:
        """Local bundles directory."""
        return self.root / "local"

    @property
    def volume(self) -> Path:
        """Contents of the production bundles volume."""
        return self.root / "volume"

    def make(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run ``make prod-transfer`` with the stand-ins."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "COMPOSE_EXTRAS",
                "PROD_PROJECT",
                "MAKEFLAGS",
                "MFLAGS",
                "MODEL",
                "VERSION",
            }
        }
        env["PATH"] = f"{self.root / 'bin'}{os.pathsep}{env['PATH']}"
        return subprocess.run(
            ["make", "--no-print-directory", "prod-transfer", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def calls(self) -> list[tuple[str, str]]:
        """Return the ``(command, stdin)`` of each docker call, configs aside."""
        path = self.root / "calls"
        lines = path.read_text().splitlines() if path.exists() else []
        calls = [json.loads(line) for line in lines]
        return [
            (" ".join(["docker", *args]), stdin)
            for args, stdin in calls
            if "config" not in args
        ]


def _write_bundle(directory: Path, content: str) -> None:
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(content)


def _files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def stack(tmp_path: Path) -> Stack:
    """Return a stack whose volume already serves another model and version."""
    if shutil.which("make") is None:
        pytest.skip("make not found")
    stack = Stack(tmp_path)
    (tmp_path / "bin").mkdir()
    for name, script in (
        ("docker", _FAKE_DOCKER.format(python=sys.executable, root=str(tmp_path))),
        ("uv", _FAKE_UV.format(root=tmp_path)),
    ):
        path = tmp_path / "bin" / name
        path.write_text(script)
        path.chmod(0o755)
    _write_bundle(stack.local / "net" / "2", "new")
    _write_bundle(stack.local / "net" / "3", "not transferred")
    _write_bundle(stack.volume / "net" / "1", "serving")
    _write_bundle(stack.volume / "other" / "1", "other")
    return stack


def test_dry_run_prints_every_step_in_order(stack: Stack) -> None:
    result = stack.make("-n", "MODEL=net", "VERSION=2")
    assert result.returncode == 0, result.stderr
    steps = (
        "-m models.db.transfer export --bundle",
        f"{_IMPORT} --dry-run",
        "docker run --rm",
        f"{_IMPORT} ||",
        f'echo "  {_PROD_COMMAND} restart ml-api worker"',
    )
    positions = [result.stdout.index(step) for step in steps]
    assert positions == sorted(positions)
    assert stack.calls() == []


def test_transfer_checks_copies_then_imports(stack: Stack) -> None:
    result = stack.make("MODEL=net", "VERSION=2")
    assert result.returncode == 0, result.stderr
    bundle = stack.local / "net" / "2"
    exported = (stack.root / "export").read_text()
    assert exported.endswith(f"models.db.transfer export --bundle {bundle}\n")

    check, copy, load = stack.calls()
    document = '{"document": "with spaces"}\n'
    assert check == (f"{_IMPORT} --dry-run", document)
    assert f"type=bind,src={bundle},dst=/src,readonly" in copy[0]
    assert "type=volume,src=bundles-volume,dst=/bundles" in copy[0]
    assert load == (_IMPORT, document)

    assert _files(stack.volume) == {
        "net/1/metadata.json": "serving",
        "net/2/metadata.json": "new",
        "other/1/metadata.json": "other",
    }
    assert not list(stack.volume.glob(".*"))
    # Restarting production is left to the operator.
    assert result.stdout.endswith(f"  {_PROD_COMMAND} restart ml-api worker\n")


def test_transfer_replaces_the_same_version(stack: Stack) -> None:
    _write_bundle(stack.volume / "net" / "2", "old")
    (stack.volume / "net" / "2" / "stale.onnx").write_text("old")
    # Left behind by runs that stopped during the copy and after the swap.
    _write_bundle(stack.volume / ".incoming", "partial")
    _write_bundle(stack.volume / ".previous" / "net" / "2", "older")
    assert stack.make("MODEL=net", "VERSION=2").returncode == 0
    assert _files(stack.volume) == {
        "net/1/metadata.json": "serving",
        "net/2/metadata.json": "new",
        "other/1/metadata.json": "other",
    }


def test_transfer_restores_a_bundle_from_an_interrupted_swap(stack: Stack) -> None:
    # Another model's transfer stopped between moving the old bundle out and
    # moving the new one in.
    (stack.volume / ".previous" / "other").mkdir(parents=True)
    (stack.volume / "other" / "1").rename(stack.volume / ".previous" / "other" / "1")
    assert stack.make("MODEL=net", "VERSION=2").returncode == 0
    assert _files(stack.volume) == {
        "net/1/metadata.json": "serving",
        "net/2/metadata.json": "new",
        "other/1/metadata.json": "other",
    }


@pytest.mark.parametrize("failing", ["fail-export", "fail-dry-run"])
def test_failed_check_leaves_the_volume_alone(stack: Stack, failing: str) -> None:
    (stack.root / failing).touch()
    before = _files(stack.volume)
    result = stack.make("MODEL=net", "VERSION=2")
    assert result.returncode != 0
    assert _files(stack.volume) == before
    assert "restart" not in result.stdout


def test_failed_import_says_what_to_do(stack: Stack) -> None:
    (stack.root / "fail-import").touch()
    result = stack.make("MODEL=net", "VERSION=2")
    assert result.returncode != 0
    assert "Run this target again before restarting ml-api" in result.stderr
    assert "restart ml-api worker" not in result.stdout


@pytest.mark.parametrize(
    "variables",
    [
        (),
        ("MODEL=net",),
        ("VERSION=2",),
        ("MODEL=net", "VERSION="),
        ("MODEL=..", "VERSION=net"),
        ("MODEL=net", "VERSION=.."),
        ("MODEL=net", "VERSION=."),
        ("MODEL=../local/net", "VERSION=2"),
        ("MODEL=net/2", "VERSION=2"),
        ("MODEL=/etc", "VERSION=2"),
        ("MODEL=.incoming", "VERSION=2"),
        ("MODEL=net 2", "VERSION=2"),
        ('MODEL=net"; touch pwned; "', "VERSION=2"),
        ("MODEL=net", "VERSION=`touch pwned`"),
    ],
)
def test_missing_or_unsafe_names_are_refused(
    stack: Stack, variables: tuple[str, ...]
) -> None:
    result = stack.make(*variables)
    assert result.returncode != 0
    assert "MODEL" in result.stderr
    assert stack.calls() == []
    assert not (stack.root / "export").exists()
    assert not (REPO_ROOT / "pwned").exists()
