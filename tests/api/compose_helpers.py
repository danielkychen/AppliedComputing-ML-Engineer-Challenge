"""Shared helpers for the Compose file tests.

``test_compose_stack.py`` checks the local stack and
``test_compose_prod.py`` its production override. Both read the files'
``${VAR}`` references and call the Docker Compose CLI the same way.
Tests of the optional overrides in ``compose/`` use ``render_compose_extra``
and ``undocumented_extra_variables``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
PROD_COMPOSE_FILE = REPO_ROOT / "docker-compose.prod.yml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"
COMPOSE_EXTRAS_DIR = REPO_ROOT / "compose"

VAR_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::?-[^}]*)?\}")
_ENV_EXAMPLE_KEY_RE = re.compile(r"^#?\s*([A-Z][A-Z0-9_]*)=", re.MULTILINE)
# Variables Compose itself defines, not the stack.
_COMPOSE_BUILTINS = {"HOSTNAME"}


def undocumented_variables(compose_file: Path) -> list[str]:
    """Return the ``${VAR}`` names in ``compose_file`` missing from ``.env.example``.

    Args:
        compose_file: Compose file to scan.

    Returns:
        Sorted variable names that ``.env.example`` neither sets nor shows
        commented out.
    """
    used = set(VAR_RE.findall(compose_file.read_text())) - _COMPOSE_BUILTINS
    documented = set(_ENV_EXAMPLE_KEY_RE.findall(ENV_EXAMPLE.read_text()))
    return sorted(used - documented)


def docker_compose(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``docker compose`` from the repo root, skipping the test without it.

    ``docker compose config`` needs only the CLI and the Compose plugin, not a
    running daemon.

    Args:
        *args: Arguments after ``docker compose``.

    Returns:
        The finished process, with text output captured.
    """
    if shutil.which("docker") is None:
        pytest.skip("Docker CLI not found")
    result = subprocess.run(
        ["docker", "compose", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if "is not a docker command" in result.stderr:
        pytest.skip("Docker Compose plugin not installed")
    return result


def compose_extra(name: str | Path) -> Path:
    """Return the path of an optional Compose override.

    Args:
        name: Override name, as passed to ``COMPOSE_EXTRAS``, or a path.

    Returns:
        ``compose/<name>.yml``, or ``name`` itself when it is a path.
    """
    return name if isinstance(name, Path) else COMPOSE_EXTRAS_DIR / f"{name}.yml"


def undocumented_extra_variables(name: str | Path) -> list[str]:
    """Return an override's ``${VAR}`` names that no env example documents.

    A variable may be documented in ``.env.example`` or in the override's own
    ``<name>.env.example`` next to it.

    Args:
        name: Override name or path.

    Returns:
        Sorted variable names that neither file sets or shows commented out.
    """
    override = compose_extra(name)
    missing = set(undocumented_variables(override))
    own_example = override.with_suffix(".env.example")
    if own_example.exists():
        missing -= set(_ENV_EXAMPLE_KEY_RE.findall(own_example.read_text()))
    return sorted(missing)


def render_compose_extra(
    name: str | Path, *, prod: bool = False, profiles: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return the merged Compose model for the stack plus one override.

    ``.env.example`` is the env file, so a developer's ``.env`` cannot change
    the result.

    Args:
        name: Override name or path.
        prod: Apply the production override before this one, and the override's
            own ``<name>.prod.yml`` after it if there is one, as the Makefile
            does.
        profiles: Compose profiles to enable.

    Returns:
        The model that ``docker compose config`` prints.
    """
    override = compose_extra(name)
    files = [COMPOSE_FILE, override]
    if prod:
        own_prod_file = override.with_suffix(".prod.yml")
        files = [COMPOSE_FILE, PROD_COMPOSE_FILE, override]
        files += [own_prod_file] if own_prod_file.exists() else []
    args = ["--env-file", str(ENV_EXAMPLE)]
    for file in files:
        args += ["-f", str(file)]
    for profile in profiles:
        args += ["--profile", profile]
    result = docker_compose(*args, "config", "--format", "json")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)
