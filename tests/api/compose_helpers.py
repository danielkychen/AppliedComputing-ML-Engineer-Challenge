"""Shared helpers for the Compose file tests.

``test_compose_stack.py`` checks the local stack (I4) and
``test_compose_prod.py`` its production override (I6). Both read the files'
``${VAR}`` references and call the Docker Compose CLI the same way.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
PROD_COMPOSE_FILE = REPO_ROOT / "docker-compose.prod.yml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"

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
