"""Default pytest collection skips later layers; marker filters select them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LAYER_PREFIXES = (
    "tests/integration/",
    "tests/e2e/",
    "tests/performance/",
)


def _collect_node_ids(*extra_args: str) -> list[str]:
    """Collect pytest node ids for ``extra_args``.

    Args:
        extra_args: Additional pytest CLI arguments (for example ``-m``).

    Returns:
        Sorted node id strings from ``--collect-only -q``.
    """
    env = os.environ.copy()
    env["DATABASE_LOAD_DOTENV"] = "false"
    env["DATABASE_ENABLED"] = "false"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            *extra_args,
        ],
        cwd=_REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode not in {0, 5}:
        raise AssertionError(
            "pytest collection failed:\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    node_ids: list[str] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if "::" in stripped and not stripped.startswith("="):
            node_ids.append(stripped)
    return sorted(node_ids)


def test_default_collection_skips_later_layers() -> None:
    node_ids = _collect_node_ids("tests/")
    assert node_ids, "default collection should still find the unit suite"
    leaked = [node_id for node_id in node_ids if node_id.startswith(_LAYER_PREFIXES)]
    assert leaked == []
    assert any(node_id.startswith("tests/api/") for node_id in node_ids)
    assert any(node_id.startswith("tests/models/") for node_id in node_ids)


def test_integration_marker_selects_only_integration_folder() -> None:
    node_ids = _collect_node_ids("-m", "integration")
    assert node_ids, "integration marker should select tests/integration"
    assert all(node_id.startswith("tests/integration/") for node_id in node_ids)


def test_e2e_marker_selects_only_e2e_folder() -> None:
    node_ids = _collect_node_ids("-m", "e2e")
    assert node_ids, "e2e marker should select tests/e2e"
    assert all(node_id.startswith("tests/e2e/") for node_id in node_ids)


def test_performance_marker_selects_only_performance_folder() -> None:
    node_ids = _collect_node_ids("-m", "performance")
    assert node_ids, "performance marker should select tests/performance"
    assert all(node_id.startswith("tests/performance/") for node_id in node_ids)
