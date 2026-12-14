"""Git SHA / dirty-tree helpers for training lineage."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitState:
    """Working-tree identity for one train invocation."""

    sha: str | None
    dirty: bool


def inspect_git(cwd: str | Path | None = None) -> GitState:
    """Return ``HEAD`` SHA and whether the working tree is dirty.

    Missing git, a non-repo directory, or a git failure is treated as dirty
    with ``sha=None`` so the trainer can refuse unless ``--allow-dirty``.

    Args:
        cwd: Directory used as the git working tree. Defaults to process cwd.

    Returns:
        ``GitState`` for the current tree.
    """
    root = Path(cwd) if cwd is not None else Path.cwd()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        return GitState(sha=None, dirty=True)
    return GitState(sha=sha or None, dirty=bool(porcelain.strip()))
