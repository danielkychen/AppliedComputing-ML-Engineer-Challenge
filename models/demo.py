"""Quick Part 1 demo: smoke datasets, catalog setup, and ``make part1``.

``make demo`` is the one-command path for a fresh clone with Docker and uv.
It downloads only the three datasets the smoke configs pin, then runs the
Part 1 chain for every shipped model with ``*_smoke.yml`` and copies the
summaries into ``reports/part1/<model>/``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from models.part1 import (
    SUPPORTED_MODELS,
    CommandResult,
    format_command,
    repo_root,
    run_command,
    run_pipeline,
    write_part1_report,
)

DEMO_DATASETS = ("cifar100", "tiny_imagenet", "coco_sample")

Runner = Callable[[Sequence[str], Path], CommandResult]


def _python() -> str:
    """Interpreter used for download and pipeline steps."""
    return sys.executable


def download_commands(*, root: Path | None = None) -> list[tuple[str, ...]]:
    """Return argv lists that fetch the datasets smoke configs need.

    Args:
        root: Repo root that holds ``scripts/download_datasets.py``.

    Returns:
        One download command per ``DEMO_DATASETS`` entry.
    """
    base = root if root is not None else repo_root()
    script = str(base / "scripts" / "download_datasets.py")
    data_dir = str(base / "datasets")
    return [
        (
            _python(),
            script,
            "--dataset",
            name,
            "--data-dir",
            data_dir,
        )
        for name in DEMO_DATASETS
    ]


def print_demo_plan(*, allow_dirty: bool = False, root: Path | None = None) -> None:
    """Print the dry-run demo command chain."""
    base = root if root is not None else repo_root()
    print("# demo dry-run")
    print("uv sync --frozen")
    for argv in download_commands(root=base):
        print(format_command(argv))
    for model in SUPPORTED_MODELS:
        print(
            format_command(
                (
                    _python(),
                    "-m",
                    "models.part1",
                    "--model",
                    model,
                    "--smoke",
                    *(["--allow-dirty"] if allow_dirty else []),
                    "--dry-run",
                )
            )
        )
        run_pipeline(
            model,
            dry_run=True,
            allow_dirty=allow_dirty,
            smoke=True,
            root=base,
        )
        print(
            format_command(
                (
                    _python(),
                    "-m",
                    "models.part1",
                    "--model",
                    model,
                    "--smoke",
                    "--report",
                )
            )
        )


def run_demo(
    *,
    dry_run: bool = False,
    allow_dirty: bool = False,
    root: Path | None = None,
    runner: Runner | None = None,
) -> int:
    """Download smoke datasets and run Part 1 for every shipped model.

    Args:
        dry_run: Print the command chain and return without executing.
        allow_dirty: Forward ``--allow-dirty`` to Part 1 jobs.
        root: Repo root.
        runner: Optional command runner (tests inject a fake).

    Returns:
        Process exit code. ``0`` when every model writes ``reports/part1``.
    """
    base = root if root is not None else repo_root()
    execute = runner or run_command

    if dry_run:
        print_demo_plan(allow_dirty=allow_dirty, root=base)
        return 0

    sync = execute(("uv", "sync", "--frozen"), base)
    if sync.returncode != 0:
        print("demo step uv sync failed", file=sys.stderr)
        return sync.returncode or 1

    (base / "datasets").mkdir(parents=True, exist_ok=True)
    for argv in download_commands(root=base):
        result = execute(argv, base)
        if result.returncode != 0:
            print(
                f"demo dataset download failed: {format_command(argv)}",
                file=sys.stderr,
            )
            return result.returncode or 1

    for model in SUPPORTED_MODELS:
        code = run_pipeline(
            model,
            dry_run=False,
            allow_dirty=allow_dirty,
            smoke=True,
            root=base,
            runner=runner,
        )
        if code != 0:
            print(f"demo part1 failed for {model}", file=sys.stderr)
            return code

    # Copy reports only after every model finishes. ``reports/part1/`` is
    # generated output; writing it between models would dirty the git tree
    # and the next train / optimize / validate job would refuse to run.
    for model in SUPPORTED_MODELS:
        dest = write_part1_report(model, root=base, smoke=True)
        print(f"Wrote {dest}")

    print("Demo finished. Summaries are under reports/part1/.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Download smoke datasets and run the Part 1 pipeline for every "
            "shipped model with *_smoke.yml configs."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command chain without running it.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Forward --allow-dirty to train / optimize / validate / later jobs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m models.demo``."""
    args = parse_args(argv)
    try:
        return run_demo(dry_run=args.dry_run, allow_dirty=args.allow_dirty)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
