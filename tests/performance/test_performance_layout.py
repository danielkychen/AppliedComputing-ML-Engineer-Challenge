"""Performance layer placeholder until load tests land in H3."""

from __future__ import annotations

from pathlib import Path


def test_performance_tests_live_in_performance_folder() -> None:
    assert Path(__file__).resolve().parent.name == "performance"
