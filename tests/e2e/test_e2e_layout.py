"""End-to-end layer placeholder until Compose-stack tests land in H4."""

from __future__ import annotations

from pathlib import Path


def test_e2e_tests_live_in_e2e_folder() -> None:
    assert Path(__file__).resolve().parent.name == "e2e"
