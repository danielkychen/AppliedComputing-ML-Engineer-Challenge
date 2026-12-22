"""Re-export catalog fixtures so ``tests/api`` can use the model-test helpers."""

from __future__ import annotations

import pytest

from tests.models.conftest import (  # noqa: F401
    _disable_catalog_dotenv,
    catalog_db,
    mlflow_env,
)


@pytest.fixture(autouse=True)
def _disable_result_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep API tests off any local Redis result cache by default.

    A developer Redis on ``localhost:6379`` would otherwise keep results
    between tests and runs. Cache tests (G10) opt back in.
    """
    monkeypatch.setenv("CACHE_ENABLED", "false")
