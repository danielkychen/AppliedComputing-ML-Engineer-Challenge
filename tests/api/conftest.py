"""Re-export catalog fixtures so ``tests/api`` can use the model-test helpers."""

from __future__ import annotations

import io
import logging
import sys
from collections.abc import Iterator

import pytest
from PIL import Image

from api.utils.logging import ACCESS_LOGGER_NAME, JsonFormatter, RequestIdFilter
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


@pytest.fixture(autouse=True)
def _use_pillows_own_image_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode uploads as the API image does, which has no Ultralytics.

    Importing Ultralytics replaces ``Image.open`` for the whole process. Its
    version tries to pip-install a HEIF plugin when a file is not an image.
    """
    patches = sys.modules.get("ultralytics.utils.patches")
    if patches is not None:
        monkeypatch.setattr(Image, "open", patches._image_open)


@pytest.fixture
def access_log_capture() -> Iterator[
    tuple[logging.Logger, list[logging.LogRecord], io.StringIO]
]:
    """Capture ``api.access`` records with the JSON formatter applied."""
    records: list[logging.LogRecord] = []
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    collect = _Collect()
    logger = logging.getLogger(ACCESS_LOGGER_NAME)
    previous_level = logger.level
    previous_propagate = logger.propagate
    previous_disabled = logger.disabled
    logger.disabled = False
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    logger.addHandler(collect)
    try:
        yield logger, records, stream
    finally:
        logger.removeHandler(handler)
        logger.removeHandler(collect)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        logger.disabled = previous_disabled
