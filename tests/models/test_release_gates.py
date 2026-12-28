"""Shipped release gates, checked against the published Part 1 results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from models.db.seed import seed_default_datasets
from models.db.session import get_session
from models.validation.config import load_validate_config
from models.validation.gates import GateThresholds, evaluate_gates
from tests.models.conftest import ensure_default_dataset_roots

_REPORTS = Path(__file__).resolve().parents[2] / "reports" / "part1"
_MODELS = ("efficientnet_b0_tiny_imagenet", "resnet50_cifar100", "yolov8n")
# Metrics where a larger value is worse.
_LOWER_IS_BETTER = {"log_loss", "ece", "top1_drop", "map50_95_drop"}
# A loss of 5 points must fail a gate; these two metrics get wider margins.
_CLEAR_LOSS = {"log_loss": 0.12, "min_per_class_recall": 0.12}


def _report(model: str, stage: str) -> dict[str, Any]:
    return json.loads((_REPORTS / model / f"{stage}.json").read_text())


def _published_metrics(model: str) -> dict[str, float]:
    report = _report(model, "validate")
    return {**report["metrics"]["pytorch"], **report["drops"]}


@pytest.fixture
def gates(catalog_db: Path, request: pytest.FixtureRequest) -> GateThresholds:
    """Load the gates of the model named by the test's ``model`` parameter."""
    model = request.getfixturevalue("model")
    ensure_default_dataset_roots(catalog_db)
    with get_session() as session:
        seed_default_datasets(session, require_exists=True, base=catalog_db)
    return load_validate_config(f"configs/validate/{model}.yml").gates


@pytest.mark.parametrize("model", _MODELS)
def test_gates_pass_production_and_stop_a_clear_loss(
    model: str, gates: GateThresholds
) -> None:
    """Every gate sits close enough to the measured value to catch a clear loss."""
    published = _published_metrics(model)
    result = evaluate_gates(published, gates)
    assert result.passed, result.failures

    worse = {
        name: value
        + _CLEAR_LOSS.get(name, 0.05) * (1 if name in _LOWER_IS_BETTER else -1)
        for name, value in published.items()
    }
    failed = [
        failure.split(":")[0] for failure in evaluate_gates(worse, gates).failures
    ]
    assert failed == result.checked


@pytest.mark.parametrize(
    ("model", "loser"),
    [
        ("efficientnet_b0_tiny_imagenet", "candidate_metrics"),
        ("resnet50_cifar100", "baseline_metrics"),
    ],
)
def test_gates_reject_the_model_that_lost_the_ab_test(
    model: str, loser: str, gates: GateThresholds
) -> None:
    weaker = _report(model, "ab_test")[loser]
    failures = evaluate_gates(weaker, gates).failures
    assert any(failure.startswith("top1:") for failure in failures)
