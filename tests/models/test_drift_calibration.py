"""Calibration helpers on synthetic embeddings (no dataset / GPU)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.validation.drift import DriftThresholds, evaluate_embedding_drift
from models.validation.drift_calibration import (
    calibrate_from_embedding_pools,
    false_alarm_rate_from_embeddings,
    first_detected_severity,
    render_calibration_markdown,
    sample_window_indices,
    score_embedding_window,
    write_calibration_markdown,
)
from models.validation.drift_shift import SHIFT_CORRUPTIONS
from models.validation.embeddings import (
    assign_clusters,
    fit_embedding_reference,
    transform_embeddings,
)
from scripts.drift_calibration import parse_args


def _score(ref_raw: np.ndarray, cur_raw: np.ndarray, thresholds: DriftThresholds):
    artifacts = fit_embedding_reference(
        ref_raw, n_components=8, n_bins=8, n_clusters=4, random_state=0
    )
    projected = transform_embeddings(
        cur_raw,
        pca_mean=artifacts.pca_mean,
        pca_components=artifacts.pca_components,
    )
    counts = np.bincount(
        assign_clusters(projected, artifacts.cluster_centers),
        minlength=artifacts.n_clusters,
    ).astype(float)
    return evaluate_embedding_drift(
        reference_projected=artifacts.projected,
        current_projected=projected,
        bin_edges=artifacts.bin_edges,
        reference_cluster_counts=artifacts.cluster_counts,
        current_cluster_counts=counts,
        thresholds=thresholds,
    )


def test_mean_shift_trips_psi_and_ks_while_resample_does_not() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(400, 16))
    resample_idx = rng.choice(reference.shape[0], size=400, replace=True)
    resampled = reference[resample_idx]
    thresholds = DriftThresholds()

    same = _score(reference, resampled, thresholds)
    by_name = {test.name: test for test in same.tests}
    assert by_name["psi_embedding"].failed is False
    assert by_name["ks_embedding"].failed is False

    shifted = _score(reference, resampled + 3.0, thresholds)
    shifted_by_name = {test.name: test for test in shifted.tests}
    assert shifted_by_name["psi_embedding"].failed is True
    assert shifted_by_name["ks_embedding"].failed is True


def test_calibration_report_far_and_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(240, 12))
    clean = rng.normal(size=(240, 12))
    shifted_pools = {}
    for corruption in SHIFT_CORRUPTIONS:
        for severity in range(1, 6):
            # Stronger severities move the mean farther from the reference.
            shifted_pools[(corruption, severity)] = clean + 0.4 * severity
    report = calibrate_from_embedding_pools(
        reference_embeddings=reference,
        clean_pool=clean,
        shifted_pools=shifted_pools,
        thresholds=DriftThresholds(),
        n_windows=20,
        window_size=120,
        seed=0,
        model_name="synthetic",
        config_path="configs/drift/demo.yml",
        embedding_kwargs={
            "n_components": 8,
            "n_bins": 8,
            "n_clusters": 4,
            "random_state": 0,
        },
    )
    assert report.n_windows == 20
    assert 0.0 <= report.false_alarm_rate <= 1.0
    assert len(report.corruptions) == len(SHIFT_CORRUPTIONS) * 5
    first = first_detected_severity(report.corruptions)
    assert set(first) == set(SHIFT_CORRUPTIONS)
    markdown = render_calibration_markdown(report)
    assert "False-alarm rate" in markdown
    assert "First detected severity" in markdown
    out = write_calibration_markdown(
        report, tmp_path / "drift_calibration_synthetic.md"
    )
    assert out.is_file()
    assert "gaussian_blur" in out.read_text()


def test_sample_window_indices_bootstrap_and_errors() -> None:
    rng = np.random.default_rng(0)
    idx = sample_window_indices(5, 8, rng)
    assert idx.shape == (8,)
    with pytest.raises(ValueError, match="empty pool"):
        sample_window_indices(0, 4, rng)
    with pytest.raises(ValueError, match="window_size"):
        sample_window_indices(4, 0, rng)


def test_default_windows_are_bootstrap_not_permutations() -> None:
    rng = np.random.default_rng(1)
    multisets = {
        tuple(sorted(sample_window_indices(40, 40, rng).tolist())) for _ in range(20)
    }
    assert len(multisets) > 1
    assert any(len(set(window)) < 40 for window in multisets)


def test_default_window_decisions_can_differ_across_k() -> None:
    rng = np.random.default_rng(8)
    reference = rng.normal(size=(120, 8))
    pool = rng.normal(size=(120, 8))
    artifacts = fit_embedding_reference(
        reference, n_components=4, n_bins=8, n_clusters=4, random_state=0
    )
    thresholds = DriftThresholds()
    draw_rng = np.random.default_rng(108)
    decisions = []
    for _ in range(20):
        idx = sample_window_indices(pool.shape[0], pool.shape[0], draw_rng)
        decisions.append(
            score_embedding_window(
                artifacts=artifacts,
                current_raw=pool[idx],
                thresholds=thresholds,
            ).drift_detected
        )
    far, n_alarms, _artifacts, size = false_alarm_rate_from_embeddings(
        reference_embeddings=reference,
        pool_embeddings=pool,
        thresholds=thresholds,
        n_windows=20,
        window_size=None,
        seed=108,
        embedding_kwargs={
            "n_components": 4,
            "n_bins": 8,
            "n_clusters": 4,
            "random_state": 0,
        },
    )
    assert size == pool.shape[0]
    assert len(set(decisions)) == 2
    assert 0 < n_alarms < 20
    assert 0.0 < far < 1.0


def test_calibration_cli_defaults() -> None:
    args = parse_args(["--config", "configs/drift/efficientnet_b0_tiny_imagenet.yml"])
    assert args.windows == 20
    assert args.window_size is None
    assert args.seed == 0


def test_calibration_script_runs_from_the_command_line() -> None:
    # Importing the script hides a missing repo root on sys.path, because pytest
    # has already added it. Run it as the README and checklist do.
    script = Path(__file__).resolve().parents[2] / "scripts" / "drift_calibration.py"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout
